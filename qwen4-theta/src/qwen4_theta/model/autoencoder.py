from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import PreTrainedModel

from ..config import Qwen4ThetaConfig
from .conditioning import (
    AdaLNZeroHead,
    ConditionEmbedder,
    LearnedNullDescription,
    NormalGaussianSampler,
    ProjectedSinusoidalPositionEmbeddings,
)
from .gated_deltanet import BidirectionalGatedDeltaNet, RMSNorm
from .hyper_connections import HyperConnection
from .moe import Qwen4SparseMoE
from .sparse_attention import BidirectionalQwenSparseAttention


@dataclass
class AutoEncoderOutput:
    reconstructed: torch.Tensor  # (B, T, token_size)
    latents: torch.Tensor  # (B, T, latent_dim)
    mean: torch.Tensor  # (B, T, latent_dim)
    logvar: torch.Tensor  # (B, T, latent_dim)
    aux_loss: torch.Tensor  # scalar MoE load-balancing + z-loss


class Qwen4HybridBlock(nn.Module):
    """One Qwen4-style hybrid block with 4-branch Hyper-Connections, MoE,
    and optional DiT AdaLN-Zero conditioning (enabled on decoder blocks).
    """

    def __init__(
        self,
        config: Qwen4ThetaConfig,
        layer_idx: int,
        layer_type: str,
        deltanet_direction: str,
        conditioned: bool,
    ) -> None:
        super().__init__()
        self.layer_type = layer_type
        self.conditioned = conditioned

        self.hc_attn = HyperConnection(
            d_model=config.d_model,
            hc_count=config.hc_count,
            hc_lowrank=config.hc_lowrank,
            layer_idx=layer_idx,
            rms_norm_eps=config.rms_norm_eps,
        )
        self.hc_moe = HyperConnection(
            d_model=config.d_model,
            hc_count=config.hc_count,
            hc_lowrank=config.hc_lowrank,
            layer_idx=layer_idx,
            rms_norm_eps=config.rms_norm_eps,
        )

        if conditioned:
            self.norm1 = nn.LayerNorm(config.d_model, elementwise_affine=False, eps=config.rms_norm_eps)
            self.norm2 = nn.LayerNorm(config.d_model, elementwise_affine=False, eps=config.rms_norm_eps)
            self.adaln = AdaLNZeroHead(config.condition_dim, config.d_model, chunks=6)
        else:
            self.norm1 = RMSNorm(config.d_model, eps=config.rms_norm_eps)
            self.norm2 = RMSNorm(config.d_model, eps=config.rms_norm_eps)
            self.adaln = None

        if layer_type == "linear_attention":
            self.mixer = BidirectionalGatedDeltaNet(
                d_model=config.d_model,
                num_key_heads=config.linear_num_key_heads,
                num_value_heads=config.linear_num_value_heads,
                key_head_dim=config.linear_key_head_dim,
                value_head_dim=config.linear_value_head_dim,
                conv_kernel_dim=config.linear_conv_kernel_dim,
                chunk_size=config.deltanet_chunk_size,
                direction=deltanet_direction,
                rms_norm_eps=config.rms_norm_eps,
            )
        elif layer_type == "full_attention":
            self.mixer = BidirectionalQwenSparseAttention(
                d_model=config.d_model,
                num_attention_heads=config.num_attention_heads,
                num_key_value_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                partial_rotary_factor=config.partial_rotary_factor,
                rope_theta=config.rope_theta,
                indexer_n_heads=config.indexer_n_heads,
                indexer_head_dim=config.indexer_head_dim,
                indexer_budget=config.indexer_budget,
                indexer_block_size=config.indexer_block_size,
                use_output_gate=config.use_output_gate,
                rms_norm_eps=config.rms_norm_eps,
            )
        else:
            raise ValueError(f"Unknown layer_type {layer_type!r}")

        self.moe = Qwen4SparseMoE(
            d_model=config.d_model,
            num_experts=config.num_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            moe_intermediate_size=config.moe_intermediate_size,
            shared_expert_intermediate_size=config.shared_expert_intermediate_size,
            aux_loss_coef=config.router_aux_loss_coef,
            z_loss_coef=config.router_z_loss_coef,
        )

    def forward(
        self, streams: torch.Tensor, condition: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.adaln is not None and condition is not None:
            shift1, scale1, gate1, shift2, scale2, gate2 = self.adaln(condition)
            dt = streams.dtype
            h_in, h_post, h_res = self.hc_attn.mix_in(streams)
            h_norm = (self.norm1(h_in) * (1.0 + scale1) + shift1).to(dt)
            y_attn = (gate1 * self.mixer(h_norm)).to(dt)
            streams = self.hc_attn.mix_out(streams, y_attn, h_post, h_res)

            h_in, h_post, h_res = self.hc_moe.mix_in(streams)
            h_norm = (self.norm2(h_in) * (1.0 + scale2) + shift2).to(dt)
            y_moe, aux = self.moe(h_norm)
            streams = self.hc_moe.mix_out(streams, (gate2 * y_moe).to(dt), h_post, h_res)
            return streams, aux

        h_in, h_post, h_res = self.hc_attn.mix_in(streams)
        y_attn = self.mixer(self.norm1(h_in))
        streams = self.hc_attn.mix_out(streams, y_attn, h_post, h_res)

        h_in, h_post, h_res = self.hc_moe.mix_in(streams)
        y_moe, aux = self.moe(self.norm2(h_in))
        streams = self.hc_moe.mix_out(streams, y_moe, h_post, h_res)
        return streams, aux


class Qwen4HybridStack(nn.Module):
    """Bidirectional Qwen4 hybrid encoder or decoder stack with 4-branch Hyper-Connections."""

    def __init__(
        self,
        config: Qwen4ThetaConfig,
        input_dim: int,
        output_dim: int,
        num_layers: int,
        conditioned: bool,
    ) -> None:
        super().__init__()
        self.config = config
        self.hc_count = config.hc_count
        self.conditioned = conditioned
        self.gradient_checkpointing = config.gradient_checkpointing

        self.input_layer = nn.Linear(input_dim, config.d_model, bias=False)
        self.lape_proj = nn.Linear(config.lape_dim, config.d_model)
        self.position_embedding = ProjectedSinusoidalPositionEmbeddings(
            embedding_dim=config.d_model,
            pos_columns=(1, 2),
            extra_dim=config.d_model,
        )

        layer_types = config.get_layer_types(num_layers)
        blocks = []
        delta_idx = 0
        for i, ltype in enumerate(layer_types):
            if ltype == "linear_attention":
                if config.deltanet_bidirectional == "alternating":
                    direction = "forward" if (delta_idx % 2 == 0) else "reverse"
                elif config.deltanet_bidirectional == "dual":
                    direction = "dual"
                else:
                    direction = "forward"
                delta_idx += 1
            else:
                direction = "forward"
            blocks.append(
                Qwen4HybridBlock(
                    config=config,
                    layer_idx=i,
                    layer_type=ltype,
                    deltanet_direction=direction,
                    conditioned=conditioned,
                )
            )
        self.blocks = nn.ModuleList(blocks)

        if conditioned:
            self.final_norm = nn.LayerNorm(
                config.d_model, elementwise_affine=False, eps=config.rms_norm_eps
            )
            self.final_adaln = AdaLNZeroHead(config.condition_dim, config.d_model, chunks=2)
        else:
            self.final_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
            self.final_adaln = None

        self.output_layer = nn.Linear(config.d_model, output_dim, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        lape: torch.Tensor,
        condition: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.input_layer(x)
        h = self.position_embedding(h, pos, lape_proj=self.lape_proj(lape.to(h.dtype)))

        # Expand single representation to H parallel Hyper-Connection streams: (B, T, H, D)
        streams = h.unsqueeze(2).expand(-1, -1, self.hc_count, -1).contiguous()
        total_aux = h.new_zeros((), dtype=torch.float32)

        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                streams, aux = checkpoint(
                    block, streams, condition, use_reentrant=False
                )
            else:
                streams, aux = block(streams, condition)
            total_aux = total_aux + aux

        # Collapse H parallel streams via mean (preserves scale across H branches)
        out = streams.mean(dim=2)
        if self.final_adaln is not None and condition is not None:
            shift, scale = self.final_adaln(condition)
            out = self.final_norm(out) * (1.0 + scale) + shift
        else:
            out = self.final_norm(out)
        return self.output_layer(out), total_aux


class Qwen4ThetaAutoEncoder(nn.Module):
    """Theta-style cVAE built on Qwen4's Bidirectional Hybrid MoE architecture."""

    def __init__(self, config: Qwen4ThetaConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = Qwen4HybridStack(
            config=config,
            input_dim=config.token_size,
            output_dim=config.latent_dim,
            num_layers=config.num_encoder_layers,
            conditioned=False,
        )
        self.sampler = NormalGaussianSampler(config.latent_dim)
        self.null_description = LearnedNullDescription(
            dim=config.description_dim, drop_prob=config.description_dropout
        )
        self.description_embedder = ConditionEmbedder(
            input_dim=config.description_dim, condition_dim=config.condition_dim
        )
        self.decoder = Qwen4HybridStack(
            config=config,
            input_dim=config.latent_dim,
            output_dim=config.token_size,
            num_layers=config.num_decoder_layers,
            conditioned=True,
        )

    def encode(
        self,
        tokens: torch.Tensor,
        pos: torch.Tensor,
        lape: torch.Tensor,
        sample: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h, aux_enc = self.encoder(tokens, pos, lape, condition=None)
        z, mean, logvar = self.sampler(h, sample=sample)
        return z, mean, logvar, aux_enc

    def decode(
        self,
        z: torch.Tensor,
        pos: torch.Tensor,
        lape: torch.Tensor,
        description: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        desc = self.null_description(description, z.shape[0], z.device, z.dtype)
        cond = self.description_embedder(desc)
        recon, aux_dec = self.decoder(z, pos, lape, condition=cond)
        return recon, aux_dec

    def forward(
        self,
        tokens: torch.Tensor,
        pos: torch.Tensor,
        lape: torch.Tensor,
        description: torch.Tensor | None = None,
        sample: bool | None = None,
    ) -> AutoEncoderOutput:
        z, mean, logvar, aux_enc = self.encode(tokens, pos, lape, sample=sample)
        recon, aux_dec = self.decode(z, pos, lape, description=description)
        return AutoEncoderOutput(
            reconstructed=recon,
            latents=z,
            mean=mean,
            logvar=logvar,
            aux_loss=aux_enc + aux_dec,
        )


class Qwen4ThetaModel(PreTrainedModel):
    """Hugging Face PreTrainedModel wrapper for Qwen4-Theta."""

    config_class = Qwen4ThetaConfig
    supports_gradient_checkpointing = True

    def __init__(self, config: Qwen4ThetaConfig) -> None:
        super().__init__(config)
        self.autoencoder = Qwen4ThetaAutoEncoder(config)
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        # Re-enforce zero AdaLN heads and identity Hyper-Connections
        if isinstance(module, AdaLNZeroHead):
            module.zero_()
        if isinstance(module, HyperConnection):
            nn.init.zeros_(module.to_pre.weight)
            nn.init.zeros_(module.to_post.weight)
            nn.init.zeros_(module.to_res.weight)

    def get_input_embeddings(self) -> nn.Module:
        return self.autoencoder.encoder.input_layer

    def enable_gradient_checkpointing(self) -> None:
        self.autoencoder.encoder.gradient_checkpointing = True
        self.autoencoder.decoder.gradient_checkpointing = True

    def forward(
        self,
        tokens: torch.Tensor,
        pos: torch.Tensor,
        lape: torch.Tensor,
        description: torch.Tensor | None = None,
        sample: bool | None = None,
    ) -> AutoEncoderOutput:
        return self.autoencoder(
            tokens=tokens, pos=pos, lape=lape, description=description, sample=sample
        )

    def encode(
        self,
        tokens: torch.Tensor,
        pos: torch.Tensor,
        lape: torch.Tensor,
        sample: bool | None = False,
    ) -> torch.Tensor:
        z, _, _, _ = self.autoencoder.encode(tokens, pos, lape, sample=sample)
        return z

    def encode_delta(
        self,
        tokens: torch.Tensor,
        pos: torch.Tensor,
        lape: torch.Tensor,
        mask: torch.Tensor | None = None,
        pooling: str = "mean",
    ) -> torch.Tensor:
        """Zero-reference residual latent: Encode(W, pos, LAPE) - Encode(0, pos, LAPE).

        Cancels shared architectural LAPE dominance when indexing same-base LoRA adapters
        (eliminating the cos=1.000 collapse observed in raw weight autoencoders).

        Pooling modes (when `mask` is supplied):
          - "mean":   masked mean over tokens -> (B, latent_dim)
          - "energy": concat([rms(delta), mean(|delta|)]) -> (B, 2 * latent_dim), sign-invariant
          - "gram":   flattened channel covariance (delta^T delta) / N -> (B, latent_dim^2)
          - "flat":   masked flattened token-aligned residual -> (B, T * latent_dim)
          - "hybrid": L2-normalized concat of energy + gram -> (B, 2 * latent_dim + latent_dim^2)
        If `mask` is None, returns the full sequence residual (B, T, latent_dim).
        """
        z_w = self.encode(tokens, pos, lape, sample=False)
        z_0 = self.encode(torch.zeros_like(tokens), pos, lape, sample=False)
        delta = z_w - z_0
        if mask is None:
            return delta
        vm = mask.any(dim=-1).to(delta.dtype).unsqueeze(-1)  # (B, T, 1)
        denom = vm.sum(dim=1).clamp_min(1.0)  # (B, 1)
        dz = delta * vm
        if pooling == "mean":
            return dz.sum(dim=1) / denom
        if pooling == "flat":
            return dz.reshape(dz.shape[0], -1)
        if pooling == "energy":
            rms = (dz.float().pow(2).sum(dim=1) / denom.float()).clamp_min(1e-12).sqrt()
            abs_m = dz.float().abs().sum(dim=1) / denom.float()
            return torch.cat([rms, abs_m], dim=-1).to(delta.dtype)
        if pooling == "gram":
            dz_f = dz.float()
            gram = torch.bmm(dz_f.transpose(1, 2), dz_f) / denom.float().unsqueeze(-1)
            return gram.reshape(dz.shape[0], -1).to(delta.dtype)
        if pooling == "hybrid":
            dz_f = dz.float()
            rms = (dz_f.pow(2).sum(dim=1) / denom.float()).clamp_min(1e-12).sqrt()
            abs_m = dz_f.abs().sum(dim=1) / denom.float()
            energy = F.normalize(torch.cat([rms, abs_m], dim=-1), dim=-1)
            gram = torch.bmm(dz_f.transpose(1, 2), dz_f) / denom.float().unsqueeze(-1)
            gram_f = F.normalize(gram.reshape(dz.shape[0], -1), dim=-1)
            return torch.cat([energy, gram_f], dim=-1).to(delta.dtype)
        raise ValueError(f"Unknown encode_delta pooling mode: {pooling!r}")

    def decode(
        self,
        z: torch.Tensor,
        pos: torch.Tensor,
        lape: torch.Tensor,
        description: torch.Tensor | None = None,
    ) -> torch.Tensor:
        recon, _ = self.autoencoder.decode(z, pos, lape, description=description)
        return recon

    def parameter_summary(self) -> dict[str, Any]:
        """Compute exact total parameters and active parameters per token."""
        total = sum(p.numel() for p in self.parameters())
        inactive_moe = 0
        for m in self.modules():
            if isinstance(m, Qwen4SparseMoE):
                frac_inactive = (m.num_experts - m.top_k) / m.num_experts
                inactive_moe += int((m.w_gate_up.numel() + m.w_down.numel()) * frac_inactive)
        active = total - inactive_moe
        return {
            "total_params": total,
            "active_params": active,
            "total_M": round(total / 1e6, 2),
            "active_M": round(active / 1e6, 2),
            "active_ratio": round(active / total, 4),
        }
