from __future__ import annotations

from typing import Any

from transformers import PretrainedConfig


class Qwen4ThetaConfig(PretrainedConfig):
    """Configuration for a Qwen4-architecture bidirectional hybrid MoE weight-space cVAE.

    Architecture follows Qwen4-35B-A3B's core block recipe:
      - 3:1 hybrid layout: 3 x Bidirectional Gated DeltaNet + 1 x Bidirectional Qwen Sparse Attention
      - Routed + shared SwiGLU Mixture-of-Experts on every layer
      - 4-branch Gated Residual (Hyper-Connections)
    Combined with Theta's weight-space autoencoder interface:
      - 256-weight neuron tokens -> 128-d Gaussian VAE latent bottleneck (2x compression)
      - Sinusoidal [row, col] + 512-d LAPE layer/shape conditioning on both encoder & decoder
      - DiT AdaLN-Zero text-description conditioning on decoder blocks (with 10% learned-null dropout)
    """

    model_type = "qwen4_theta"

    def __init__(
        self,
        # Core transformer dimensions
        d_model: int = 1280,
        num_encoder_layers: int = 12,
        num_decoder_layers: int = 12,
        full_attention_interval: int = 4,
        # Theta weight-space I/O & conditioning
        token_size: int = 256,
        latent_dim: int = 128,
        lape_dim: int = 512,
        description_dim: int = 512,
        condition_dim: int = 128,
        description_dropout: float = 0.1,
        window_size: int = 2048,
        # Bidirectional Gated DeltaNet parameters (Qwen4 linear attention)
        linear_num_key_heads: int = 10,
        linear_num_value_heads: int = 20,
        linear_key_head_dim: int = 64,
        linear_value_head_dim: int = 64,
        linear_conv_kernel_dim: int = 4,
        deltanet_chunk_size: int = 64,
        deltanet_bidirectional: str = "alternating",  # "alternating" | "dual" | "forward"
        # Bidirectional Qwen Sparse Attention parameters
        num_attention_heads: int = 10,
        num_key_value_heads: int = 2,
        head_dim: int = 128,
        partial_rotary_factor: float = 0.25,
        rope_theta: float = 1_000_000.0,
        indexer_n_heads: int = 4,
        indexer_head_dim: int = 64,
        indexer_budget: int = 2048,
        indexer_block_size: int = 64,
        use_output_gate: bool = True,
        # Mixture of Experts (Qwen4 routed + shared SwiGLU)
        num_experts: int = 36,
        num_experts_per_tok: int = 6,
        moe_intermediate_size: int = 384,
        shared_expert_intermediate_size: int = 384,
        router_aux_loss_coef: float = 0.01,
        router_z_loss_coef: float = 0.001,
        # 4-branch Gated Residual / Hyper-Connections (Qwen4 hc_count=4)
        hc_count: int = 4,
        hc_lowrank: int = 128,
        # Misc
        rms_norm_eps: float = 1e-6,
        initializer_range: float = 0.02,
        gradient_checkpointing: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_encoder_layers = num_encoder_layers
        self.num_decoder_layers = num_decoder_layers
        self.full_attention_interval = full_attention_interval

        self.token_size = token_size
        self.latent_dim = latent_dim
        self.lape_dim = lape_dim
        self.description_dim = description_dim
        self.condition_dim = condition_dim
        self.description_dropout = description_dropout
        self.window_size = window_size

        self.linear_num_key_heads = linear_num_key_heads
        self.linear_num_value_heads = linear_num_value_heads
        self.linear_key_head_dim = linear_key_head_dim
        self.linear_value_head_dim = linear_value_head_dim
        self.linear_conv_kernel_dim = linear_conv_kernel_dim
        self.deltanet_chunk_size = deltanet_chunk_size
        self.deltanet_bidirectional = deltanet_bidirectional

        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.partial_rotary_factor = partial_rotary_factor
        self.rope_theta = rope_theta
        self.indexer_n_heads = indexer_n_heads
        self.indexer_head_dim = indexer_head_dim
        self.indexer_budget = indexer_budget
        self.indexer_block_size = indexer_block_size
        self.use_output_gate = use_output_gate

        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        self.router_aux_loss_coef = router_aux_loss_coef
        self.router_z_loss_coef = router_z_loss_coef

        self.hc_count = hc_count
        self.hc_lowrank = hc_lowrank

        self.rms_norm_eps = rms_norm_eps
        self.initializer_range = initializer_range
        self.gradient_checkpointing = gradient_checkpointing

    def get_layer_types(self, num_layers: int) -> list[str]:
        """Return Qwen4's 3:1 hybrid layout (linear_attention vs full_attention)."""
        return [
            "full_attention"
            if (i + 1) % self.full_attention_interval == 0
            else "linear_attention"
            for i in range(num_layers)
        ]

    @classmethod
    def from_preset(cls, preset: str) -> "Qwen4ThetaConfig":
        presets: dict[str, dict[str, Any]] = {
            # ~65M total / ~25M active: fast local testing on RTX 4070 SUPER (12 GB)
            "tiny": dict(
                d_model=512,
                num_encoder_layers=4,
                num_decoder_layers=4,
                full_attention_interval=4,
                linear_num_key_heads=4,
                linear_num_value_heads=8,
                linear_key_head_dim=64,
                linear_value_head_dim=64,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=128,
                indexer_n_heads=4,
                indexer_head_dim=64,
                indexer_budget=2048,
                num_experts=16,
                num_experts_per_tok=4,
                moe_intermediate_size=256,
                shared_expert_intermediate_size=256,
                hc_count=4,
                hc_lowrank=64,
            ),
            # ~435M total / ~150M active: fits in ~10-14 GB BF16 training (coexists on a ~22 GiB free Spark)
            "spark-450m": dict(
                d_model=768,
                num_encoder_layers=8,
                num_decoder_layers=8,
                full_attention_interval=4,
                linear_num_key_heads=6,
                linear_num_value_heads=12,
                linear_key_head_dim=64,
                linear_value_head_dim=64,
                num_attention_heads=6,
                num_key_value_heads=2,
                head_dim=128,
                indexer_n_heads=4,
                indexer_head_dim=64,
                indexer_budget=2048,
                num_experts=24,
                num_experts_per_tok=4,
                moe_intermediate_size=384,
                shared_expert_intermediate_size=384,
                hc_count=4,
                hc_lowrank=96,
            ),
            # ~1.5B total / ~420M active: DGX Spark (128 GB) recommended training sweet spot (<30 GB)
            "spark-1.5b": dict(
                d_model=1280,
                num_encoder_layers=12,
                num_decoder_layers=12,
                full_attention_interval=4,
                linear_num_key_heads=10,
                linear_num_value_heads=20,
                linear_key_head_dim=64,
                linear_value_head_dim=64,
                num_attention_heads=10,
                num_key_value_heads=2,
                head_dim=128,
                indexer_n_heads=4,
                indexer_head_dim=128,
                indexer_budget=2048,
                num_experts=36,
                num_experts_per_tok=6,
                moe_intermediate_size=384,
                shared_expert_intermediate_size=384,
                hc_count=4,
                hc_lowrank=128,
            ),
            # ~3.0B total / ~620M active: Theta-3B total capacity at ~5x fewer active FLOPs (~50 GB)
            "spark-3b": dict(
                d_model=1536,
                num_encoder_layers=12,
                num_decoder_layers=12,
                full_attention_interval=4,
                linear_num_key_heads=12,
                linear_num_value_heads=24,
                linear_key_head_dim=64,
                linear_value_head_dim=64,
                num_attention_heads=12,
                num_key_value_heads=2,
                head_dim=128,
                indexer_n_heads=4,
                indexer_head_dim=128,
                indexer_budget=2048,
                num_experts=64,
                num_experts_per_tok=6,
                moe_intermediate_size=384,
                shared_expert_intermediate_size=384,
                hc_count=4,
                hc_lowrank=192,
            ),
        }
        key = preset.lower()
        if key not in presets:
            raise ValueError(f"Unknown preset {preset!r}. Choose from {sorted(presets)}")
        return cls(**presets[key])
