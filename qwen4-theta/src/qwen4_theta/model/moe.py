from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

HAS_GROUPED_MM = hasattr(torch, "_grouped_mm")


class SwiGLUExpert(nn.Module):
    """Standard Qwen SwiGLU MLP block (used for shared expert)."""

    def __init__(self, d_model: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, intermediate_size, bias=False)
        self.up_proj = nn.Linear(d_model, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen4SparseMoE(nn.Module):
    """Qwen4-style Routed + Shared SwiGLU Mixture-of-Experts.

    Uses zero-sync native CUTLASS `torch._grouped_mm` on CUDA BF16/FP16 (2 fused grouped GEMMs
    per MoE layer instead of E sequential Python GEMMs + CPU-GPU `.tolist()` sync stall!), while
    preserving 100% parameter layout compatibility with checkpoints saved under the loop path.
    """

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        num_experts_per_tok: int,
        moe_intermediate_size: int,
        shared_expert_intermediate_size: int,
        aux_loss_coef: float = 0.01,
        z_loss_coef: float = 0.001,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.aux_loss_coef = aux_loss_coef
        self.z_loss_coef = z_loss_coef

        self.router = nn.Linear(d_model, num_experts, bias=False)

        # Packed SwiGLU routed experts: (E, 2 * d_ff, d_model) and (E, d_model, d_ff)
        self.w_gate_up = nn.Parameter(
            torch.empty(num_experts, 2 * moe_intermediate_size, d_model)
        )
        self.w_down = nn.Parameter(
            torch.empty(num_experts, d_model, moe_intermediate_size)
        )

        # Shared expert + Qwen-style sigmoid gate
        self.shared_expert = SwiGLUExpert(d_model, shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(d_model, 1, bias=False)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.router.weight, std=0.02)
        nn.init.normal_(self.w_gate_up, std=0.02)
        nn.init.normal_(self.w_down, std=0.02)
        nn.init.normal_(self.shared_expert_gate.weight, std=0.02)

    def _grouped_mm_dtype(self, x: torch.Tensor) -> torch.dtype | None:
        if not (
            HAS_GROUPED_MM
            and x.is_cuda
            and (self.d_model % 8 == 0)
            and (self.moe_intermediate_size % 8 == 0)
        ):
            return None
        if x.dtype in (torch.bfloat16, torch.float16):
            return x.dtype
        if torch.is_autocast_enabled("cuda"):
            ac_dtype = torch.get_autocast_dtype("cuda")
            if ac_dtype in (torch.bfloat16, torch.float16):
                return ac_dtype
        return None

    def _can_use_grouped_mm(self, x: torch.Tensor) -> bool:
        return self._grouped_mm_dtype(x) is not None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (output, aux_loss)."""
        B, T, D = x.shape
        x_flat = x.reshape(-1, D)
        N = x_flat.shape[0]

        router_logits = self.router(x_flat)
        router_probs = F.softmax(router_logits.float(), dim=-1)
        top_weights, top_indices = torch.topk(router_probs, k=self.top_k, dim=-1)
        top_weights = (top_weights / top_weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(
            x.dtype
        )

        if self.training:
            one_hot = F.one_hot(top_indices, num_classes=self.num_experts).float()
            tokens_per_expert = one_hot.mean(dim=(0, 1))
            prob_per_expert = router_probs.mean(dim=0)
            load_loss = self.num_experts * torch.sum(tokens_per_expert * prob_per_expert)
            z_loss = torch.logsumexp(router_logits.float(), dim=-1).pow(2).mean()
            aux_loss = self.aux_loss_coef * load_loss + self.z_loss_coef * z_loss
        else:
            aux_loss = x.new_zeros((), dtype=torch.float32)

        flat_expert_ids = top_indices.reshape(-1)
        flat_weights = top_weights.reshape(-1)
        token_ids = (
            torch.arange(N, device=x.device).unsqueeze(1).expand(N, self.top_k).reshape(-1)
        )

        order = torch.argsort(flat_expert_ids, stable=True)
        sorted_experts = flat_expert_ids[order]
        sorted_tokens = token_ids[order]
        sorted_weights = flat_weights[order]

        routed_out = torch.zeros_like(x_flat)

        if self._can_use_grouped_mm(x_flat):
            mm_dtype = self._grouped_mm_dtype(x_flat) or x_flat.dtype
            # Zero-sync GPU-only CUTLASS grouped GEMM dispatch (2 kernel launches total!)
            counts_gpu = torch.bincount(sorted_experts, minlength=self.num_experts)
            offs = torch.cumsum(counts_gpu, dim=0, dtype=torch.int32)
            inp = x_flat.index_select(0, sorted_tokens).to(mm_dtype).contiguous()
            w_gu = self.w_gate_up.to(mm_dtype).transpose(-1, -2)  # (E, D, 2 * d_ff)
            w_dn = self.w_down.to(mm_dtype).transpose(-1, -2)  # (E, d_ff, D)
            gu = torch._grouped_mm(inp, w_gu, offs=offs)
            gate, up = gu.chunk(2, dim=-1)
            h = (F.silu(gate) * up).contiguous()
            out_sorted = torch._grouped_mm(h, w_dn, offs=offs) * sorted_weights.to(mm_dtype).unsqueeze(-1)
            routed_out.index_add_(0, sorted_tokens, out_sorted.to(routed_out.dtype))
        else:
            counts = torch.bincount(sorted_experts, minlength=self.num_experts).tolist()
            offset = 0
            for e, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                tok_slice = sorted_tokens[offset : offset + cnt]
                w_slice = sorted_weights[offset : offset + cnt].unsqueeze(-1)
                inp = x_flat.index_select(0, tok_slice)
                gu = F.linear(inp, self.w_gate_up[e])
                gate, up = gu.chunk(2, dim=-1)
                out_e = F.linear(F.silu(gate) * up, self.w_down[e]) * w_slice
                routed_out.index_add_(0, tok_slice, out_e.to(routed_out.dtype))
                offset += cnt

        shared = torch.sigmoid(self.shared_expert_gate(x_flat)) * self.shared_expert(x_flat)
        out = (routed_out + shared).view(B, T, D)
        return out, aux_loss
