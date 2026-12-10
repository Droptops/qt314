from __future__ import annotations

import torch
import torch.nn as nn

from .gated_deltanet import RMSNorm


class HyperConnection(nn.Module):
    """Qwen4 4-branch Gated Residual / Hyper-Connection (Zhu et al., ICLR 2025).

    Maintains H parallel residual streams of shape (B, T, H, D).
    Before a sub-layer F:
      - Mixes H streams into 1 sub-layer input h_in = sum_i H_pre[i] * stream[i]
      - Computes y = F(h_in)
      - Updates streams: stream_next = H_res @ stream + H_post * y

    Initialized so that at step 0: H_res = I_H, H_pre selects stream (layer_idx % H),
    and H_post writes to that stream (with tiny dynamic residual perturbations), ensuring
    identical initial gradient flow to standard residual connections.
    """

    def __init__(
        self,
        d_model: int,
        hc_count: int = 4,
        hc_lowrank: int = 128,
        layer_idx: int = 0,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.hc_count = hc_count
        self.hc_lowrank = hc_lowrank

        self.norm = RMSNorm(d_model, eps=rms_norm_eps)
        # Low-rank bottleneck projecting flattened H streams -> dynamic mixing weights
        self.down = nn.Linear(hc_count * d_model, hc_lowrank, bias=False)
        # Dynamic coefficients for H_pre (H), H_post (H), and H_res (H * H)
        self.to_pre = nn.Linear(hc_lowrank, hc_count, bias=False)
        self.to_post = nn.Linear(hc_lowrank, hc_count, bias=False)
        self.to_res = nn.Linear(hc_lowrank, hc_count * hc_count, bias=False)

        # Dynamic gating scales initialized small (0.01) for stable startup
        self.alpha_pre = nn.Parameter(torch.full((1,), 0.01))
        self.alpha_post = nn.Parameter(torch.full((1,), 0.01))
        self.alpha_res = nn.Parameter(torch.full((1,), 0.01))

        # Static identity-initialized biases
        active = layer_idx % hc_count
        init_pre = torch.zeros(hc_count)
        init_pre[active] = 1.0
        init_post = torch.zeros(hc_count)
        init_post[active] = 1.0
        self.static_pre = nn.Parameter(init_pre)
        self.static_post = nn.Parameter(init_post)
        self.static_res = nn.Parameter(torch.eye(hc_count))

        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.to_pre.weight)
        nn.init.zeros_(self.to_post.weight)
        nn.init.zeros_(self.to_res.weight)

    def mix_in(
        self, streams: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute sub-layer input and dynamic mixing tensors from (B, T, H, D) streams."""
        B, T, H, D = streams.shape
        normed = self.norm(streams).reshape(B, T, H * D)
        low = torch.tanh(self.down(normed))

        h_pre = (self.alpha_pre * torch.tanh(self.to_pre(low)) + self.static_pre).to(streams.dtype)  # (B, T, H)
        h_post = (self.alpha_post * torch.tanh(self.to_post(low)) + self.static_post).to(streams.dtype)  # (B, T, H)
        h_res = (
            self.alpha_res * torch.tanh(self.to_res(low)).view(B, T, H, H)
            + self.static_res
        ).to(streams.dtype)  # (B, T, H, H)

        layer_input = torch.matmul(h_pre.unsqueeze(-2), streams).squeeze(-2)
        return layer_input, h_post, h_res

    @staticmethod
    def mix_out(
        streams: torch.Tensor,
        layer_output: torch.Tensor,
        h_post: torch.Tensor,
        h_res: torch.Tensor,
    ) -> torch.Tensor:
        """Apply H_res @ streams + H_post * layer_output."""
        y = layer_output.to(streams.dtype)
        mixed = torch.matmul(h_res, streams)
        added = h_post.unsqueeze(-1) * y.unsqueeze(2)
        return mixed + added
