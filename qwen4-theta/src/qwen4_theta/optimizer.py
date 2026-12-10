from __future__ import annotations

import math
from typing import Iterable

import torch
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step Newton-Schulz orthogonalization (Jordan et al., Muon).

    Supports both 2D matrices `(M, N)` and batched 3D tensors `(E, M, N)` (e.g., packed
    Qwen4 MoE expert weight matrices, orthogonalizing each expert matrix independently!).
    """
    if G.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D tensor for Newton-Schulz, got shape {tuple(G.shape)}")
    a, b, c = (3.4445, -4.7750, 2.0315)
    # Run iterations in bf16 on CUDA for speed (matching Muon / Theta), fp32 on CPU
    compute_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G.to(dtype=compute_dtype)

    transposed = X.shape[-2] > X.shape[-1]
    if transposed:
        X = X.transpose(-2, -1)

    # Normalize spectral norm upper bound per 2D matrix
    norm = X.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)
    X = X / norm

    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.transpose(-2, -1)
    return X


class MuonAdamW(Optimizer):
    """Theta's hybrid optimizer extended for Qwen4 packed 3D MoE experts.

    - Applies **Muon** (Nesterov momentum + 5-step Newton-Schulz orthogonalization +
      aspect-ratio RMS scaling `sqrt(max(1, M / N))`) to:
        * Hidden 2D linear matrices (`weight` inside transformer/DeltaNet/attention/MoE)
        * Packed 3D MoE expert tensors `(num_experts, out_dim, in_dim)` — orthogonalizing
          each expert matrix independently!
    - Applies **AdamW** to:
        * Input/output head projections (`input_layer`, `output_layer`, `sampler`)
        * AdaLN / Hyper-Connection / router / conv1d / norms / biases / 1D parameters.
    """

    def __init__(
        self,
        param_groups: list[dict],
        muon_lr: float = 2e-3,
        adamw_lr: float = 3e-4,
        muon_momentum: float = 0.95,
        muon_nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        defaults = dict(
            lr=adamw_lr,
            muon_lr=muon_lr,
            momentum=muon_momentum,
            nesterov=muon_nesterov,
            ns_steps=ns_steps,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            use_muon=False,
        )
        super().__init__(param_groups, defaults)

    @classmethod
    def from_model(
        cls,
        model: torch.nn.Module,
        muon_lr: float = 2e-3,
        adamw_lr: float = 3e-4,
        weight_decay: float = 0.01,
        muon_momentum: float = 0.95,
        ns_steps: int = 5,
    ) -> "MuonAdamW":
        """Automatically partition Qwen4-Theta parameters into Muon vs AdamW groups."""
        muon_params: list[torch.nn.Parameter] = []
        adamw_decay: list[torch.nn.Parameter] = []
        adamw_no_decay: list[torch.nn.Parameter] = []

        adamw_only_substrings = (
            "input_layer",
            "output_layer",
            "lape_proj",
            "position_embedding",
            "sampler",
            "null_description",
            "description_embedder",
            "adaln",
            "hc_attn",
            "hc_moe",
            "router",
            "conv1d",
            "norm",
        )

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            is_excluded = any(sub in name for sub in adamw_only_substrings)
            is_matrix_like = (param.ndim == 2 and min(param.shape) >= 16) or (
                param.ndim == 3 and ("w_gate_up" in name or "w_down" in name)
            )
            if is_matrix_like and not is_excluded:
                muon_params.append(param)
            elif param.ndim >= 2 and not name.endswith(".bias") and "norm" not in name:
                adamw_decay.append(param)
            else:
                adamw_no_decay.append(param)

        groups: list[dict] = []
        if muon_params:
            groups.append(
                {
                    "params": muon_params,
                    "use_muon": True,
                    "lr": muon_lr,
                    "weight_decay": weight_decay,
                    "momentum": muon_momentum,
                    "nesterov": True,
                    "ns_steps": ns_steps,
                }
            )
        if adamw_decay:
            groups.append(
                {
                    "params": adamw_decay,
                    "use_muon": False,
                    "lr": adamw_lr,
                    "weight_decay": weight_decay,
                }
            )
        if adamw_no_decay:
            groups.append(
                {
                    "params": adamw_no_decay,
                    "use_muon": False,
                    "lr": adamw_lr,
                    "weight_decay": 0.0,
                }
            )
        return cls(
            groups,
            muon_lr=muon_lr,
            adamw_lr=adamw_lr,
            muon_momentum=muon_momentum,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            if group["use_muon"]:
                momentum = group["momentum"]
                nesterov = group["nesterov"]
                ns_steps = group["ns_steps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)
                    update = g.add(buf, alpha=momentum) if nesterov else buf

                    orth = zeropower_via_newtonschulz5(update, steps=ns_steps)
                    # RMS-matched scaling from Muon: sqrt(max(1, out_dim / in_dim))
                    scale = math.sqrt(max(1.0, p.shape[-2] / p.shape[-1]))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth.to(p.dtype), alpha=-lr * scale)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    state["step"] += 1
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bc1 = 1.0 - beta1 ** state["step"]
                    bc2 = 1.0 - beta2 ** state["step"]
                    step_size = lr / bc1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_((exp_avg / denom).to(p.dtype), alpha=-step_size)

        return loss


def cosine_warmup_lr_multiplier(
    step: int, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.1
) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    if step >= total_steps:
        return min_lr_ratio
    progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine
