from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectedSinusoidalPositionEmbeddings(nn.Module):
    """Theta-compatible sinusoidal [row, col] embeddings mixed with LAPE layer/shape vectors."""

    def __init__(
        self,
        embedding_dim: int,
        pos_columns: tuple[int, ...] = (1, 2),
        extra_dim: int = 0,
    ) -> None:
        super().__init__()
        if embedding_dim % 2 != 0:
            raise ValueError("embedding_dim must be even")
        self.embedding_dim = embedding_dim
        self.pos_columns = list(pos_columns)
        self.extra_dim = extra_dim
        self.mix = nn.Linear(
            len(self.pos_columns) * embedding_dim + extra_dim, embedding_dim
        )
        div_term = torch.exp(
            torch.arange(0, embedding_dim, 2, dtype=torch.float32)
            * (-math.log(10000.0) / embedding_dim)
        )
        self.div_term: torch.Tensor
        self.register_buffer("div_term", div_term)

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        lape_proj: torch.Tensor | None = None,
    ) -> torch.Tensor:
        angles = pos[..., self.pos_columns].unsqueeze(-1).float() * self.div_term
        pos_emb = torch.stack([torch.sin(angles), torch.cos(angles)], dim=-1).flatten(-2)
        pos_emb = pos_emb.flatten(-2).to(x.dtype)
        if lape_proj is not None:
            if lape_proj.shape[1] == 1:
                lape_proj = lape_proj.expand(-1, pos_emb.shape[1], -1)
            combined = torch.cat([lape_proj.to(x.dtype), pos_emb], dim=-1)
        else:
            combined = pos_emb
        return x + self.mix(combined)


class LearnedNullDescription(nn.Module):
    """Replaces missing/dropped description vectors with a learned null embedding (CFG)."""

    def __init__(self, dim: int, drop_prob: float = 0.1) -> None:
        super().__init__()
        self.dim = dim
        self.drop_prob = drop_prob
        self.null = nn.Parameter(torch.empty(dim))
        nn.init.normal_(self.null, std=0.02)

    def forward(
        self, description: torch.Tensor | None, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        if description is None:
            return self.null.to(device=device, dtype=dtype).view(1, 1, self.dim).expand(batch_size, 1, -1)

        if description.ndim == 2:
            description = description.unsqueeze(1)  # (B, 1, D)
        description = description.to(device=device, dtype=dtype)

        # Replace all-zero vectors with learned null vector
        is_zero = (description == 0).all(dim=(1, 2), keepdim=True)
        if self.training and self.drop_prob > 0.0:
            drop_mask = torch.rand(batch_size, 1, 1, device=device) < self.drop_prob
            mask = is_zero | drop_mask
        else:
            mask = is_zero
        null_vec = self.null.to(device=device, dtype=dtype).view(1, 1, self.dim)
        return torch.where(mask, null_vec, description)


class ConditionEmbedder(nn.Module):
    """Bottlenecks 512-d text description embeddings to 128-d for DiT AdaLN-Zero."""

    def __init__(self, input_dim: int, condition_dim: int) -> None:
        super().__init__()
        self.bottleneck = nn.Sequential(
            nn.Linear(input_dim, condition_dim),
            nn.SiLU(),
            nn.Linear(condition_dim, condition_dim),
            nn.LayerNorm(condition_dim),
        )

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        return self.bottleneck(signal)


class AdaLNZeroHead(nn.Module):
    """DiT AdaLN-Zero modulation head (zero-initialized for identity startup)."""

    def __init__(self, condition_dim: int, d_model: int, chunks: int = 6) -> None:
        super().__init__()
        self.chunks = chunks
        self.linear = nn.Linear(condition_dim, chunks * d_model)
        self.zero_()

    def zero_(self) -> None:
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, condition: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.linear(F.silu(condition)).chunk(self.chunks, dim=-1)


class NormalGaussianSampler(nn.Module):
    """Variational Gaussian bottleneck matching Theta's cVAE (2x token compression)."""

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.fc_mean = nn.Linear(latent_dim, latent_dim)
        self.fc_logvar = nn.Linear(latent_dim, latent_dim)

    def forward(
        self, h: torch.Tensor, sample: bool | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (z, mean, logvar)."""
        mean = self.fc_mean(h)
        logvar = self.fc_logvar(h).clamp(-20.0, 10.0)
        do_sample = self.training if sample is None else sample
        if do_sample:
            std = torch.exp(0.5 * logvar)
            z = mean + std * torch.randn_like(std)
        else:
            z = mean
        return z, mean, logvar

    @staticmethod
    def kl_divergence(
        mean: torch.Tensor, logvar: torch.Tensor, token_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Mean per-element KL(N(mean, var) || N(0, I)) over valid tokens."""
        kl = -0.5 * (1.0 + logvar.float() - mean.float().pow(2) - logvar.float().exp())
        if token_mask is not None:
            m = token_mask.float().unsqueeze(-1)
            denom = (m.sum() * mean.shape[-1]).clamp_min(1.0)
            return (kl * m).sum() / denom
        return kl.mean()
