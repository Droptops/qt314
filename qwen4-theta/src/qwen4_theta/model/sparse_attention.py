from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gated_deltanet import RMSNorm


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def _apply_partial_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if rotary_dim == 0:
        return q, k
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_rot = (q_rot * cos) + (_rotate_half(q_rot) * sin)
    k_rot = (k_rot * cos) + (_rotate_half(k_rot) * sin)
    return torch.cat([q_rot, q_pass], dim=-1), torch.cat([k_rot, k_pass], dim=-1)


class PartialRotaryEmbedding(nn.Module):
    """Partial RoPE matching Qwen4's partial_rotary_factor=0.25.

    Computes and caches `inv_freq` lazily on the target device rather than registering a
    `persistent=False` buffer, preventing Hugging Face `PreTrainedModel.from_pretrained()`
    meta-device materialization from leaving uninitialized heap garbage/NaNs in `inv_freq`.
    """

    def __init__(self, rotary_dim: int, theta: float = 1_000_000.0) -> None:
        super().__init__()
        self.rotary_dim = rotary_dim
        self.theta = float(theta)
        self._cached_inv_freq: torch.Tensor | None = None

    def _get_inv_freq(self, device: torch.device) -> torch.Tensor:
        if self._cached_inv_freq is None or self._cached_inv_freq.device != device:
            self._cached_inv_freq = 1.0 / (
                self.theta
                ** (
                    torch.arange(0, self.rotary_dim, 2, device=device, dtype=torch.float32)
                    / self.rotary_dim
                )
            )
        return self._cached_inv_freq

    def forward(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self._get_inv_freq(device)
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)  # (T, rotary_dim)
        cos = emb.cos()[None, None, :, :].to(dtype)
        sin = emb.sin()[None, None, :, :].to(dtype)
        return cos, sin


class BidirectionalQwenSparseAttention(nn.Module):
    """Bidirectional Qwen4 Sparse Attention with GQA, QK-RMSNorm, Partial RoPE,
    learned MQA Sparse Indexer, and sigmoid output gate.

    - When seq_len <= indexer_budget: runs exact bidirectional Flash/SDPA attention.
    - When seq_len > indexer_budget: runs bidirectional block-sparse attention,
      selecting the top-(indexer_budget / block_size) key/value blocks anywhere in
      the network per query block via the lightweight MQA indexer.
    """

    def __init__(
        self,
        d_model: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int = 128,
        partial_rotary_factor: float = 0.25,
        rope_theta: float = 1_000_000.0,
        indexer_n_heads: int = 4,
        indexer_head_dim: int = 64,
        indexer_budget: int = 2048,
        indexer_block_size: int = 64,
        use_output_gate: bool = True,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")

        self.d_model = d_model
        self.num_heads = num_attention_heads
        self.num_kv_heads = num_key_value_heads
        self.kv_repeat = num_attention_heads // num_key_value_heads
        self.head_dim = head_dim
        self.rotary_dim = int(head_dim * partial_rotary_factor)
        self.rotary_dim -= self.rotary_dim % 2  # ensure even
        self.indexer_n_heads = indexer_n_heads
        self.indexer_head_dim = indexer_head_dim
        self.indexer_budget = indexer_budget
        self.indexer_block_size = indexer_block_size
        self.use_output_gate = use_output_gate

        self.q_proj = nn.Linear(d_model, num_attention_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, num_key_value_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_key_value_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_attention_heads * head_dim, d_model, bias=False)

        self.q_norm = RMSNorm(head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(head_dim, eps=rms_norm_eps)

        if use_output_gate:
            self.g_proj = nn.Linear(d_model, num_attention_heads * head_dim, bias=False)
        else:
            self.g_proj = None

        self.rope = (
            PartialRotaryEmbedding(self.rotary_dim, theta=rope_theta)
            if self.rotary_dim > 0
            else None
        )

        # Qwen4 MQA Sparse Indexer: 4 query heads, 1 shared key head
        self.idx_q_proj = nn.Linear(d_model, indexer_n_heads * indexer_head_dim, bias=False)
        self.idx_k_proj = nn.Linear(d_model, indexer_head_dim, bias=False)
        self.idx_w_proj = nn.Linear(d_model, indexer_n_heads, bias=False)
        self.idx_k_norm = RMSNorm(indexer_head_dim, eps=rms_norm_eps)

    def _sparse_block_attention(
        self,
        x: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        """Bidirectional top-k block-sparse attention for long whole-network sequences."""
        B, H, T, D = q.shape
        bs = self.indexer_block_size
        pad = (bs - (T % bs)) % bs
        if pad:
            x_pad = F.pad(x, (0, 0, 0, pad))
            q_pad = F.pad(q, (0, 0, 0, pad))
            k_pad = F.pad(k, (0, 0, 0, pad))
            v_pad = F.pad(v, (0, 0, 0, pad))
        else:
            x_pad, q_pad, k_pad, v_pad = x, q, k, v

        T_pad = x_pad.shape[1]
        num_blocks = T_pad // bs
        top_k = max(1, min(num_blocks, self.indexer_budget // bs))

        # Pool block representations for O((T/bs)^2) lightweight indexer scoring
        x_blk = x_pad.view(B, num_blocks, bs, self.d_model).mean(dim=2)  # (B, Nb, d_model)
        iq = self.idx_q_proj(x_blk).view(B, num_blocks, self.indexer_n_heads, self.indexer_head_dim)
        ik = self.idx_k_norm(self.idx_k_proj(x_blk))  # (B, Nb, D_idx)
        iw = F.softplus(self.idx_w_proj(x_blk))  # (B, Nb, H_idx)

        # Indexer score S[b, qb, kb] = sum_h iw[b, qb, h] * ReLU(iq[b, qb, h] . ik[b, kb])
        raw_scores = torch.einsum("bqhd,bkd->bqkh", iq.float(), ik.float())
        raw_scores = F.relu(raw_scores) * (self.indexer_head_dim ** -0.5)
        blk_scores = (raw_scores * iw.float().unsqueeze(2)).sum(dim=-1)  # (B, Nb, Nb)

        # Always keep self-block + top_k highest-scoring blocks (bidirectional)
        eye_boost = torch.eye(num_blocks, device=x.device, dtype=blk_scores.dtype) * 1e4
        top_vals, top_idx = torch.topk(blk_scores + eye_boost.unsqueeze(0), k=top_k, dim=-1)
        # Straight-through gate so gradients flow into indexer parameters during training
        gate_weights = torch.sigmoid(top_vals - top_vals.detach())  # = 0.5 in fwd, non-zero grad

        # Reshape Q, K, V into blocks: (B, H, Nb, bs, D)
        q_blk = q_pad.reshape(B, H, num_blocks, bs, D)
        k_blk = k_pad.reshape(B, H, num_blocks, bs, D)
        v_blk = v_pad.reshape(B, H, num_blocks, bs, D)

        # Gather selected K/V blocks per query block: (B, H, Nb, top_k, bs, D) -> (B*Nb, H, top_k*bs, D)
        gather_idx = top_idx.unsqueeze(1).unsqueeze(-1).unsqueeze(-1).expand(B, H, num_blocks, top_k, bs, D)
        k_exp = k_blk.unsqueeze(2).expand(B, H, num_blocks, num_blocks, bs, D)
        v_exp = v_blk.unsqueeze(2).expand(B, H, num_blocks, num_blocks, bs, D)
        k_sel = (
            torch.gather(k_exp, dim=3, index=gather_idx)
            .transpose(1, 2)
            .reshape(B * num_blocks, H, top_k * bs, D)
        )
        v_sel = (
            torch.gather(v_exp, dim=3, index=gather_idx)
            .transpose(1, 2)
            .reshape(B * num_blocks, H, top_k * bs, D)
        )
        q_flat = q_blk.transpose(1, 2).reshape(B * num_blocks, H, bs, D)

        attn_mask = None
        if pad > 0:
            valid = torch.arange(T_pad, device=x.device) < T
            valid_blk = valid.view(1, 1, num_blocks, bs).expand(B, num_blocks, num_blocks, bs)
            m_idx = top_idx.unsqueeze(-1).expand(B, num_blocks, top_k, bs)
            m_sel = torch.gather(valid_blk, dim=2, index=m_idx).reshape(B * num_blocks, 1, 1, top_k * bs)
            attn_mask = m_sel

        # Apply subtle indexer STE multiplier (1.0 in forward pass) so indexer receives gradients
        idx_ste = (2.0 * gate_weights).mean(dim=-1).view(B * num_blocks, 1, 1, 1).to(v_sel.dtype)
        out = F.scaled_dot_product_attention(
            q_flat, k_sel, v_sel * idx_ste, attn_mask=attn_mask, is_causal=False
        )
        out = out.reshape(B, num_blocks, H, bs, D).transpose(1, 2).reshape(B, H, T_pad, D)
        return out[:, :, :T, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        if self.rope is not None:
            cos, sin = self.rope(T, x.device, q.dtype)
            q, k = _apply_partial_rope(q, k, cos, sin, self.rotary_dim)

        if self.kv_repeat > 1:
            k = k.repeat_interleave(self.kv_repeat, dim=1)
            v = v.repeat_interleave(self.kv_repeat, dim=1)

        if T <= self.indexer_budget:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            # Keep indexer parameters in the autograd graph during dense-window DDP training
            if self.training:
                dummy = (
                    self.idx_q_proj.weight.sum()
                    + self.idx_k_proj.weight.sum()
                    + self.idx_w_proj.weight.sum()
                    + self.idx_k_norm.weight.sum()
                ) * 0.0
                out = out + dummy.to(out.dtype)
        else:
            out = self._sparse_block_attention(x, q, k, v)

        out = out.transpose(1, 2).contiguous().view(B, T, self.num_heads * self.head_dim)
        if self.g_proj is not None:
            out = out * torch.sigmoid(self.g_proj(x))
        return self.o_proj(out)
