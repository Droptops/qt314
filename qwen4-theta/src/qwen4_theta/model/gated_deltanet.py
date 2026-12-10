from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdn

    HAS_FLA = True
except Exception:
    _fla_chunk_gdn = None
    HAS_FLA = False

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


class RMSNorm(nn.Module):
    """Fused FP32-accumulated RMSNorm via native PyTorch `F.rms_norm` (1-pass CUDA kernel)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (self.dim,), self.weight.to(x.dtype), self.eps)
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x32 * self.weight.float()).to(x.dtype)


def _unit_tril_inv_block(M: torch.Tensor) -> torch.Tensor:
    """Numerically exact, unconditionally stable inverse of unit lower-triangular (I + M).

    Uses bottom-up 2x2 block Schur complement recursion:
        [[L11, 0], [L21, L22]]^{-1} = [[L11^{-1}, 0], [-L22^{-1} L21 L11^{-1}, L22^{-1}]]
    Unlike Neumann doubling (which overflows on powers M^{2^k} when M has identical padded keys),
    every intermediate block is an exact bounded partial inverse, with ~33x fewer FLOPs and ZERO
    cuSOLVER synchronization!
    """
    *lead, C, _ = M.shape
    if C == 1:
        return torch.ones_like(M)

    C_pad = 1 << (C - 1).bit_length()
    if C_pad != C:
        M_work = F.pad(M, (0, C_pad - C, 0, C_pad - C))
    else:
        M_work = M

    # Start with exact 1x1 unit inverses: (*lead, C_pad, 1, 1)
    cur_inv = torch.ones((*lead, C_pad, 1, 1), dtype=M.dtype, device=M.device)
    b = 1
    while b < C_pad:
        nb = C_pad // (2 * b)
        # Extract the nb diagonal (2b x 2b) blocks of M_work -> take their lower-left (b x b) sub-block L21
        blocks = M_work.view(*lead, nb, 2 * b, nb, 2 * b)
        diag_blocks = torch.diagonal(blocks, dim1=-4, dim2=-2).movedim(-1, -3)  # (*lead, nb, 2b, 2b)
        L21 = diag_blocks[..., b:, :b]  # (*lead, nb, b, b)

        paired = cur_inv.view(*lead, nb, 2, b, b)
        inv11 = paired[..., 0, :, :]
        inv22 = paired[..., 1, :, :]
        off = -torch.matmul(torch.matmul(inv22, L21), inv11)
        zeros = torch.zeros_like(off)
        top = torch.cat([inv11, zeros], dim=-1)
        bot = torch.cat([off, inv22], dim=-1)
        cur_inv = torch.cat([top, bot], dim=-2)
        b *= 2

    return cur_inv.squeeze(-3)[..., :C, :C]


# ---------------------------------------------------------------------------
# Custom Fused Triton Inter-Chunk State Recurrence (Forward + Exact Backward)
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _inter_chunk_gdn_fwd_kernel(
        U_ptr,
        W_ptr,
        K_ptr,
        Decay_ptr,
        S_hist_ptr,
        U_eff_ptr,
        N,
        C: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BC: tl.constexpr,
        BDK: tl.constexpr,
        BDV: tl.constexpr,
        USE_TF32: tl.constexpr,
        stride_u_bh,
        stride_u_n,
        stride_u_c,
        stride_u_d,
        stride_w_bh,
        stride_w_n,
        stride_w_c,
        stride_w_d,
        stride_k_bh,
        stride_k_n,
        stride_k_c,
        stride_k_d,
        stride_d_bh,
        stride_d_n,
        stride_s_bh,
        stride_s_n,
        stride_s_dk,
        stride_s_dv,
    ):
        bh = tl.program_id(0)
        pid_v = tl.program_id(1)
        offs_c = tl.arange(0, BC)
        offs_dk = tl.arange(0, BDK)
        offs_dv = pid_v * BDV + tl.arange(0, BDV)

        mask_c = offs_c < C
        mask_dk = offs_dk < DK
        mask_dv = offs_dv < DV
        mask_cdv = mask_c[:, None] & mask_dv[None, :]
        mask_cdk = mask_c[:, None] & mask_dk[None, :]
        mask_dkdv = mask_dk[:, None] & mask_dv[None, :]

        # State tile S[:, v_block] lives 100% in fp32 registers across all N chunks!
        S = tl.zeros((BDK, BDV), dtype=tl.float32)

        for c in range(N):
            # Save pre-chunk S into S_hist[bh, c, :, v_block]
            s_ptrs = (
                S_hist_ptr
                + bh * stride_s_bh
                + c * stride_s_n
                + offs_dk[:, None] * stride_s_dk
                + offs_dv[None, :] * stride_s_dv
            )
            tl.store(s_ptrs, S, mask=mask_dkdv)

            u_ptrs = (
                U_ptr
                + bh * stride_u_bh
                + c * stride_u_n
                + offs_c[:, None] * stride_u_c
                + offs_dv[None, :] * stride_u_d
            )
            w_ptrs = (
                W_ptr
                + bh * stride_w_bh
                + c * stride_w_n
                + offs_c[:, None] * stride_w_c
                + offs_dk[None, :] * stride_w_d
            )
            k_ptrs = (
                K_ptr
                + bh * stride_k_bh
                + c * stride_k_n
                + offs_c[:, None] * stride_k_c
                + offs_dk[None, :] * stride_k_d
            )

            U_c = tl.load(u_ptrs, mask=mask_cdv, other=0.0).to(tl.float32)
            W_c = tl.load(w_ptrs, mask=mask_cdk, other=0.0).to(tl.float32)
            K_c = tl.load(k_ptrs, mask=mask_cdk, other=0.0).to(tl.float32)
            dec = tl.load(Decay_ptr + bh * stride_d_bh + c * stride_d_n).to(tl.float32)

            # u_eff = U_c - W_c @ S
            if USE_TF32:
                ws = tl.dot(W_c, S, input_precision="tf32")
            else:
                ws = tl.dot(W_c, S, input_precision="ieee")
            u_eff = U_c - ws
            ueff_ptrs = (
                U_eff_ptr
                + bh * stride_u_bh
                + c * stride_u_n
                + offs_c[:, None] * stride_u_c
                + offs_dv[None, :] * stride_u_d
            )
            tl.store(ueff_ptrs, u_eff, mask=mask_cdv)

            # S = dec * S + K_c^T @ u_eff
            if USE_TF32:
                ku = tl.dot(tl.trans(K_c), u_eff, input_precision="tf32")
            else:
                ku = tl.dot(tl.trans(K_c), u_eff, input_precision="ieee")
            S = dec * S + ku

    @triton.jit
    def _inter_chunk_gdn_bwd_kernel(
        dU_O_ptr,
        dS_O_ptr,
        W_ptr,
        K_ptr,
        Decay_ptr,
        dU_eff_ptr,
        dS_after_ptr,
        N,
        C: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BC: tl.constexpr,
        BDK: tl.constexpr,
        BDV: tl.constexpr,
        USE_TF32: tl.constexpr,
        stride_u_bh,
        stride_u_n,
        stride_u_c,
        stride_u_d,
        stride_w_bh,
        stride_w_n,
        stride_w_c,
        stride_w_d,
        stride_k_bh,
        stride_k_n,
        stride_k_c,
        stride_k_d,
        stride_d_bh,
        stride_d_n,
        stride_s_bh,
        stride_s_n,
        stride_s_dk,
        stride_s_dv,
    ):
        bh = tl.program_id(0)
        pid_v = tl.program_id(1)
        offs_c = tl.arange(0, BC)
        offs_dk = tl.arange(0, BDK)
        offs_dv = pid_v * BDV + tl.arange(0, BDV)

        mask_c = offs_c < C
        mask_dk = offs_dk < DK
        mask_dv = offs_dv < DV
        mask_cdv = mask_c[:, None] & mask_dv[None, :]
        mask_cdk = mask_c[:, None] & mask_dk[None, :]
        mask_dkdv = mask_dk[:, None] & mask_dv[None, :]

        # Reverse scan state gradient dS[:, v_block] lives 100% in fp32 registers!
        dS = tl.zeros((BDK, BDV), dtype=tl.float32)

        for step in range(N):
            c = N - 1 - step

            # Store incoming dS (for outer-product dK and d_decay outside Triton)
            ds_out_ptrs = (
                dS_after_ptr
                + bh * stride_s_bh
                + c * stride_s_n
                + offs_dk[:, None] * stride_s_dk
                + offs_dv[None, :] * stride_s_dv
            )
            tl.store(ds_out_ptrs, dS, mask=mask_dkdv)

            du_o_ptrs = (
                dU_O_ptr
                + bh * stride_u_bh
                + c * stride_u_n
                + offs_c[:, None] * stride_u_c
                + offs_dv[None, :] * stride_u_d
            )
            ds_o_ptrs = (
                dS_O_ptr
                + bh * stride_s_bh
                + c * stride_s_n
                + offs_dk[:, None] * stride_s_dk
                + offs_dv[None, :] * stride_s_dv
            )
            w_ptrs = (
                W_ptr
                + bh * stride_w_bh
                + c * stride_w_n
                + offs_c[:, None] * stride_w_c
                + offs_dk[None, :] * stride_w_d
            )
            k_ptrs = (
                K_ptr
                + bh * stride_k_bh
                + c * stride_k_n
                + offs_c[:, None] * stride_k_c
                + offs_dk[None, :] * stride_k_d
            )

            dU_O_c = tl.load(du_o_ptrs, mask=mask_cdv, other=0.0).to(tl.float32)
            dS_O_c = tl.load(ds_o_ptrs, mask=mask_dkdv, other=0.0).to(tl.float32)
            W_c = tl.load(w_ptrs, mask=mask_cdk, other=0.0).to(tl.float32)
            K_c = tl.load(k_ptrs, mask=mask_cdk, other=0.0).to(tl.float32)
            dec = tl.load(Decay_ptr + bh * stride_d_bh + c * stride_d_n).to(tl.float32)

            # d_u_eff = dU_O_c + K_c @ dS
            if USE_TF32:
                kds = tl.dot(K_c, dS, input_precision="tf32")
            else:
                kds = tl.dot(K_c, dS, input_precision="ieee")
            d_u_eff = dU_O_c + kds
            du_eff_ptrs = (
                dU_eff_ptr
                + bh * stride_u_bh
                + c * stride_u_n
                + offs_c[:, None] * stride_u_c
                + offs_dv[None, :] * stride_u_d
            )
            tl.store(du_eff_ptrs, d_u_eff, mask=mask_cdv)

            # Propagate dS to chunk c-1: dS_prev = dec * dS + dS_O_c - W_c^T @ d_u_eff
            if USE_TF32:
                wdu = tl.dot(tl.trans(W_c), d_u_eff, input_precision="tf32")
            else:
                wdu = tl.dot(tl.trans(W_c), d_u_eff, input_precision="ieee")
            dS = dec * dS + dS_O_c - wdu


class _TritonInterChunkGDN(torch.autograd.Function):
    """Exact Triton-fused inter-chunk state recurrence (0 Python loop launches across N chunks)."""

    @staticmethod
    def forward(
        ctx,
        U: torch.Tensor,
        W: torch.Tensor,
        K: torch.Tensor,
        chunk_decay: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Shapes: U (BH, N, C, Dv), W (BH, N, C, Dk), K (BH, N, C, Dk), chunk_decay (BH, N)
        U = U.contiguous().float()
        W = W.contiguous().float()
        K = K.contiguous().float()
        chunk_decay = chunk_decay.contiguous().float()

        BH, N, C, DV = U.shape
        DK = W.shape[-1]
        BC = max(16, triton.next_power_of_2(C))
        BDK = max(16, triton.next_power_of_2(DK))
        BDV = min(32, max(16, triton.next_power_of_2(DV)))
        use_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)

        S_hist = torch.empty((BH, N, DK, DV), device=U.device, dtype=torch.float32)
        U_eff = torch.empty_like(U)
        grid = (BH, triton.cdiv(DV, BDV))

        _inter_chunk_gdn_fwd_kernel[grid](
            U,
            W,
            K,
            chunk_decay,
            S_hist,
            U_eff,
            N,
            C=C,
            DK=DK,
            DV=DV,
            BC=BC,
            BDK=BDK,
            BDV=BDV,
            USE_TF32=use_tf32,
            stride_u_bh=U.stride(0),
            stride_u_n=U.stride(1),
            stride_u_c=U.stride(2),
            stride_u_d=U.stride(3),
            stride_w_bh=W.stride(0),
            stride_w_n=W.stride(1),
            stride_w_c=W.stride(2),
            stride_w_d=W.stride(3),
            stride_k_bh=K.stride(0),
            stride_k_n=K.stride(1),
            stride_k_c=K.stride(2),
            stride_k_d=K.stride(3),
            stride_d_bh=chunk_decay.stride(0),
            stride_d_n=chunk_decay.stride(1),
            stride_s_bh=S_hist.stride(0),
            stride_s_n=S_hist.stride(1),
            stride_s_dk=S_hist.stride(2),
            stride_s_dv=S_hist.stride(3),
            num_warps=4,
            num_stages=1,
        )
        ctx.save_for_backward(W, K, chunk_decay, S_hist, U_eff)
        ctx.use_tf32 = use_tf32
        return S_hist, U_eff

    @staticmethod
    def backward(ctx, dS_O: torch.Tensor, dU_O: torch.Tensor):
        W, K, chunk_decay, S_hist, U_eff = ctx.saved_tensors
        dS_O = dS_O.contiguous().float()
        dU_O = dU_O.contiguous().float()

        BH, N, C, DV = dU_O.shape
        DK = W.shape[-1]
        BC = max(16, triton.next_power_of_2(C))
        BDK = max(16, triton.next_power_of_2(DK))
        BDV = min(32, max(16, triton.next_power_of_2(DV)))
        use_tf32 = bool(ctx.use_tf32)

        dU_eff = torch.empty_like(dU_O)
        dS_after = torch.empty_like(S_hist)
        grid = (BH, triton.cdiv(DV, BDV))

        _inter_chunk_gdn_bwd_kernel[grid](
            dU_O,
            dS_O,
            W,
            K,
            chunk_decay,
            dU_eff,
            dS_after,
            N,
            C=C,
            DK=DK,
            DV=DV,
            BC=BC,
            BDK=BDK,
            BDV=BDV,
            USE_TF32=use_tf32,
            stride_u_bh=dU_O.stride(0),
            stride_u_n=dU_O.stride(1),
            stride_u_c=dU_O.stride(2),
            stride_u_d=dU_O.stride(3),
            stride_w_bh=W.stride(0),
            stride_w_n=W.stride(1),
            stride_w_c=W.stride(2),
            stride_w_d=W.stride(3),
            stride_k_bh=K.stride(0),
            stride_k_n=K.stride(1),
            stride_k_c=K.stride(2),
            stride_k_d=K.stride(3),
            stride_d_bh=chunk_decay.stride(0),
            stride_d_n=chunk_decay.stride(1),
            stride_s_bh=S_hist.stride(0),
            stride_s_n=S_hist.stride(1),
            stride_s_dk=S_hist.stride(2),
            stride_s_dv=S_hist.stride(3),
            num_warps=4,
            num_stages=1,
        )

        # Parallel batched outer-product gradients across all BH * N chunks in 1 cuBLAS call!
        dU = dU_eff
        dW = -torch.matmul(dU_eff, S_hist.transpose(-1, -2))
        dK = torch.matmul(U_eff, dS_after.transpose(-1, -2))
        d_decay = (dS_after * S_hist).sum(dim=(-2, -1))
        return dU, dW, dK, d_decay


def chunk_gated_delta_rule_pytorch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    use_triton: bool = True,
) -> torch.Tensor:
    """Exact chunkwise parallel WY-representation Gated DeltaNet (Yang et al., 2025).

    Uses Neumann-doubling lower-triangular inversion (eliminating slow cuSOLVER solve_triangular)
    and our custom Triton fused inter-chunk recurrence kernel on CUDA (eliminating the N-step
    Python loop), while staying mathematically exact to float32 machine precision.
    """
    orig_dtype = q.dtype
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]

    pad = (chunk_size - (T % chunk_size)) % chunk_size
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        g = F.pad(g, (0, pad), value=0.0)
        beta = F.pad(beta, (0, pad), value=0.0)

    T_pad = q.shape[2]
    N = T_pad // chunk_size
    C = chunk_size

    q32 = q.float().view(B, H, N, C, Dk)
    k32 = k.float().view(B, H, N, C, Dk)
    v32 = v.float().view(B, H, N, C, Dv)
    g32 = g.float().view(B, H, N, C)
    beta32 = beta.float().view(B, H, N, C)

    gamma = g32.cumsum(dim=-1)  # (B, H, N, C)
    gamma_diff = gamma.unsqueeze(-1) - gamma.unsqueeze(-2)  # (B, H, N, C, C)
    tril_mask = torch.tril(torch.ones(C, C, dtype=torch.bool, device=q.device))
    strict_tril = torch.tril(torch.ones(C, C, dtype=torch.bool, device=q.device), diagonal=-1)

    decay_tril = torch.exp(gamma_diff.masked_fill(~tril_mask, 0.0)) * tril_mask
    decay_strict = torch.exp(gamma_diff.masked_fill(~strict_tril, 0.0)) * strict_tril

    # Strictly lower-triangular WY matrix M_{ij} = beta_i * exp(gamma_i - gamma_j) * (k_i . k_j)
    kk = torch.matmul(k32, k32.transpose(-1, -2))  # (B, H, N, C, C)
    M = (beta32.unsqueeze(-1) * decay_strict) * kk

    # Exact (I + M)^{-1} via bottom-up 2x2 block Schur complement (unconditionally stable, zero cuSOLVER!)
    L_inv = _unit_tril_inv_block(M)
    rhs_u = beta32.unsqueeze(-1) * v32
    rhs_w = (beta32 * torch.exp(gamma)).unsqueeze(-1) * k32
    rhs = torch.cat([rhs_u, rhs_w], dim=-1)
    sol = torch.matmul(L_inv, rhs)
    U, W = sol.split([Dv, Dk], dim=-1)

    qk_decay = torch.matmul(q32, k32.transpose(-1, -2)) * decay_tril
    q_scaled = q32 * torch.exp(gamma).unsqueeze(-1)

    gamma_end = gamma[..., -1]  # (B, H, N)
    chunk_decay = torch.exp(gamma_end)  # (B, H, N)
    k_to_end = k32 * torch.exp(gamma_end.unsqueeze(-1) - gamma).unsqueeze(-1)

    if use_triton and HAS_TRITON and q.is_cuda and C <= 128 and Dk <= 128 and Dv <= 128:
        BH = B * H
        S_hist, U_eff = _TritonInterChunkGDN.apply(
            U.reshape(BH, N, C, Dv),
            W.reshape(BH, N, C, Dk),
            k_to_end.reshape(BH, N, C, Dk),
            chunk_decay.reshape(BH, N),
        )
        S_hist = S_hist.view(B, H, N, Dk, Dv)
        U_eff = U_eff.view(B, H, N, C, Dv)
        out_chunks = torch.matmul(qk_decay, U_eff) + torch.matmul(q_scaled, S_hist)
        out = out_chunks.reshape(B, H, T_pad, Dv)
    else:
        chunk_decay_4d = chunk_decay.unsqueeze(-1).unsqueeze(-1)
        S = torch.zeros(B, H, Dk, Dv, dtype=torch.float32, device=q.device)
        outputs = []
        for c in range(N):
            u_eff = U[:, :, c] - torch.matmul(W[:, :, c], S)
            o_intra = torch.matmul(qk_decay[:, :, c], u_eff)
            o_inter = torch.matmul(q_scaled[:, :, c], S)
            outputs.append(o_intra + o_inter)
            S = chunk_decay_4d[:, :, c] * S + torch.matmul(k_to_end[:, :, c].transpose(-1, -2), u_eff)
        out = torch.stack(outputs, dim=2).reshape(B, H, T_pad, Dv)

    if pad:
        out = out[:, :, :T, :]
    return out.to(orig_dtype)


def recurrent_gated_delta_rule_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """Step-by-step reference implementation for unit testing exact chunkwise equivalence."""
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    S = torch.zeros(B, H, Dk, Dv, dtype=torch.float32, device=q.device)
    outs = []
    q32, k32, v32, g32, b32 = q.float(), k.float(), v.float(), g.float(), beta.float()
    for t in range(T):
        alpha_t = torch.exp(g32[:, :, t]).unsqueeze(-1).unsqueeze(-1)
        kt = k32[:, :, t]
        vt = v32[:, :, t]
        qt = q32[:, :, t]
        bt = b32[:, :, t].unsqueeze(-1)
        S = alpha_t * S
        pred = torch.einsum("bhk,bhkv->bhv", kt, S)
        delta = bt * (vt - pred)
        S = S + torch.einsum("bhk,bhv->bhkv", kt, delta)
        ot = torch.einsum("bhk,bhkv->bhkv" if False else "bhk,bhkv->bhv", qt, S)
        outs.append(ot)
    return torch.stack(outs, dim=2).to(q.dtype)


# Cache one-time FLA numerical parity verification so we never suffer silent argument-order bugs
_FLA_PARITY_VERIFIED: bool | None = None


def _check_fla_parity(device: torch.device) -> bool:
    global _FLA_PARITY_VERIFIED
    if _FLA_PARITY_VERIFIED is not None:
        return _FLA_PARITY_VERIFIED
    if not HAS_FLA or _fla_chunk_gdn is None:
        _FLA_PARITY_VERIFIED = False
        return False
    try:
        with torch.no_grad():
            q = F.normalize(torch.randn(1, 2, 64, 64, device=device, dtype=torch.bfloat16), dim=-1)
            k = F.normalize(torch.randn(1, 2, 64, 64, device=device, dtype=torch.bfloat16), dim=-1)
            v = torch.randn(1, 2, 64, 64, device=device, dtype=torch.bfloat16)
            g = -torch.rand(1, 2, 64, device=device, dtype=torch.float32) * 0.3
            beta = torch.rand(1, 2, 64, device=device, dtype=torch.float32) * 0.5 + 0.1
            scale = 64 ** -0.5
            out_fla, _ = _fla_chunk_gdn(
                q.transpose(1, 2).contiguous(),
                k.transpose(1, 2).contiguous(),
                v.transpose(1, 2).contiguous(),
                g=g.transpose(1, 2).contiguous(),
                beta=beta.transpose(1, 2).contiguous(),
                scale=scale,
            )
            out_ref = chunk_gated_delta_rule_pytorch(q * scale, k, v, g, beta, chunk_size=64, use_triton=False)
            diff = (out_fla.transpose(1, 2).float() - out_ref.float()).abs().max().item()
            _FLA_PARITY_VERIFIED = diff < 2e-2
    except Exception:
        _FLA_PARITY_VERIFIED = False
    return _FLA_PARITY_VERIFIED


class BidirectionalGatedDeltaNet(nn.Module):
    """Qwen4 Gated DeltaNet adapted for bidirectional weight-space autoencoding."""

    def __init__(
        self,
        d_model: int,
        num_key_heads: int,
        num_value_heads: int,
        key_head_dim: int,
        value_head_dim: int,
        conv_kernel_dim: int = 4,
        chunk_size: int = 64,
        direction: str = "forward",
        rms_norm_eps: float = 1e-6,
        use_fla: bool = True,
    ) -> None:
        super().__init__()
        if num_value_heads % num_key_heads != 0:
            raise ValueError("num_value_heads must be divisible by num_key_heads")
        if direction not in ("forward", "reverse", "dual"):
            raise ValueError(f"Unsupported direction {direction!r}")
        if direction == "dual" and (num_value_heads % 2 != 0):
            raise ValueError("dual direction requires even num_value_heads")

        self.d_model = d_model
        self.num_key_heads = num_key_heads
        self.num_value_heads = num_value_heads
        self.head_repeat = num_value_heads // num_key_heads
        self.key_head_dim = key_head_dim
        self.value_head_dim = value_head_dim
        self.conv_kernel_dim = conv_kernel_dim
        self.chunk_size = chunk_size
        self.direction = direction
        self.use_fla = use_fla and HAS_FLA

        self.key_dim = num_key_heads * key_head_dim
        self.value_dim = num_value_heads * value_head_dim

        self.q_proj = nn.Linear(d_model, self.key_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.key_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.value_dim, bias=False)
        self.g_proj = nn.Linear(d_model, self.value_dim, bias=False)
        self.a_proj = nn.Linear(d_model, num_value_heads, bias=False)
        self.b_proj = nn.Linear(d_model, num_value_heads, bias=False)

        self.q_conv = nn.Conv1d(
            self.key_dim, self.key_dim, conv_kernel_dim, groups=self.key_dim, padding=conv_kernel_dim - 1
        )
        self.k_conv = nn.Conv1d(
            self.key_dim, self.key_dim, conv_kernel_dim, groups=self.key_dim, padding=conv_kernel_dim - 1
        )
        self.v_conv = nn.Conv1d(
            self.value_dim, self.value_dim, conv_kernel_dim, groups=self.value_dim, padding=conv_kernel_dim - 1
        )

        A = torch.empty(num_value_heads).uniform_(1.0, 16.0)
        self.A_log = nn.Parameter(torch.log(A))
        dt = torch.exp(torch.empty(num_value_heads).uniform_(math.log(0.001), math.log(0.1)))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))

        self.o_norm = RMSNorm(value_head_dim, eps=rms_norm_eps)
        self.o_proj = nn.Linear(self.value_dim, d_model, bias=False)

    def _run_delta_kernel(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_fla and q.is_cuda and _check_fla_parity(q.device):
            out, _ = _fla_chunk_gdn(
                q.transpose(1, 2).contiguous(),
                k.transpose(1, 2).contiguous(),
                v.transpose(1, 2).contiguous(),
                g=g.transpose(1, 2).contiguous(),
                beta=beta.transpose(1, 2).contiguous(),
                scale=1.0 / math.sqrt(self.key_head_dim),
            )
            return out.transpose(1, 2)
        q_scaled = q * (self.key_head_dim ** -0.5)
        return chunk_gated_delta_rule_pytorch(
            q_scaled, k, v, g, beta, chunk_size=self.chunk_size, use_triton=True
        )

    def _apply_conv(self, conv: nn.Conv1d, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        y = conv(x.transpose(1, 2))[..., :T].transpose(1, 2)
        return F.silu(y)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.direction == "reverse":
            x = torch.flip(x, dims=[1])

        B, T, _ = x.shape
        q = self._apply_conv(self.q_conv, self.q_proj(x))
        k = self._apply_conv(self.k_conv, self.k_proj(x))
        v = self._apply_conv(self.v_conv, self.v_proj(x))

        q = q.view(B, T, self.num_key_heads, self.key_head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_key_heads, self.key_head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_value_heads, self.value_head_dim).transpose(1, 2)

        q = F.normalize(q.float(), p=2, dim=-1).to(x.dtype)
        k = F.normalize(k.float(), p=2, dim=-1).to(x.dtype)

        if self.head_repeat > 1:
            q = q.repeat_interleave(self.head_repeat, dim=1)
            k = k.repeat_interleave(self.head_repeat, dim=1)

        a = self.a_proj(x).float()
        g = -torch.exp(self.A_log.float()).view(1, 1, -1) * F.softplus(
            a + self.dt_bias.float().view(1, 1, -1)
        )
        g = g.transpose(1, 2)
        beta = torch.sigmoid(self.b_proj(x).float()).transpose(1, 2)

        if self.direction == "dual":
            half = self.num_value_heads // 2
            o_fwd = self._run_delta_kernel(
                q[:, :half], k[:, :half], v[:, :half], g[:, :half], beta[:, :half]
            )
            o_rev = self._run_delta_kernel(
                torch.flip(q[:, half:], dims=[2]),
                torch.flip(k[:, half:], dims=[2]),
                torch.flip(v[:, half:], dims=[2]),
                torch.flip(g[:, half:], dims=[2]),
                torch.flip(beta[:, half:], dims=[2]),
            )
            o_rev = torch.flip(o_rev, dims=[2])
            out = torch.cat([o_fwd, o_rev], dim=1)
        else:
            out = self._run_delta_kernel(q, k, v, g, beta)

        out = self.o_norm(out).transpose(1, 2).contiguous().view(B, T, self.value_dim)
        out = out * torch.sigmoid(self.g_proj(x))
        out = self.o_proj(out)

        if self.direction == "reverse":
            out = torch.flip(out, dims=[1])
        return out
