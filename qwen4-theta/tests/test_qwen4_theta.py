from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from qwen4_theta import (
    LAPEResolver,
    LAPEStore,
    MuonAdamW,
    Qwen4ThetaConfig,
    Qwen4ThetaModel,
    ThetaTokenizer,
    attach_signals,
    make_windows,
    to_state_dict,
)
from qwen4_theta.data import (
    TinyCNN,
    TinyMLP,
    TinyViT,
    WeightSpaceWindowDataset,
    batch_standardized_mse_loss,
    generate_synthetic_zoo,
    recalibrate_batchnorm,
)
from qwen4_theta.model.conditioning import NormalGaussianSampler
from qwen4_theta.model.gated_deltanet import (
    BidirectionalGatedDeltaNet,
    chunk_gated_delta_rule_pytorch,
    recurrent_gated_delta_rule_reference,
)
from qwen4_theta.model.moe import Qwen4SparseMoE
from qwen4_theta.model.sparse_attention import BidirectionalQwenSparseAttention


@pytest.mark.parametrize("seq_len", [32, 64, 83])
def test_chunk_gated_delta_rule_matches_recurrent_reference(seq_len: int) -> None:
    torch.manual_seed(0)
    B, H, K, V = 2, 4, 16, 24
    # L2-normalize q and k just like BidirectionalGatedDeltaNet does
    q = torch.nn.functional.normalize(torch.randn(B, seq_len, H, K), dim=-1).requires_grad_(True)
    k = torch.nn.functional.normalize(torch.randn(B, seq_len, H, K), dim=-1).requires_grad_(True)
    v = torch.randn(B, seq_len, H, V, requires_grad=True)
    g = (-torch.rand(B, seq_len, H) * 0.5 - 0.05).requires_grad_(True)
    beta = (torch.rand(B, seq_len, H) * 0.8 + 0.1).requires_grad_(True)

    out_chunk = chunk_gated_delta_rule_pytorch(q, k, v, g, beta, chunk_size=32)
    out_ref = recurrent_gated_delta_rule_reference(
        q.detach(), k.detach(), v.detach(), g.detach(), beta.detach()
    )

    max_diff = (out_chunk.detach() - out_ref).abs().max().item()
    assert max_diff < 1e-5, f"Chunkwise WY diverged from recurrent ref: max_diff={max_diff}"

    # Verify clean backward gradients through chunkwise WY solve
    out_chunk.pow(2).mean().backward()
    for t in (q, k, v, g, beta):
        assert t.grad is not None and torch.isfinite(t.grad).all()


def test_bidirectional_deltanet_sees_future_tokens() -> None:
    torch.manual_seed(1)
    B, T, D = 1, 48, 128
    x1 = torch.randn(B, T, D)
    x2 = x1.clone()
    x2[:, -1, :] += 5.0  # Perturb ONLY the last token

    fwd = BidirectionalGatedDeltaNet(
        d_model=D,
        num_key_heads=2,
        num_value_heads=4,
        key_head_dim=32,
        value_head_dim=32,
        chunk_size=16,
        direction="forward",
    ).eval()
    rev = BidirectionalGatedDeltaNet(
        d_model=D,
        num_key_heads=2,
        num_value_heads=4,
        key_head_dim=32,
        value_head_dim=32,
        chunk_size=16,
        direction="reverse",
    ).eval()
    dual = BidirectionalGatedDeltaNet(
        d_model=D,
        num_key_heads=2,
        num_value_heads=4,
        key_head_dim=32,
        value_head_dim=32,
        chunk_size=16,
        direction="dual",
    ).eval()

    with torch.no_grad():
        # Forward-only cannot see future tokens at t=0
        assert torch.allclose(fwd(x1)[:, 0], fwd(x2)[:, 0], atol=1e-5)
        # Reverse and dual MUST see future token perturbation at t=0
        assert (rev(x1)[:, 0] - rev(x2)[:, 0]).abs().max().item() > 1e-3
        assert (dual(x1)[:, 0] - dual(x2)[:, 0]).abs().max().item() > 1e-3


@pytest.mark.parametrize("seq_len,budget", [(64, 128), (192, 64)])
def test_bidirectional_sparse_attention_dense_and_sparse(seq_len: int, budget: int) -> None:
    torch.manual_seed(2)
    D = 128
    attn = BidirectionalQwenSparseAttention(
        d_model=D,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        indexer_n_heads=2,
        indexer_head_dim=32,
        indexer_budget=budget,
        indexer_block_size=32,
    )
    x = torch.randn(2, seq_len, D, requires_grad=True)
    y = attn(x)
    assert y.shape == x.shape
    y.pow(2).mean().backward()

    # Every parameter must receive a finite gradient (critical for DDP find_unused_parameters=False)
    for name, p in attn.named_parameters():
        assert p.grad is not None, f"Missing grad on {name} (T={seq_len}, budget={budget})"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"


def test_sparse_attention_full_budget_matches_dense_sdpa() -> None:
    """When indexer selects all blocks (top_k == num_blocks), block-sparse must match dense SDPA."""
    torch.manual_seed(22)
    B, H, T, D = 2, 4, 80, 32  # Non-multiple of block_size=32 to verify padding mask too!
    attn = BidirectionalQwenSparseAttention(
        d_model=H * D,
        num_attention_heads=H,
        num_key_value_heads=H,
        head_dim=D,
        indexer_n_heads=2,
        indexer_head_dim=32,
        indexer_budget=128,  # >= T_pad (96) so all 3 blocks are selected
        indexer_block_size=32,
    ).eval()
    x = torch.randn(B, T, H * D)
    q = torch.randn(B, H, T, D)
    k = torch.randn(B, H, T, D)
    v = torch.randn(B, H, T, D)
    with torch.no_grad():
        dense = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False)
        sparse = attn._sparse_block_attention(x, q, k, v)
    assert torch.allclose(sparse, dense, atol=1e-5)


def test_qwen4_sparse_moe_ddp_safety_and_aux_loss() -> None:
    torch.manual_seed(3)
    moe = Qwen4SparseMoE(
        d_model=64,
        num_experts=16,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    # Deliberately tiny batch (2 tokens < 16 experts) so most experts receive 0 tokens
    x = torch.randn(1, 2, 64, requires_grad=True)
    y, aux = moe(x)
    assert y.shape == x.shape
    assert aux.item() > 0.0
    (y.pow(2).mean() + aux).backward()
    for name, p in moe.named_parameters():
        assert p.grad is not None, f"Packed MoE param {name} had None grad (would deadlock DDP)"
        assert torch.isfinite(p.grad).all()


@pytest.mark.parametrize("window_size", [128, None])
def test_tokenizer_lossless_roundtrip_all_layer_types(window_size: int | None) -> None:
    # Include Conv2d, BatchNorm2d (running stats + int num_batches_tracked), Linear, narrow width<=2
    class MixedNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 8, 3)
            self.bn = nn.BatchNorm2d(8)
            self.narrow_w = nn.Parameter(torch.randn(12, 2))  # triggers _slice_packed
            self.scalar = nn.Parameter(torch.tensor(3.14))
            self.fc = nn.Linear(8, 5)

    net = MixedNet()
    net.bn.num_batches_tracked.fill_(7)
    sd = net.state_dict()

    tok = ThetaTokenizer(tokensize=256)
    windows = make_windows(sd, tok, window_size=window_size)
    rebuilt = to_state_dict(windows, sd, tok)

    assert set(rebuilt.keys()) == set(sd.keys())
    for k, v in sd.items():
        assert rebuilt[k].shape == v.shape
        assert rebuilt[k].dtype == v.dtype
        assert torch.allclose(rebuilt[k].float(), v.float(), atol=0.0)


def test_lape_store_lazy_matches_eager_and_resolver(tmp_path: Path) -> None:
    torch.manual_seed(4)
    entries = {
        "name: conv.weight, shape: (8, 3, 3, 3)": torch.randn(512),
        "name: head.bias, shape: (10,)": torch.randn(512),
    }
    LAPEStore.save(tmp_path / "lape", entries, lape_dim=512)

    lazy_store = LAPEStore(tmp_path / "lape", lazy=True)
    eager_store = LAPEStore(tmp_path / "lape", lazy=False)

    keys = list(entries.keys())
    got_lazy = lazy_store.lookup(keys)
    got_eager = eager_store.lookup(keys)
    for k in keys:
        assert torch.equal(got_lazy[k], got_eager[k])
        assert abs(got_lazy[k].float().norm().item() - 1.0) < 1e-2

    # Resolver hits store for known keys and falls back smoothly for unknown keys
    resolver = LAPEResolver(store=lazy_store, allow_fallback=True)
    sd = {
        "conv.weight": torch.randn(8, 3, 3, 3),
        "head.bias": torch.randn(10),
        "custom.unseen": torch.randn(16, 16),
    }
    resolved = resolver.resolve(sd)
    assert set(resolved.keys()) == set(sd.keys())
    assert torch.equal(resolved["conv.weight"], got_lazy["name: conv.weight, shape: (8, 3, 3, 3)"])


def test_preset_parameter_counts_on_meta_device() -> None:
    expected_ranges = {
        "tiny": (40.0, 90.0),
        "spark-450m": (350.0, 550.0),
        "spark-1.5b": (1200.0, 1900.0),
        "spark-3b": (2500.0, 3800.0),
    }
    for preset, (lo, hi) in expected_ranges.items():
        cfg = Qwen4ThetaConfig.from_preset(preset)
        with torch.device("meta"):
            model = Qwen4ThetaModel(cfg)
        summary = model.parameter_summary()
        assert lo <= summary["total_M"] <= hi, f"{preset} total_M={summary['total_M']} outside [{lo}, {hi}]"
        assert summary["active_M"] < summary["total_M"]


def test_full_model_forward_backward_muon_and_refinement(tmp_path: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Qwen4ThetaConfig(
        d_model=128,
        num_encoder_layers=4,
        num_decoder_layers=4,
        full_attention_interval=4,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        indexer_n_heads=2,
        indexer_head_dim=32,
        indexer_budget=64,
        indexer_block_size=32,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        hc_count=4,
        hc_lowrank=32,
        gradient_checkpointing=True,
    )
    model = Qwen4ThetaModel(cfg).to(device)
    model.enable_gradient_checkpointing()

    # Build a tiny synthetic zoo and dataset
    zoo_dir = generate_synthetic_zoo(tmp_path / "zoo", num_models=4, train_steps=3, device="cpu")
    resolver = LAPEResolver(store=None, allow_fallback=True)
    ds = WeightSpaceWindowDataset(
        checkpoint_paths=list((zoo_dir / "train").glob("*.safetensors")),
        lape_resolver=resolver,
        window_size=128,
        random_window=False,
    )
    sample = ds[0]
    tokens = sample["tokens"].unsqueeze(0).to(device)
    mask = sample["mask"].unsqueeze(0).to(device)
    pos = sample["pos"].unsqueeze(0).to(device)
    lape = sample["lape"].unsqueeze(0).to(device)
    desc = sample["description"].unsqueeze(0).to(device)

    opt = MuonAdamW.from_model(model, muon_lr=2e-3, adamw_lr=5e-4)
    # Verify both Muon (including 3D MoE experts) and AdamW groups exist
    assert any(g["use_muon"] for g in opt.param_groups)
    assert any(not g["use_muon"] for g in opt.param_groups)

    # Train 3 steps and ensure finite losses & save/load roundtrip
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        out = model(tokens=tokens, pos=pos, lape=lape, description=desc)
        recon_loss, _ = batch_standardized_mse_loss(out.reconstructed, tokens, mask)
        kl = NormalGaussianSampler.kl_divergence(out.mean, out.logvar, token_mask=mask.any(dim=-1))
        loss = recon_loss + 1e-4 * kl + out.aux_loss
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()

    save_dir = tmp_path / "saved_model"
    model.save_pretrained(str(save_dir))
    reloaded = Qwen4ThetaModel.from_pretrained(str(save_dir)).to(device).eval()

    # Differentiable latent refinement must strictly reduce reconstruction MSE
    with torch.no_grad():
        z0 = reloaded.encode(tokens, pos, lape, sample=False)
        r0 = reloaded.decode(z0, pos, lape, description=desc)
        mse0, _ = batch_standardized_mse_loss(r0, tokens, mask)

    for p in reloaded.parameters():
        p.requires_grad_(False)
    z = z0.detach().clone().requires_grad_(True)
    z_opt = torch.optim.Adam([z], lr=0.1)
    for _ in range(10):
        z_opt.zero_grad(set_to_none=True)
        pred = reloaded.decode(z, pos, lape, description=desc)
        l, _ = batch_standardized_mse_loss(pred, tokens, mask)
        l.backward()
        z_opt.step()

    with torch.no_grad():
        r1 = reloaded.decode(z, pos, lape, description=desc)
        mse1, _ = batch_standardized_mse_loss(r1, tokens, mask)

    assert mse1.item() < mse0.item(), f"Latent refinement failed to reduce MSE: {mse0.item()} -> {mse1.item()}"


def test_recalibrate_batchnorm() -> None:
    cnn = TinyCNN(width=16)
    cnn.stem[1].running_mean.fill_(99.0)
    batches = [torch.randn(8, 3, 16, 16) for _ in range(4)]
    recalibrate_batchnorm(cnn, batches, device="cpu", max_batches=4)
    assert cnn.stem[1].running_mean.abs().max().item() < 5.0


def test_lora_gl_r_gauge_canonicalization_invariance() -> None:
    """Canonicalized (A, B) must be strictly invariant to arbitrary invertible R in GL(r)
    and preserve exact DeltaW = B @ A!
    """
    from qwen4_theta import canonicalize_lora_state_dict

    torch.manual_seed(99)
    r, d_in, d_out = 16, 128, 96
    A = torch.randn(r, d_in) * 0.05
    B = torch.randn(d_out, r) * 0.05
    # Arbitrary invertible GL(r) basis rotation R
    R = torch.randn(r, r) * 0.6 + torch.eye(r) * 2.0
    R_inv = torch.linalg.inv(R)
    sd1 = {"layer.0.q_proj.lora_A.weight": A, "layer.0.q_proj.lora_B.weight": B}
    sd2 = {"layer.0.q_proj.lora_A.weight": R_inv @ A, "layer.0.q_proj.lora_B.weight": B @ R}

    c1 = canonicalize_lora_state_dict(sd1)
    c2 = canonicalize_lora_state_dict(sd2)

    dw_orig = B @ A
    dw_can1 = c1["layer.0.q_proj.lora_B.weight"] @ c1["layer.0.q_proj.lora_A.weight"]
    assert (dw_can1 - dw_orig).abs().max().item() < 1e-5
    assert (c1["layer.0.q_proj.lora_A.weight"] - c2["layer.0.q_proj.lora_A.weight"]).abs().max().item() < 1e-4
    assert (c1["layer.0.q_proj.lora_B.weight"] - c2["layer.0.q_proj.lora_B.weight"]).abs().max().item() < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton & grouped_mm parity")
def test_triton_deltanet_and_grouped_mm_moe_exact_parity() -> None:
    torch.manual_seed(7)
    B, H, T, DK, DV = 2, 4, 128, 64, 64
    q = torch.nn.functional.normalize(torch.randn(B, H, T, DK, device="cuda"), dim=-1).requires_grad_(True)
    k = torch.nn.functional.normalize(torch.randn(B, H, T, DK, device="cuda"), dim=-1).requires_grad_(True)
    v = torch.randn(B, H, T, DV, device="cuda", requires_grad=True)
    g = (-torch.rand(B, H, T, device="cuda") * 0.4 - 0.02).requires_grad_(True)
    beta = (torch.rand(B, H, T, device="cuda") * 0.7 + 0.1).requires_grad_(True)

    # Compare Triton fused path vs pure PyTorch path (both forward AND all 5 input gradients!)
    q2, k2, v2, g2, b2 = [t.detach().clone().requires_grad_(True) for t in (q, k, v, g, beta)]
    out_triton = chunk_gated_delta_rule_pytorch(q, k, v, g, beta, chunk_size=64, use_triton=True)
    out_py = chunk_gated_delta_rule_pytorch(q2, k2, v2, g2, b2, chunk_size=64, use_triton=False)
    assert (out_triton - out_py).abs().max().item() < 2e-4

    grad_out = torch.randn_like(out_triton)
    out_triton.backward(grad_out)
    out_py.backward(grad_out)
    for name, g_tr, g_ref in [
        ("dq", q.grad, q2.grad),
        ("dk", k.grad, k2.grad),
        ("dv", v.grad, v2.grad),
        ("dg", g.grad, g2.grad),
        ("dbeta", beta.grad, b2.grad),
    ]:
        diff = (g_tr - g_ref).abs().max().item()
        assert diff < 5e-4, f"Triton DeltaNet bwd mismatch on {name}: max_diff={diff}"

    # Verify grouped_mm MoE matches loop MoE on BF16 CUDA
    moe = Qwen4SparseMoE(
        d_model=128,
        num_experts=16,
        num_experts_per_tok=4,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    ).cuda().to(torch.bfloat16)
    x = torch.randn(2, 32, 128, device="cuda", dtype=torch.bfloat16)
    y_gmm, _ = moe(x)
    # Force loop fallback for exact comparison
    orig_fn = moe._can_use_grouped_mm
    moe._can_use_grouped_mm = lambda _: False  # type: ignore[method-assign]
    y_loop, _ = moe(x)
    moe._can_use_grouped_mm = orig_fn  # type: ignore[method-assign]
    assert (y_gmm.float() - y_loop.float()).abs().max().item() < 2e-2


def test_from_pretrained_preserves_rope_inv_freq_and_exact_output(tmp_path: Path) -> None:
    """Regression test for transformers 5.x meta-device persistent=False buffer bug:
    PartialRotaryEmbedding must produce deterministic, exact inv_freq and bit-identical
    forward outputs after save_pretrained -> from_pretrained().
    """
    torch.manual_seed(123)
    cfg = Qwen4ThetaConfig(
        d_model=64,
        num_encoder_layers=4,
        num_decoder_layers=4,
        full_attention_interval=4,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        indexer_n_heads=2,
        indexer_head_dim=16,
        indexer_budget=32,
        indexer_block_size=16,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        hc_count=4,
        hc_lowrank=16,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Qwen4ThetaModel(cfg).to(device).eval()
    tokens = torch.randn(1, 32, cfg.token_size, device=device)
    pos = torch.arange(32, device=device).unsqueeze(0).unsqueeze(-1).expand(1, 32, 3)
    lape = torch.randn(1, 32, cfg.lape_dim, device=device)
    desc = torch.randn(1, cfg.lape_dim, device=device)

    with torch.no_grad():
        out_orig = model(tokens=tokens, pos=pos, lape=lape, description=desc)

    ckpt_dir = tmp_path / "rope_ckpt"
    model.save_pretrained(str(ckpt_dir))
    reloaded = Qwen4ThetaModel.from_pretrained(str(ckpt_dir)).to(device).eval()

    with torch.no_grad():
        out_reloaded = reloaded(tokens=tokens, pos=pos, lape=lape, description=desc)

    assert torch.isfinite(out_reloaded.reconstructed).all()
    assert torch.isfinite(out_reloaded.mean).all()
    max_diff = (out_orig.reconstructed - out_reloaded.reconstructed).abs().max().item()
    assert max_diff < 1e-5, f"from_pretrained output diverged (RoPE inv_freq corruption?): max_diff={max_diff}"

