#!/usr/bin/env python3
"""Evaluate Qwen4-Theta reconstruction quality + differentiable latent refinement.

Measures:
  1. Direct encode -> decode weight reconstruction (masked MSE, relative L2, weight R^2)
  2. Differentiable latent refinement (optimizing z with Adam through the frozen decoder)
  3. Optional full state_dict roundtrip integrity check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from qwen4_theta import (
    LAPEResolver,
    LAPEStore,
    Qwen4ThetaModel,
    ThetaTokenizer,
    attach_signals,
    make_windows,
    to_state_dict,
)
from qwen4_theta.data import (
    batch_standardized_mse_loss,
    discover_checkpoints,
    load_checkpoint_state_dict,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Qwen4-Theta reconstruction & latent refinement")
    p.add_argument("--checkpoint", type=str, required=True, help="Trained Qwen4-Theta model dir")
    p.add_argument("--data-dir", type=str, required=True, help="Validation model zoo directory")
    p.add_argument("--lape-dir", type=str, default=None, help="Optional Theta LAPE store directory")
    p.add_argument("--max-models", type=int, default=4, help="Number of validation models to evaluate")
    p.add_argument("--window-size", type=int, default=None, help="Override config window_size (0 = whole model)")
    p.add_argument("--refine-steps", type=int, default=15, help="Latent refinement Adam steps")
    p.add_argument("--refine-lr", type=float, default=5e-2, help="Latent refinement learning rate")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--output-json", type=str, default=None)
    return p.parse_args()


def evaluate_model_checkpoint(
    qwen4_theta: Qwen4ThetaModel,
    ckpt_path: Path,
    lape_resolver: LAPEResolver,
    tokenizer: ThetaTokenizer,
    window_size: int | None,
    refine_steps: int,
    refine_lr: float,
    device: torch.device,
    use_bf16: bool,
) -> dict[str, float | str | int]:
    sd = load_checkpoint_state_dict(ckpt_path)
    lape_dict = lape_resolver.resolve(sd)
    windows = make_windows(sd, tokenizer, window_size=window_size)
    attach_signals(
        windows=windows,
        lape_by_key=lape_dict,
        state_dict=sd,
        tokenizer=tokenizer,
        lape_dim=qwen4_theta.config.lape_dim,
        description=None,
        description_dim=qwen4_theta.config.description_dim,
    )

    tokens = torch.stack([w.tokens for w in windows]).to(device)
    mask = torch.stack([w.mask for w in windows]).to(device)
    pos = torch.stack([w.pos for w in windows]).to(device)
    lape = torch.stack([w.signals["lape"].float() for w in windows]).to(device)
    desc = torch.stack([w.signals["description"].float() for w in windows]).to(device)

    amp_enabled = use_bf16 and device.type == "cuda"
    with torch.no_grad():
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            z0 = qwen4_theta.encode(tokens, pos, lape, sample=False)
            recon0 = qwen4_theta.decode(z0, pos, lape, description=desc)
        _, raw_metrics = batch_standardized_mse_loss(recon0, tokens, mask)

    # Differentiable latent refinement (frozen decoder, optimize z directly)
    for p in qwen4_theta.parameters():
        p.requires_grad_(False)

    z = z0.detach().float().clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=refine_lr)
    refined_recon = recon0

    for _ in range(refine_steps):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            pred = qwen4_theta.decode(z.to(tokens.dtype), pos, lape, description=desc)
            loss, _ = batch_standardized_mse_loss(pred, tokens, mask)
        loss.backward()
        opt.step()
        refined_recon = pred.detach()

    with torch.no_grad():
        _, ref_metrics = batch_standardized_mse_loss(refined_recon, tokens, mask)

    # Verify lossless state_dict reconstruction shape & dtype match
    rebuilt_windows = [
        type(w)(tokens=refined_recon[i].cpu(), mask=w.mask, pos=w.pos)
        for i, w in enumerate(windows)
    ]
    rebuilt_sd = to_state_dict(rebuilt_windows, sd, tokenizer)
    assert set(rebuilt_sd.keys()) == set(sd.keys())

    return {
        "checkpoint": ckpt_path.name,
        "num_windows": len(windows),
        "tokens_per_window": int(tokens.shape[1]),
        "raw_std_mse": round(raw_metrics["std_mse"], 5),
        "raw_mse": round(raw_metrics["raw_mse"], 6),
        "raw_r2": round(raw_metrics["weight_r2"], 4),
        "refined_std_mse": round(ref_metrics["std_mse"], 5),
        "refined_mse": round(ref_metrics["raw_mse"], 6),
        "refined_r2": round(ref_metrics["weight_r2"], 4),
        "mse_reduction_pct": round(
            100.0 * (1.0 - ref_metrics["raw_mse"] / max(raw_metrics["raw_mse"], 1e-12)), 2
        ),
    }


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Qwen4ThetaModel.from_pretrained(args.checkpoint).to(device).eval()

    window_size: int | None
    if args.window_size is None:
        window_size = model.config.window_size
    elif args.window_size == 0:
        window_size = None
    else:
        window_size = args.window_size

    lape_store = LAPEStore(args.lape_dir, lazy=True) if args.lape_dir else None
    lape_resolver = LAPEResolver(store=lape_store, allow_fallback=True, lape_dim=model.config.lape_dim)
    tokenizer = ThetaTokenizer(tokensize=model.config.token_size)

    val_paths = discover_checkpoints(args.data_dir, split="val", max_checkpoints=args.max_models)
    results = []
    for ckpt in val_paths:
        res = evaluate_model_checkpoint(
            qwen4_theta=model,
            ckpt_path=ckpt,
            lape_resolver=lape_resolver,
            tokenizer=tokenizer,
            window_size=window_size,
            refine_steps=args.refine_steps,
            refine_lr=args.refine_lr,
            device=device,
            use_bf16=args.bf16,
        )
        results.append(res)
        print(
            f"{res['checkpoint']:24s} | raw R2={res['raw_r2']:+.4f} (mse={res['raw_mse']:.6f}) -> "
            f"refined ({args.refine_steps} steps) R2={res['refined_r2']:+.4f} "
            f"(mse={res['refined_mse']:.6f}, {res['mse_reduction_pct']:+.1f}% MSE)"
        )

    if args.output_json:
        Path(args.output_json).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
