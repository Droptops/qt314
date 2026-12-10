#!/usr/bin/env python3
"""Apples-to-apples 4-zoo held-out evaluation for Qwen4-Theta v2 (matching h100_4zoo_eval.json)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from qwen4_theta import (
    LAPEResolver,
    LAPEStore,
    Qwen4ThetaModel,
    ThetaTokenizer,
    attach_signals,
    make_windows,
)
from qwen4_theta.data import batch_standardized_mse_loss, load_checkpoint_state_dict


# Exact 16 held-out models (model_08 & model_09 across all 4 zoos) from v1 h100_4zoo_eval.json
EXACT_16_MODELS = [
    ("gpt2-lm1b", "models/model_08/step_00200.safetensors"),
    ("gpt2-lm1b", "models/model_08/step_06600.safetensors"),
    ("gpt2-lm1b", "models/model_09/step_02200.safetensors"),
    ("gpt2-lm1b", "models/model_09/step_10000.safetensors"),
    ("resnet18-cifar10", "models/model_08/epoch_000.safetensors"),
    ("resnet18-cifar10", "models/model_08/epoch_033.safetensors"),
    ("resnet18-cifar10", "models/model_09/epoch_011.safetensors"),
    ("resnet18-cifar10", "models/model_09/epoch_050.safetensors"),
    ("resnet18-cifar100", "models/model_08/epoch_000.safetensors"),
    ("resnet18-cifar100", "models/model_08/epoch_040.safetensors"),
    ("resnet18-cifar100", "models/model_09/epoch_013.safetensors"),
    ("resnet18-cifar100", "models/model_09/epoch_060.safetensors"),
    ("vit-cifar10", "models/model_08/epoch_000.safetensors"),
    ("vit-cifar10", "models/model_08/epoch_066.safetensors"),
    ("vit-cifar10", "models/model_09/epoch_022.safetensors"),
    ("vit-cifar10", "models/model_09/epoch_100.safetensors"),
]


def refine_latents(
    model: Qwen4ThetaModel,
    z0: torch.Tensor,
    toks: torch.Tensor,
    masks: torch.Tensor,
    pos: torch.Tensor,
    lape_vecs: torch.Tensor,
    desc: torch.Tensor,
    max_steps: int = 20,
    lr: float = 0.05,
) -> tuple[dict[str, float], dict[str, float]]:
    for p in model.parameters():
        p.requires_grad_(False)
    z = z0.detach().float().clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    ref10_m: dict[str, float] | None = None
    refined_recon = None
    for step in range(1, max_steps + 1):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model.decode(z.to(toks.dtype), pos, lape_vecs, description=desc)
            loss, _ = batch_standardized_mse_loss(pred, toks, masks)
        loss.backward()
        opt.step()
        if step == 10:
            with torch.no_grad():
                _, ref10_m = batch_standardized_mse_loss(pred.detach(), toks, masks)
        refined_recon = pred.detach()
    with torch.no_grad():
        _, ref20_m = batch_standardized_mse_loss(refined_recon, toks, masks)
    return (ref10_m or ref20_m), ref20_m


def evaluate_model(
    model: Qwen4ThetaModel,
    ckpt_path: Path,
    lape_resolver: LAPEResolver,
    tokenizer: ThetaTokenizer,
    device: torch.device,
    max_windows: int = 8,
    skip_refine: bool = False,
) -> dict:
    sd = load_checkpoint_state_dict(ckpt_path)
    lape_map = lape_resolver.resolve(sd)
    windows = make_windows(
        sd,
        tokenizer,
        window_size=model.config.window_size,
        canonicalize_lora=True,
    )
    attach_signals(
        windows=windows,
        lape_by_key=lape_map,
        state_dict=sd,
        tokenizer=tokenizer,
        lape_dim=model.config.lape_dim,
        description=None,
        description_dim=model.config.description_dim,
    )
    n_win = min(max_windows, len(windows))
    if len(windows) <= n_win:
        sel = windows
    else:
        idx = [int(round(i * (len(windows) - 1) / max(1, n_win - 1))) for i in range(n_win)]
        sel = [windows[i] for i in idx]
    toks = torch.stack([w.tokens for w in sel]).to(device)
    masks = torch.stack([w.mask for w in sel]).to(device)
    pos = torch.stack([w.pos for w in sel]).to(device)
    lape_vecs = torch.stack([w.signals["lape"].float() for w in sel]).to(device)
    desc = torch.stack([w.signals["description"].float() for w in sel]).to(device)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(tokens=toks, pos=pos, lape=lape_vecs, description=desc, sample=False)
    torch.cuda.synchronize()
    ms_per_win = (time.perf_counter() - t0) * 1000.0 / n_win

    _, raw_m = batch_standardized_mse_loss(out.reconstructed, toks, masks)

    if skip_refine:
        ref10_m = raw_m
        ref20_m = raw_m
    else:
        ref10_m, ref20_m = refine_latents(
            model=model,
            z0=out.latents,
            toks=toks,
            masks=masks,
            pos=pos,
            lape_vecs=lape_vecs,
            desc=desc,
            max_steps=20,
            lr=0.05,
        )

    return {
        "windows": n_win,
        "ms_per_window_h100": round(ms_per_win, 2),
        "raw_std_mse": round(raw_m["std_mse"], 5),
        "raw_mse": round(raw_m["raw_mse"], 6),
        "raw_r2": round(raw_m["weight_r2"], 4),
        "ref10_r2": round(ref10_m["weight_r2"], 4),
        "ref20_r2": round(ref20_m["weight_r2"], 4),
        "ref20_mse": round(ref20_m["raw_mse"], 6),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--lape-dir", type=str, required=True)
    ap.add_argument("--output", type=str, required=True)
    ap.add_argument("--max-windows", type=int, default=8)
    ap.add_argument("--skip-refine", action="store_true")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    model = Qwen4ThetaModel.from_pretrained(args.checkpoint).to(device).eval()
    lape_store = LAPEStore(args.lape_dir, lazy=False)
    lape_resolver = LAPEResolver(store=lape_store, allow_fallback=True, lape_dim=model.config.lape_dim)
    tokenizer = ThetaTokenizer(tokensize=model.config.token_size)

    data_root = Path(args.data_dir)
    # Warmup 1 dummy forward so timing isn't skewed by Triton JIT compile
    dummy_t = torch.randn(1, model.config.window_size, model.config.token_size, device=device) * 0.02
    dummy_p = torch.zeros(1, model.config.window_size, 3, dtype=torch.int32, device=device)
    dummy_l = torch.randn(1, model.config.window_size, model.config.lape_dim, device=device) * 0.04
    dummy_d = torch.zeros(1, model.config.description_dim, device=device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        _ = model(tokens=dummy_t, pos=dummy_p, lape=dummy_l, description=dummy_d, sample=False)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)

    per_model = []
    by_zoo_raw: dict[str, list[dict]] = {}
    for zoo, rel in EXACT_16_MODELS:
        p = data_root / zoo / rel
        if not p.is_file():
            # Try downloading if missing
            from huggingface_hub import hf_hub_download
            from qwen4_theta.data import EVAL_ZOO_REPOS
            local = hf_hub_download(EVAL_ZOO_REPOS[zoo], rel, repo_type="dataset", local_dir=str(data_root / zoo))
            p = Path(local)
        model_id = f"{zoo}/{Path(rel).parent.name}_{Path(rel).stem}"
        m = evaluate_model(
            model, p, lape_resolver, tokenizer, device,
            max_windows=args.max_windows, skip_refine=args.skip_refine,
        )
        rec = {"model_id": model_id, "zoo": zoo, **m}
        per_model.append(rec)
        by_zoo_raw.setdefault(zoo, []).append(rec)
        print(
            f"  [{model_id:36s}] raw_R2={m['raw_r2']:+.4f} ref20_R2={m['ref20_r2']:+.4f} "
            f"ms/win={m['ms_per_window_h100']:.2f}",
            flush=True,
        )

    by_zoo = {}
    for zoo, rows in sorted(by_zoo_raw.items()):
        n = len(rows)
        by_zoo[zoo] = {
            "n": n,
            "mean_raw_r2": round(sum(r["raw_r2"] for r in rows) / n, 4),
            "mean_ref10_r2": round(sum(r["ref10_r2"] for r in rows) / n, 4),
            "mean_ref20_r2": round(sum(r["ref20_r2"] for r in rows) / n, 4),
            "mean_raw_mse": round(sum(r["raw_mse"] for r in rows) / n, 6),
            "mean_ref20_mse": round(sum(r["ref20_mse"] for r in rows) / n, 6),
            "mean_ms_per_window_h100": round(sum(r["ms_per_window_h100"] for r in rows) / n, 2),
        }

    n_all = len(per_model)
    report = {
        "overall": {
            "n_models": n_all,
            "mean_raw_r2": round(sum(r["raw_r2"] for r in per_model) / n_all, 4),
            "mean_ref10_r2": round(sum(r["ref10_r2"] for r in per_model) / n_all, 4),
            "mean_ref20_r2": round(sum(r["ref20_r2"] for r in per_model) / n_all, 4),
            "mean_ms_per_window_h100": round(sum(r["ms_per_window_h100"] for r in per_model) / n_all, 2),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2),
        },
        "by_zoo": by_zoo,
        "per_model": per_model,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n=== OVERALL 4-ZOO HELD-OUT SUMMARY ===")
    print(json.dumps(report["overall"], indent=2))
    print(json.dumps(report["by_zoo"], indent=2))


if __name__ == "__main__":
    main()
