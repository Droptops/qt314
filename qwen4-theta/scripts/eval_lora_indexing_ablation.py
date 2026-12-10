#!/usr/bin/env python3
"""Evaluate Qwen4-Theta LoRA weight-space indexing on the 6 held-out Pillar 3B Mistral-7B LoRAs.

Compares:
  1. Raw Qwen4-Theta encode() (no canonicalization, raw pooled latent)
  2. GL(r)-canonicalized + zero-reference encode_delta()
against:
  - Exact DeltaW Grassmann subspace similarity
  - Exact DeltaW Frobenius cosine similarity
  - Behavioral BGE cone similarity (ground truth)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from scipy.stats import spearmanr

from qwen4_theta import (
    LAPEResolver,
    LAPEStore,
    Qwen4ThetaModel,
    ThetaTokenizer,
    attach_signals,
    make_windows,
)


def pairwise_cosine(embs: dict[str, torch.Tensor], names: list[str]) -> list[float]:
    vals = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = F.normalize(embs[names[i]].float(), dim=-1)
            b = F.normalize(embs[names[j]].float(), dim=-1)
            vals.append(float((a * b).sum().item()))
    return vals


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--lape-dir", type=str, default="/home/droptops/models/theta-200M/preprocessing")
    ap.add_argument("--routing-dir", type=str, default="/home/droptops/qt314/results/pillar3_routing")
    ap.add_argument("--max-windows", type=int, default=8, help="Strided windows per LoRA to pool")
    ap.add_argument("--output", type=str, default=None)
    args = ap.parse_args()

    sys.path.insert(0, "/home/droptops/qt314")
    from unified_router.weight_indexer import WeightSpaceLibraryIndex

    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    model = Qwen4ThetaModel.from_pretrained(args.checkpoint).to(device).eval()
    lape_store = LAPEStore(args.lape_dir, lazy=True)
    lape_resolver = LAPEResolver(store=lape_store, allow_fallback=True, lape_dim=model.config.lape_dim)
    tokenizer = ThetaTokenizer(tokensize=model.config.token_size)

    routing_dir = Path(args.routing_dir)
    adapters_dir = routing_dir / "adapters"
    cones_dir = routing_dir / "cones"
    names = ["gsm8k", "arc_c", "boolq", "hellaswag", "csqa", "mmlu"]

    # 1. Exact analytical Grassmann & DeltaW cosine + BGE Cone similarity
    indexer = WeightSpaceLibraryIndex()
    cone_centroids: dict[str, np.ndarray] = {}
    for name in names:
        indexer.register_adapter(name, adapters_dir / f"lora_{name}")
        v = np.load(cones_dir / f"{name}.npz")["centroid"].astype(np.float32)
        cone_centroids[name] = v / max(np.linalg.norm(v), 1e-8)

    grass_vals, dw_vals, cone_vals = [], [], []
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            pairs.append(f"{a}-{b}")
            grass_vals.append(float(indexer.grassmann_sim(a, b)))
            dw_vals.append(float(indexer.deltaw_cos(a, b)))
            cone_vals.append(float(np.dot(cone_centroids[a], cone_centroids[b])))

    # 2. Qwen4-Theta raw encode() vs GL(r)-canonicalized encode_delta() across pooling modes
    raw_embs: dict[str, torch.Tensor] = {}
    pool_embs: dict[str, dict[str, torch.Tensor]] = {
        "mean": {},
        "flat": {},
        "energy": {},
        "gram": {},
        "hybrid": {},
    }
    z0_cache: torch.Tensor | None = None
    for name in names:
        sd = load_file(str(adapters_dir / f"lora_{name}" / "adapter_model.safetensors"), device="cpu")
        lape_map = lape_resolver.resolve(sd)
        for mode, canon in [("raw", False), ("delta", True)]:
            windows = make_windows(
                sd,
                tokenizer,
                window_size=model.config.window_size,
                canonicalize_lora=canon,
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
            n_win = min(args.max_windows, len(windows))
            if len(windows) <= n_win:
                sel = windows
            else:
                idx = [int(round(i * (len(windows) - 1) / max(1, n_win - 1))) for i in range(n_win)]
                sel = [windows[i] for i in idx]
            toks = torch.stack([w.tokens for w in sel]).to(device)
            masks = torch.stack([w.mask for w in sel]).to(device)
            pos = torch.stack([w.pos for w in sel]).to(device)
            lape_vecs = torch.stack([w.signals["lape"].float() for w in sel]).to(device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                z = model.encode(toks, pos, lape_vecs, sample=False).float()
                vm = masks.any(dim=-1).float().unsqueeze(-1)
                if mode == "raw":
                    pooled = ((z * vm).sum(dim=1) / vm.sum(dim=1).clamp_min(1.0)).mean(dim=0)
                    raw_embs[name] = pooled.cpu()
                else:
                    if z0_cache is None or z0_cache.shape != z.shape:
                        z0_cache = model.encode(torch.zeros_like(toks), pos, lape_vecs, sample=False).float()
                    dz = (z - z0_cache) * vm  # (n_win, T, latent_dim)
                    denom = vm.sum().clamp_min(1.0)
                    d_mean = dz.sum(dim=(0, 1)) / denom
                    d_flat = dz.reshape(-1)
                    d_rms = (dz.pow(2).sum(dim=(0, 1)) / denom).clamp_min(1e-12).sqrt()
                    d_abs = dz.abs().sum(dim=(0, 1)) / denom
                    d_eng = torch.cat([d_rms, d_abs], dim=-1)
                    dz_2d = dz.reshape(-1, dz.shape[-1])
                    d_gram = ((dz_2d.T @ dz_2d) / denom).reshape(-1)
                    d_hyb = torch.cat([F.normalize(d_eng, dim=-1), F.normalize(d_gram, dim=-1)], dim=-1)
                    pool_embs["mean"][name] = d_mean.cpu()
                    pool_embs["flat"][name] = d_flat.cpu()
                    pool_embs["energy"][name] = d_eng.cpu()
                    pool_embs["gram"][name] = d_gram.cpu()
                    pool_embs["hybrid"][name] = d_hyb.cpu()

    def _rho(x: list[float], y: list[float]) -> float:
        r = spearmanr(x, y).statistic
        return round(float(r) if np.isfinite(r) else 0.0, 4)

    def _summarize(embs: dict[str, torch.Tensor]) -> dict[str, float]:
        sims = pairwise_cosine(embs, names)
        return {
            "sim_min": round(min(sims), 6),
            "sim_max": round(max(sims), 6),
            "sim_spread": round(max(sims) - min(sims), 6),
            "vs_grassmann_rho": _rho(sims, grass_vals),
            "vs_deltaW_rho": _rho(sims, dw_vals),
            "vs_cone_rho": _rho(sims, cone_vals),
        }

    report = {
        "checkpoint": args.checkpoint,
        "n_adapters": len(names),
        "n_pairs": len(pairs),
        "max_windows": args.max_windows,
        "baselines": {
            "grassmann_vs_cone_rho": _rho(grass_vals, cone_vals),
            "deltaW_cos_vs_cone_rho": _rho(dw_vals, cone_vals),
        },
        "qwen4_theta_raw_encode": _summarize(raw_embs),
        "qwen4_theta_glr_encode_delta_mean": _summarize(pool_embs["mean"]),
        "qwen4_theta_glr_encode_delta_flat": _summarize(pool_embs["flat"]),
        "qwen4_theta_glr_encode_delta_energy": _summarize(pool_embs["energy"]),
        "qwen4_theta_glr_encode_delta_gram": _summarize(pool_embs["gram"]),
        "qwen4_theta_glr_encode_delta_hybrid": _summarize(pool_embs["hybrid"]),
    }
    print(json.dumps(report, indent=2), flush=True)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
