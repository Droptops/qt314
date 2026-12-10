#!/usr/bin/env python3
"""Precompute Theta-compatible LAPE embeddings for a model zoo.

Saves `lape.safetensors`, `lape_index.json`, and `lape_config.json` in exact Theta format.
Supports reusing an existing base store (such as `/home/droptops/models/theta-200M/preprocessing`)
so only genuinely missing custom layers need to be embedded via Qwen/Qwen3-Embedding-8B.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from qwen4_theta.data import load_checkpoint_state_dict
from qwen4_theta.lape import (
    LAPEStore,
    LocalQwenLAPEEncoder,
    StructuralFallbackLAPE,
    layer_string,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Precompute LAPE store for a checkpoint directory")
    p.add_argument("--data-dir", type=str, required=True, help="Directory containing model checkpoints")
    p.add_argument("--output-dir", type=str, required=True, help="Output directory for lape.safetensors")
    p.add_argument(
        "--base-lape-dir",
        type=str,
        default=None,
        help="Optional existing Theta LAPE store to pull hits from before computing missing keys",
    )
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3-Embedding-8B")
    p.add_argument("--lape-dim", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument(
        "--fallback-structural",
        action="store_true",
        help="Use deterministic structural embedder instead of loading Qwen3-Embedding-8B",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.data_dir)
    ckpts = sorted(
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix in {".safetensors", ".pt", ".pth"}
        and p.name != "lape.safetensors"
    )
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found under {root}")

    unique_items: dict[str, tuple[str, tuple[int, ...]]] = {}
    for p in ckpts:
        sd = load_checkpoint_state_dict(p)
        for key, val in sd.items():
            if torch.is_tensor(val) and val.is_floating_point() and val.numel():
                shape = tuple(val.shape)
                unique_items[layer_string(key, shape)] = (key, shape)

    all_strings = sorted(unique_items.keys())
    print(f"[Scan] Found {len(all_strings)} unique (name, shape) layer signatures across {len(ckpts)} checkpoints.")

    entries: dict[str, torch.Tensor] = {}
    if args.base_lape_dir:
        base_store = LAPEStore(args.base_lape_dir, lazy=True)
        if base_store.exists():
            hits = base_store.lookup(all_strings)
            entries.update(hits)
            print(f"[Base LAPE] Reused {len(hits)}/{len(all_strings)} embeddings from {args.base_lape_dir}")

    missing = [s for s in all_strings if s not in entries]
    if missing:
        if args.fallback_structural:
            print(f"[Fallback] Encoding {len(missing)} missing signatures with StructuralFallbackLAPE...")
            fb = StructuralFallbackLAPE(dim=args.lape_dim)
            for s in missing:
                k, shape = unique_items[s]
                entries[s] = fb.encode_one(k, shape)
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"[Qwen3-Embedding] Encoding {len(missing)} missing signatures on {device} via {args.model_id}...")
            encoder = LocalQwenLAPEEncoder(
                model_id=args.model_id,
                lape_dim=args.lape_dim,
                device=device,
            )
            entries.update(encoder.encode_layer_strings(missing, batch_size=args.batch_size))

    LAPEStore.save(args.output_dir, entries, lape_dim=args.lape_dim)
    print(f"[Saved] Wrote {len(entries)} LAPE vectors to {args.output_dir}")


if __name__ == "__main__":
    main()
