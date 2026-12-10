#!/usr/bin/env python3
"""Fast parallel downloader for the 4-zoo Qwen4-Theta v2 dataset (strictly holding out model_08 & model_09)."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

ZOOS = [
    ("resnet18-cifar10", "weightspacelabs/eval-zoo-resnet18-cifar10"),
    ("vit-cifar10", "weightspacelabs/eval-zoo-vit-cifar10"),
    ("resnet18-cifar100", "weightspacelabs/eval-zoo-resnet18-cifar100"),
    ("gpt2-lm1b", "weightspacelabs/eval-zoo-gpt2-lm1b"),
]

# Exact 16 held-out eval models from v1 h100_4zoo_eval.json (always included in val!)
MUST_INCLUDE_VAL = {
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
}


def even_sample(items: list[str], k: int) -> list[str]:
    if len(items) <= k:
        return items
    idxs = [round(i * (len(items) - 1) / max(1, k - 1)) for i in range(k)]
    seen = set()
    out = []
    for idx in idxs:
        if idx not in seen:
            seen.add(idx)
            out.append(items[idx])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, required=True)
    ap.add_argument("--per-train-traj", type=int, default=16, help="Checkpoints per model_00..07 trajectory")
    ap.add_argument("--per-val-traj", type=int, default=10, help="Checkpoints per model_08..09 trajectory")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    root = Path(args.data_root)
    lape_root = root / "theta_200m"
    zoo_root = root / "eval_zoo"
    zoo_root.mkdir(parents=True, exist_ok=True)

    print("[1/2] Downloading official Theta LAPE store (weightspacelabs/theta-200M/preprocessing)...", flush=True)
    snapshot_download(
        "weightspacelabs/theta-200M",
        allow_patterns=["preprocessing/*"],
        local_dir=str(lape_root),
    )

    print("[2/2] Selecting strictly leakage-free 4-zoo checkpoints (model_00..07 train, model_08..09 val)...", flush=True)
    api = HfApi()
    tasks: list[tuple[str, str, str, str]] = []
    for zname, repo in ZOOS:
        all_files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".safetensors"))
        by_traj: dict[str, list[str]] = {}
        for f in all_files:
            traj = f.split("/")[1]  # models/model_XX/...
            by_traj.setdefault(traj, []).append(f)

        chosen_train = 0
        chosen_val = 0
        for traj in sorted(by_traj.keys()):
            files = by_traj[traj]
            is_val = traj in ("model_08", "model_09")
            split = "val" if is_val else "train"
            k = args.per_val_traj if is_val else args.per_train_traj
            picked = set(even_sample(files, k))
            if is_val:
                for z_m, rel_m in MUST_INCLUDE_VAL:
                    if z_m == zname and rel_m in files:
                        picked.add(rel_m)
            for f in sorted(picked):
                tasks.append((zname, repo, f, split))
            if is_val:
                chosen_val += len(picked)
            else:
                chosen_train += len(picked)
        print(f"  [Zoo {zname:18s}] train={chosen_train} val={chosen_val}", flush=True)

    print(f"Downloading {len(tasks)} total safetensors across {args.workers} threads...", flush=True)

    def _dl(item: tuple[str, str, str, str]) -> dict:
        zname, repo, rel, split = item
        local = hf_hub_download(repo, rel, repo_type="dataset", local_dir=str(zoo_root / zname))
        p = Path(local)
        return {
            "model_id": f"{zname}/{Path(rel).parent.name}_{Path(rel).stem}",
            "zoo": zname,
            "trajectory": f"{zname}::{Path(rel).parent.name}",
            "split": split,
            "path": str(p.relative_to(zoo_root)).replace("\\", "/"),
        }

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        records = list(ex.map(_dl, tasks))

    records.sort(key=lambda r: (r["split"], r["zoo"], r["model_id"]))
    (zoo_root / "zoo_metadata.json").write_text(json.dumps({"models": records}, indent=2) + "\n", encoding="utf-8")
    n_tr = sum(1 for r in records if r["split"] == "train")
    n_va = sum(1 for r in records if r["split"] == "val")
    print(f"[Done] Prepared {n_tr} train + {n_va} val checkpoints in {zoo_root}!", flush=True)


if __name__ == "__main__":
    main()
