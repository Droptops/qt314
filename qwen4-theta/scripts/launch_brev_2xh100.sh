#!/usr/bin/env bash
# Turnkey 2x H100 96 GB (NVIDIA Brev) scale-up launcher for Qwen4-Theta!
# Usage (once signed into Brev 2x H100 96 GB instance):
#   bash scripts/launch_brev_2xh100.sh [spark-1.5b|spark-3b] [steps]
#
# Cost estimate on Brev 2x H100 96 GB (~$5.69/hr):
#   - 2,000 steps of spark-1.5b (~45-60 min): ~$5
#   - 4,000 steps of spark-3b (~2.5-3.5 hrs): ~$18-$22
set -euo pipefail

PRESET="${1:-spark-3b}"
STEPS="${2:-3000}"
DATA_DIR="${DATA_DIR:-$HOME/qwen4_theta_data/eval_zoos}"
LAPE_DIR="${LAPE_DIR:-$HOME/qwen4_theta_data/theta_lape}"
OUT_DIR="${OUT_DIR:-$HOME/qwen4_theta_runs/${PRESET}_brev_2xh100}"

echo "=== [1/4] Verifying 2x H100 GPUs & Python environment ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 -m pip install --upgrade pip
python3 -m pip install -e . huggingface_hub safetensors pyarrow datasets timm

echo "=== [2/4] Downloading Weight Space Labs official LAPE store (~1.75 GB) ==="
mkdir -p "$LAPE_DIR" "$DATA_DIR" "$OUT_DIR"
python3 - <<PY
from huggingface_hub import snapshot_download
snapshot_download(
    "weightspacelabs/theta-200M",
    allow_patterns=["preprocessing/*"],
    local_dir="$HOME/qwen4_theta_data/theta_200m_pre",
)
PY
ln -sfn "$HOME/qwen4_theta_data/theta_200m_pre/preprocessing" "$LAPE_DIR"

echo "=== [3/4] Downloading Weight Space Labs open eval zoos (ResNet18 CIFAR-10/100 + ViT CIFAR-10) ==="
python3 - <<PY
import json
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

api = HfApi()
root = Path("$DATA_DIR")
zoos = [
    ("resnet18-cifar10", "weightspacelabs/eval-zoo-resnet18-cifar10", 80),
    ("vit-cifar10", "weightspacelabs/eval-zoo-vit-cifar10", 80),
    ("resnet18-cifar100", "weightspacelabs/eval-zoo-resnet18-cifar100", 60),
]
records = []
for zname, repo, max_files in zoos:
    files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".safetensors"))
    chosen = files[:max_files]
    print(f"[Zoo] {repo}: downloading {len(chosen)}/{len(files)} checkpoints...", flush=True)
    for f in chosen:
        local = hf_hub_download(repo, f, repo_type="dataset", local_dir=str(root / zname))
        rel = str(Path(local).relative_to(root))
        records.append({
            "model_id": f"{zname}/{Path(f).parent.name}_{Path(f).stem}",
            "zoo": zname,
            "trajectory": f"{zname}::{Path(f).parent.name}",
            "path": rel,
        })

# Strict zero-trajectory-leakage train/val split
by_zoo = {}
for r in records:
    by_zoo.setdefault(r["zoo"], set()).add(r["trajectory"])
val_trajs = set()
for z, ts in by_zoo.items():
    st = sorted(ts)
    val_trajs.update(st[-max(1, len(st) // 5):])
for r in records:
    r["split"] = "val" if r["trajectory"] in val_trajs else "train"

(root / "zoo_metadata.json").write_text(json.dumps({"models": records}, indent=2) + "\n")
print(f"[Zoo] Saved metadata for {len(records)} checkpoints.")
PY

echo "=== [4/4] Launching 2x H100 96 GB DDP Training: preset=$PRESET steps=$STEPS ==="
# On 2x H100 96 GB (192 GB HBM3e), we can run large batch_size=8 x grad_accum=2 x 2 GPUs = 32 windows/step!
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
torchrun --standalone --nproc_per_node=2 scripts/train.py \
    --preset "$PRESET" \
    --dataset local-dir \
    --data-dir "$DATA_DIR" \
    --lape-dir "$LAPE_DIR" \
    --window-size 2048 \
    --batch-size 8 \
    --grad-accum 2 \
    --steps "$STEPS" \
    --warmup-steps 100 \
    --muon-lr 2e-3 \
    --adamw-lr 3e-4 \
    --kl-beta 1e-4 \
    --kl-warmup-steps 200 \
    --bf16 \
    --grad-checkpointing \
    --log-every 20 \
    --eval-every 200 \
    --save-every 500 \
    --output-dir "$OUT_DIR"

echo "=== Training complete! Checkpoint saved at $OUT_DIR/final ==="
echo "REMINDER: Copy $OUT_DIR/final to your DGX Spark and DELETE the Brev instance when done!"
