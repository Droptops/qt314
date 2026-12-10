#!/usr/bin/env bash
# Launch Qwen4-Theta training across 2x NVIDIA DGX Spark (ConnectX-7 200 GbE RoCEv2)
# OR on a single DGX Spark (set NNODES=1).
#
# Usage (Single Spark-FE coexisting with tensorfold-native, ~10-14 GB RAM):
#   NNODES=1 PRESET=spark-450m DATA_DIR=/path/to/eval-zoo bash scripts/launch_2x_spark.sh
#
# Usage (2x DGX Spark: Spark-FE as node 0, gx10-codex as node 1):
#   # On Spark-FE (head node):
#   NODE_RANK=0 MASTER_ADDR=<spark-fe-cx7-ip> IFACE=<cx7-iface> PRESET=spark-1.5b \
#       DATA_DIR=/path/to/eval-zoo bash scripts/launch_2x_spark.sh
#
#   # On gx10-codex (worker node):
#   NODE_RANK=1 MASTER_ADDR=<spark-fe-cx7-ip> IFACE=<cx7-iface> PRESET=spark-1.5b \
#       DATA_DIR=/path/to/eval-zoo bash scripts/launch_2x_spark.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-/home/droptops/theta/.venv}"
if [[ -x "$VENV_DIR/bin/python" ]]; then
  # shellcheck disable=SC1090
  source "$VENV_DIR/bin/activate"
elif [[ -x "$REPO_DIR/.venv/bin/python" ]]; then
  # shellcheck disable=SC1090
  source "$REPO_DIR/.venv/bin/activate"
fi

NNODES="${NNODES:-2}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
IFACE="${IFACE:-}"

PRESET="${PRESET:-spark-1.5b}"
DATASET="${DATASET:-local-dir}"
DATA_DIR="${DATA_DIR:-$REPO_DIR/data/eval-zoo}"
LAPE_DIR="${LAPE_DIR:-/home/droptops/models/theta-200M/preprocessing}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_DIR/runs/${PRESET}}"
WINDOW_SIZE="${WINDOW_SIZE:-2048}"
BATCH_SIZE="${BATCH_SIZE:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
STEPS="${STEPS:-5000}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

if [[ "$NNODES" -gt 1 ]]; then
  if [[ -n "$IFACE" ]]; then
    export NCCL_SOCKET_IFNAME="$IFACE"
    export GLOO_SOCKET_IFNAME="$IFACE"
  fi
  export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
  export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
fi

EXTRA_LAPE_ARGS=()
if [[ -d "$LAPE_DIR" ]]; then
  EXTRA_LAPE_ARGS=(--lape-dir "$LAPE_DIR")
  echo "[Launch] Using offline Theta LAPE store: $LAPE_DIR"
else
  echo "[Launch] LAPE_DIR ($LAPE_DIR) not found; falling back to StructuralFallbackLAPE"
fi

echo "[Launch] nnodes=$NNODES node_rank=$NODE_RANK master=$MASTER_ADDR:$MASTER_PORT preset=$PRESET"

if [[ "$NNODES" -eq 1 ]]; then
  python "$REPO_DIR/scripts/train.py" \
    --preset "$PRESET" \
    --dataset "$DATASET" \
    --data-dir "$DATA_DIR" \
    "${EXTRA_LAPE_ARGS[@]}" \
    --window-size "$WINDOW_SIZE" \
    --batch-size "$BATCH_SIZE" \
    --grad-accum "$GRAD_ACCUM" \
    --steps "$STEPS" \
    --bf16 \
    --grad-checkpointing \
    --output-dir "$OUTPUT_DIR" \
    "$@"
else
  torchrun \
    --nnodes="$NNODES" \
    --nproc_per_node=1 \
    --node_rank="$NODE_RANK" \
    --master_addr="$MASTER_ADDR" \
    --master_port="$MASTER_PORT" \
    "$REPO_DIR/scripts/train.py" \
    --preset "$PRESET" \
    --dataset "$DATASET" \
    --data-dir "$DATA_DIR" \
    "${EXTRA_LAPE_ARGS[@]}" \
    --window-size "$WINDOW_SIZE" \
    --batch-size "$BATCH_SIZE" \
    --grad-accum "$GRAD_ACCUM" \
    --steps "$STEPS" \
    --bf16 \
    --grad-checkpointing \
    --output-dir "$OUTPUT_DIR" \
    "$@"
fi
