#!/usr/bin/env bash
# Setup qwen4-theta on NVIDIA DGX Spark (ARM64 GB10 Blackwell).
# Reuses /home/droptops/theta/.venv automatically if present (preserving torch+cu130).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-/home/droptops/theta/.venv}"
INSTALL_FLA="${INSTALL_FLA:-0}"

if [[ -d "$VENV_DIR" && -x "$VENV_DIR/bin/python" ]]; then
  echo "[Setup] Reusing existing DGX Spark venv: $VENV_DIR"
  # shellcheck disable=SC1090
  source "$VENV_DIR/bin/activate"
  python -c "import torch; print('[Torch]', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
  echo "[Setup] Installing qwen4-theta editable (--no-deps to preserve cu130 torch stack)..."
  pip install --no-deps -e "$REPO_DIR"
else
  VENV_DIR="$REPO_DIR/.venv"
  echo "[Setup] Creating fresh venv at $VENV_DIR..."
  python3 -m venv "$VENV_DIR"
  # shellcheck disable=SC1090
  source "$VENV_DIR/bin/activate"
  pip install --upgrade pip
  pip install -e "$REPO_DIR[data,dev]"
fi

if [[ "$INSTALL_FLA" == "1" ]]; then
  echo "[Setup] Installing optional flash-linear-attention (Triton Gated DeltaNet kernels)..."
  pip install --no-build-isolation flash-linear-attention || echo "[Warn] fla optional install failed; PyTorch chunkwise WY fallback will be used."
fi

echo "[Verify] Running qwen4-theta test suite..."
pytest "$REPO_DIR/tests/test_qwen4_theta.py" -q
echo "[Done] qwen4-theta is ready in $VENV_DIR"
