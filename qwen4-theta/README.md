# Qwen4-Theta

A **Qwen4-architecture bidirectional hybrid MoE weight-space foundation model** following the [Weight Space Labs Theta](https://huggingface.co/weightspacelabs) cVAE formulation.

## Architecture

Qwen4-Theta replaces Theta's dense GPT-style transformer backbone with the core building blocks of `Qwen/Qwen4-35B-A3B` adapted for **non-causal weight-space autoencoding**:

- **3:1 Hybrid Sequence Mixer** (in both encoder and decoder):
  - **3 × Bidirectional Gated DeltaNet** (`src/qwen4_theta/model/gated_deltanet.py`): chunkwise parallel WY gated delta rule (automatically accelerates with `flash-linear-attention` if installed; exact FP32 PyTorch WY fallback included), alternating forward/reverse directions across layers (or `"dual"` split-head mode) for linear-time $O(T)$ global bidirectional context.
  - **1 × Bidirectional Qwen Sparse Attention** (`src/qwen4_theta/model/sparse_attention.py`): GQA + QK-RMSNorm + partial RoPE (`0.25`) + sigmoid output gate + MQA block-sparse indexer that engages automatically when `T > indexer_budget` (enabling >2,048-token and whole-network windows!).
- **Packed Routed + Shared SwiGLU MoE** (`src/qwen4_theta/model/moe.py`): 3D packed expert tensors `(E, 2*d_ff, d_model)` for DDP safety (`find_unused_parameters=False`) + gated shared expert + Switch load-balancing and router z-loss.
- **4-Branch Gated Residual / Hyper-Connections** (`src/qwen4_theta/model/hyper_connections.py`): Qwen4's `hc_count=4` parallel residual streams initialized to exact identity.
- **Theta-Compatible Weight-Space cVAE Interface** (`src/qwen4_theta/tokenizer.py`, `src/qwen4_theta/lape.py`, `src/qwen4_theta/model/conditioning.py`):
  - Exact Theta mixed tokenizer (256-weight tokens, `PACK_MAX_ROW_WIDTH=2`, `(layer, row, col)` positions, lossless `state_dict` roundtrip).
  - 128-d Gaussian VAE latent bottleneck ($2\times$ compression).
  - Sinusoidal `[row, col]` + 512-d LAPE conditioning (reads Theta's precomputed `lape.safetensors` + `lape_index.json` via low-RAM memory-mapped slicing!).
  - DiT AdaLN-Zero text-description conditioning on decoder blocks with 10% learned-null CFG dropout.
- **Muon + AdamW Hybrid Optimizer** (`src/qwen4_theta/optimizer.py`): 5-step Newton-Schulz orthogonalized momentum for 2D hidden weights **and** per-expert slices of packed 3D MoE tensors, paired with AdamW for heads, norms, routers, convs, and Hyper-Connections.

## Presets

| Preset | Config | d_model | Enc/Dec Layers | Experts (Active) | Total / Active Params | Target Hardware / Memory |
|---|---|---:|---:|---:|---:|---|
| `tiny` | `configs/tiny.json` | 512 | 4 / 4 | 16 (4) | **68.8M / 31.1M** (45.1%) | RTX 4070 SUPER (12 GB) / quick dev (~2–3 GB) |
| `spark-450m` | `configs/spark_450m.json` | 768 | 8 / 8 | 24 (4) | **412.0M / 128.9M** (31.3%) | Single DGX Spark with ~22 GiB free (~10–14 GB BF16) |
| `spark-1.5b` | `configs/spark_1.5b.json` | 1280 | 12 / 12 | 36 (6) | **1,524.2M / 462.5M** (30.3%) | 1× or 2× DGX Spark 128 GB (~24–32 GB BF16) |
| `spark-3b` | `configs/spark_3b.json` | 1536 | 12 / 12 | 64 (6) | **3,076.0M / 612.9M** (19.9%) | 1× or 2× DGX Spark 128 GB (~45–60 GB BF16) |

## Quickstart

### 1. Local Install & Smoke Test (Windows / Linux GPU)

```bash
pip install --no-deps -e .
pytest tests/test_qwen4_theta.py -v

# End-to-end training smoke test on synthetic CNN/MLP/TinyViT model zoo
python scripts/train.py --preset tiny --dataset synthetic --steps 40 --batch-size 2 --window-size 512 --bf16 --output-dir runs/smoke

# Evaluate raw reconstruction + differentiable latent refinement
python scripts/evaluate.py --checkpoint runs/smoke/final --data-dir data/synthetic_zoo --window-size 512 --refine-steps 15 --bf16
```

### 2. Running on `Spark-FE` (Reusing Existing Venv & Offline Theta LAPE)

If `/home/droptops/theta/.venv` (`torch+cu130`) and `/home/droptops/models/theta-200M/preprocessing/` are already on the Spark:

```bash
# Reuses /home/droptops/theta/.venv automatically without touching torch+cu130
bash scripts/setup_dgx_spark.sh

# Coexist with ~92 GiB background workloads (~10-14 GB BF16, lazy mmap LAPE):
NNODES=1 PRESET=spark-450m \
  DATASET=eval-zoo \
  DATA_DIR=/home/droptops/data/eval-zoos \
  LAPE_DIR=/home/droptops/models/theta-200M/preprocessing \
  bash scripts/launch_2x_spark.sh --eval-zoo-repo resnet18-cifar10
```

### 3. Multi-Node Training Across 2× DGX Spark (ConnectX-7 200 GbE)

Once both Sparks have free memory (`Spark-FE` + `gx10-codex`):

```bash
# Node 0 (Spark-FE):
NODE_RANK=0 MASTER_ADDR=<spark-fe-cx7-ip> IFACE=<cx7-iface> \
  PRESET=spark-1.5b DATA_DIR=/home/droptops/data/eval-zoos \
  LAPE_DIR=/home/droptops/models/theta-200M/preprocessing \
  bash scripts/launch_2x_spark.sh

# Node 1 (gx10-codex):
NODE_RANK=1 MASTER_ADDR=<spark-fe-cx7-ip> IFACE=<cx7-iface> \
  PRESET=spark-1.5b DATA_DIR=/home/droptops/data/eval-zoos \
  LAPE_DIR=/home/droptops/models/theta-200M/preprocessing \
  bash scripts/launch_2x_spark.sh
```

### 4. Precomputing Custom LAPE Embeddings Offline

To compute Theta-compatible LAPE vectors only for layers not already in Theta's 1.59M-entry store:

```bash
python scripts/precompute_lape.py \
  --data-dir /path/to/custom-zoo \
  --base-lape-dir /home/droptops/models/theta-200M/preprocessing \
  --output-dir /path/to/custom-lape
```
