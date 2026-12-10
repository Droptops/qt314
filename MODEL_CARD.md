---
license: apache-2.0
language:
  - en
library_name: transformers
tags:
  - weight-space
  - autoencoder
  - gated-deltanet
  - moe
  - sparse-attention
  - lora
  - qt314
  - pytorch
pipeline_tag: feature-extraction
---

# Qwen4-Theta-1.5B-v2.1

**`Qwen4-Theta-1.5B-v2.1`** is a `1.52B`-parameter (`462.5M` active per token, `30.3%` active) sparse Mixture-of-Experts weight-space variational autoencoder trained to compress, reconstruct, refine, and embed neural network checkpoints across heterogeneous architectures (`ResNet-18`, `ViT`, `GPT-2`) and low-rank adapters (`LoRA`).

- **Codebase & Technical Paper:** [github.com/Droptops/qt314](https://github.com/Droptops/qt314)
- **Related Spun-Out Coding Agent (`QT-Fusion v3`):** [github.com/Droptops/qt-fusion](https://github.com/Droptops/qt-fusion) ([AGENT_CARD.md](https://github.com/Droptops/qt-fusion/blob/main/AGENT_CARD.md) — independent PIE-verified coding harness; does not use `Qwen4-Theta`)
- **Format:** `bfloat16` `safetensors` (`3.05 GB`, verified `0.0000` `R²` delta vs FP32 master weights on the 16-model held-out 4-zoo eval)
- **License:** Apache-2.0

---

## Architecture Summary

| Component | Configuration (`spark-1.5b` preset) |
|---|---|
| Total / Active Parameters | `1,524.2M` total / `462.52M` active (`30.34%`) |
| Encoder / Decoder Depth | `12` encoder layers + `12` decoder layers (`3:1` hybrid ratio) |
| Sequence Mixers | **Bidirectional Gated DeltaNet** (custom DV-tiled Triton kernels + 2×2 Block Schur WY inverse) & **Bidirectional Block-Sparse Attention** (partial RoPE with lazy deterministic `_get_inv_freq`) |
| Feed-Forward | **Qwen4 Sparse MoE** (`36` routed experts, top-6 active + shared expert, zero-sync CUTLASS `torch._grouped_mm`) |
| Residual Topology | Hyper-Connections (`hc_count=4`, BF16 matmul) + BF16 AdaLN decoder conditioning |
| Weight Tokenization | Lossless `ThetaTokenizer(tokensize=256)` + `LAPE` (`512`-dim layer positional embeddings) + `window_size=2048` |
| Latent Bottleneck | `128`-dim Gaussian variational latent per token (supports differentiable latent refinement through frozen decoder) |

---

## Training Summary (`v2.1`, 6,000 Cumulative H100 Steps)

- **Compute:** `2× NVIDIA H100 NVL 96 GB` DDP (`18,651 tok/s`, `35.04 GB` peak VRAM/GPU, FP32 master weights with Muon + AdamW).
- **Training Data:** Strictly train-split trajectories (`model_00..07`) of Weight Space Labs' 4 eval zoos (`gpt2-lm1b`, `resnet18-cifar10`, `resnet18-cifar100`, `vit-cifar10`) with continuous `--random-offset` stream slicing, `2×` `gpt2-lm1b` upsampling, `--weight-aug`, and infinite on-the-fly procedural `512..4096`-dim LoRA co-training (`--lora-procedural`). Held-out trajectories (`model_08..09`) and the 6 Mistral-7B evaluation LoRAs were **100% excluded from training**.
- **Convergence:** **10/10 consecutive `[NEW BEST]`** held-out 4-zoo checkpoints (`val @ 400..4000`) with zero overfitting.

---

## Held-Out Evaluation Results

### 1. 16-Model Held-Out 4-Zoo Reconstruction (`model_08..09`, Strided-8 Windows, H100 NVL)

| Zoo (`n=4` each) | `v1 2k` `raw R²` | **`v2.1 6k` `raw R²`** | `v1 2k` `ref10 R²` | **`v2.1 6k` `ref10 R²`** | `v1 2k` `ref20 R²` | **`v2.1 6k` `ref20 R²`** | H100 `ms/win` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gpt2-lm1b` | `+0.0210` | **`+0.0537`** (`+156%`) | `+0.0450` | **`+0.0715`** | `+0.0539` | **`+0.0836`** (`+55%`) | `60.35` (`42.6` steady) |
| `resnet18-cifar10` | `+0.4799` | `+0.4768` | `+0.4860` | **`+0.4905`** | `+0.4903` | **`+0.4953`** | `42.62` |
| `resnet18-cifar100` | `+0.3746` | **`+0.3788`** | `+0.3819` | **`+0.3909`** | `+0.3874` | **`+0.3952`** | `42.65` |
| `vit-cifar10` | `+0.4577` | **`+0.4613`** | `+0.4633` | **`+0.4674`** | `+0.4677` | **`+0.4689`** | `42.63` |
| **Overall 16-Model Mean** | `+0.3333` | **`+0.3427`** | `+0.3441` | **`+0.3551`** | `+0.3499` | **`+0.3608`** | **`47.06`** (`1.90×` vs v1) |

### 2. 11-Model Held-Out Head-to-Head on NVIDIA DGX Spark GB10

| Model | Active Params | `raw R²` | `ref10 R²` | `ref20 R²` | GB10 `ms/win` | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen4-Theta 1.5B` (Spark `160`-step) | `462.5M` | `-0.0234` | `+0.1240` | `+0.1959` | `369.81 ms` | `56.92 GB` |
| `Qwen4-Theta 1.5B` (H100 `v1 2k`) | `462.5M` | `+0.4487` | `+0.4551` | `+0.4596` | `366.34 ms` | `52.64 GB` |
| **`Qwen4-Theta 1.5B` (H100 `v2.1 6k`)** | **`462.5M`** | **`+0.4496`** | **`+0.4615`** | **`+0.4653`** | **`325.50 ms` (`311.6` steady)** | **`45.65 GB`** |
| Official `theta-200M` (full pretraining ref) | `200M` | `+0.8538` | `+0.8628` | `+0.8711` | `42.88 ms` | `6.02 GB` |
| Official `theta-1B` (full pretraining ref) | `1,000M` | `+0.8702` | `+0.8916` | `+0.9058` | `133.66 ms` | `18.60 GB` |

### 3. Global Weight-Space Geometry Alignment (64 Checkpoints)

- Global pairwise similarity correlation vs official `theta-200M`: **`ρ = +0.7976`** (`resnet18-cifar10: +0.8364`, `resnet18-cifar100: +0.7932`).
- Global pairwise similarity correlation vs official `theta-1B`: **`ρ = +0.6181`** (higher than `theta-200M` vs `theta-1B` at `+0.5260`).
- Cross-family `ResNet18 → ViT-S` detection AUC: **`1.0000`** (up from `0.9613` in v1).

### 4. Downstream Weight-Space Utility Suite (`benchmarks/utility_bench_qwen4_theta.py`, GB10)

| Utility Benchmark (`64` checkpoints, `results/qwen4_theta_v21_utility_bench.json`) | `Qwen4-Theta 1.5B v2.1` | `theta-200M` | `theta-1B` | Analytical 18D Stats |
|---|---:|---:|---:|---:|
| Backbone Task Fingerprinting (`40` models, LOTO AUC / 1-NN) | **`0.9714` / `90.0%`** | `0.9766` / `95.0%` | — | `0.9271` / `87.5%` |
| Trajectory Lineage Retrieval (`60` queries, Overall R@1 / MRR) | **`26.67%` / `0.3501`** | `25.00%` / `0.3191` | `16.67%` / `0.2405` | `8.33%` / `0.1653` |
| Trajectory Lineage Retrieval (`vit-cifar10` R@1 / MRR) | **`66.67%` / `0.7207`** | `62.50%` / `0.6729` | `41.67%` / `0.4622` | `20.83%` / `0.2971` |
| Zero-Data Epoch Regression (`resnet18-cifar10` Spearman `ρ` / `R²`) | **`0.9671` / `0.9560`** | `0.9928` / `0.9831` | `0.9959` / `0.9953` | `0.9902` / `0.9558` |
| Paired Tampering Detection (Gauss `0.005`/`0.02`, Rank-1 Trojan, `1.05×` Scale) | **`100.0%`** | `100.0%` | — | — |
| Long-Context Scaling (`8192` tokens, GB10 throughput / peak VRAM) | `5,794 tok/s` / `6.36 GB` | `38,640 tok/s` / `1.12 GB` | `12,527 tok/s` / `3.96 GB` | — |

---

## Honest Limitations & Usage Notes

1. **Pretraining Scale & Functional Reconstruction:** Trained for `6,000` steps across 4 public eval zoos (~`$63` total cloud budget), not a 50k-model web-scale pretraining corpus — reconstruction `R²` (`0.465` ref20 on vision, `0.084` on GPT-2) is an intermediate research checkpoint. Full end-to-end CIFAR-10 ResNet-18 checkpoint reconstruction (`R² = 0.42` ref20) and latent midpoint merging currently remain at chance accuracy (`10.26%`, similar to `theta-200M` raw `12.94%` / midpoint `9.76%`), confirming this checkpoint is best suited for **weight-space embedding, fingerprinting, lineage retrieval, and paired tampering detection** rather than zero-shot functional checkpoint synthesis.
2. **LoRA Library Indexing:** Procedural LoRA co-training improved `Qwen4-Theta`'s second-order `encode_delta` modes substantially (`delta_gram: -0.275 → +0.350`, `delta_energy: -0.525 → +0.318` `vs_ΔW`), but exact analytical `O(r^2 d)` Grassmann similarity (`ρ = +0.9179` vs behavioral cones) remains far stronger for production LoRA library indexing.
3. **Within-ViT Residual Ranking:** Random weight sign-flip augmentation (`--weight-aug`) improved reconstruction `R²` and `ResNet18→ViT` family AUC (`1.0000`), but compressed intra-ViT residual rank ordering (`swap_spearman_rho = -0.0626` vs `v1 2k`'s `+0.7991`). If your downstream application requires strict within-ViT residual ranking, use `v1` or fine-tune without sign-flip augmentation.

---

## Usage

```python
import torch
from qwen4_theta import LAPEResolver, Qwen4ThetaModel, ThetaTokenizer, attach_signals, make_windows

model = Qwen4ThetaModel.from_pretrained("Droptops/Qwen4-Theta-1.5B-v2.1").to("cuda", dtype=torch.bfloat16).eval()

# Tokenize any PyTorch state_dict
tok = ThetaTokenizer(tokensize=256)
windows = make_windows(my_net.state_dict(), tok, window_size=2048)
resolver = LAPEResolver(store=None, allow_fallback=True)
attach_signals(windows, resolver.resolve(my_net.state_dict()), my_net.state_dict(), tok)

tokens = windows[0].tokens.unsqueeze(0).to("cuda", dtype=torch.bfloat16)
pos = windows[0].pos.unsqueeze(0).to("cuda")
lape = windows[0].signals["lape"].unsqueeze(0).to("cuda", dtype=torch.bfloat16)

with torch.no_grad():
    z = model.encode(tokens, pos, lape, sample=False)
    recon = model.decode(z, pos, lape)
```
