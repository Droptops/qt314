# QT 3.14 — Unified Multi-LoRA Serving, PIE Calibrated Pruning, `Qwen4-Theta 1.5B` & QT-Fusion v3

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![Weights on HF](https://img.shields.io/badge/HuggingFace-Qwen4--Theta--1.5B--v2.1-ffd21e.svg)](https://huggingface.co/Droptops/Qwen4-Theta-1.5B-v2.1)
[![Agent Card](https://img.shields.io/badge/Agent_Card-QT--Fusion_v3_(87.64%25_TB2.1)-2ea44f.svg)](AGENT_CARD.md)

**QT 3.14** is a unified research, serving, and agentic systems stack connecting four empirically tested pillars under strict zero-test-leakage protocols:

1. **Unified Weight-Space Multi-LoRA Serving Router & OpenAI-Compatible API (`unified_router/`, `serving/`):**
   - Exact `O(r^2 d)` gauge-invariant **Grassmann + ΔW LoRA Indexer** (`ρ = +0.918` vs behavioral cones, `< 15 ms`, zero `d_out × d_in` materialization).
   - **Cone-of-Competence + Grassmann-Modulated Top-2 LoRA Merging** with zero-leakage **Procedural vs. Parametric-Factual out-of-cone gating** and live **`SakanaAI/text-to-lora` hot-insert** (`7.88s` forge → `0.069 ms` cache hits).
   - **Adapter-Keyed KV Prefix Cache** recovering **`75.0%` KV cache hits** across 6 mixed LoRAs on real GPU inference (**`2.20×` faster TTFT** than interleaved multi-LoRA, **`1.42×` faster** than uncached base).
   - Drops into any OpenAI client via `POST /v1/chat/completions` (including SSE streaming + live Mission Control HTML telemetry UI).
2. **PIE Calibrated Cross-Family Pruning & Selective Abstention (`pillar3_pie_routing/`):**
   - Pre-registered follow-up (`SHA-256: 3603de32...`) solving the `H2` fatal-kill problem via state-level sibling floors (`k_floor = 2`) and dev-calibrated `τ_fatal`.
   - Passes **all 3 pre-registered hypotheses (`H1 / H2 / H3`)**: raises Game-of-24 solves **above unpruned search** (`10.0% → 16.67%`, `+6.67 pts`) while cutting tokens **`-54.44%`** (`3.66×` tokens/solve, `2.54×` wall-clock speedup, `ECE = 0.0391`).
3. **`Qwen4-Theta 1.5B` Weight-Space Autoencoder (`qwen4-theta/`, `benchmarks/`):**
   - Hybrid **Bidirectional Gated DeltaNet** (custom DV-tiled Triton forward/backward kernels + 2×2 Block Schur Complement WY inverse) + **Bidirectional Sparse Attention** + **CUTLASS `torch._grouped_mm` Sparse MoE** (`1.52B` total / `462.5M` active, `30.3%` active).
   - **`2.49×`** faster DGX Spark GB10 training, **`1.90×`** faster H100 inference (`42.63 ms/win` steady-state), **10/10 consecutive `[NEW BEST]`** held-out 4-zoo records (`raw R² +0.3333 → +0.3427`, `ref20 +0.3499 → +0.3608`, `gpt2 +156%`), and **`ρ = +0.7976`** global 64-model alignment with official `theta-200M`.
   - Downstream weight-space utility benchmark (`benchmarks/utility_bench_qwen4_theta.py`): **`0.9714` AUC / `90.0%` 1-NN** backbone fingerprinting, **`66.67%` R@1 / `0.7207` MRR** `vit-cifar10` trajectory lineage retrieval (beating official `theta-200M` and `theta-1B`), **`ρ = 0.9671` / `R² = 0.9560`** epoch regression, and **`100%`** paired tampering detection.
4. **QT-Fusion v3 Cross-Family PIE-Verified Coding Agent (`qt_fusion/`):**
   - Asymmetric three-family coding harness combining **`claude-opus-5-5`** (Architect & 2-turn Rescue), **`gemini-4-neon`** (high-throughput Executor handling `70.5%` of turns), **`gpt-6.2-sol`** (`/v1/responses` third-family failover), and a two-stage **Cross-Family PIE Terminal Verifier** (`gemini-decision-1` fast-path + `gpt-6-luna` deep auditor).
   - Evaluated on **all 89/89 Official Pinned Terminal-Bench 2.1 tasks** natively on `linux/arm64` via Harbor (`0` x86-incompatible tasks): achieves **`78 / 89` (`87.64%`)** strict single-pass `pass@1` (**`0` timeouts**, **`78 / 87` = `89.66%`** excluding 2 provider cyber-policy blocks, **`$0.2422`** median / **`$0.3515`** mean cost per task), **`82 / 89` (`92.13%`)** two-run `pass@2`, and **`6 / 6` (`100.0%`) PIE rejection precision** with **`0` false rejections** across `190` verdicts (`$0.0947` = `0.30%` of clean v3 spend). See [AGENT_CARD.md](AGENT_CARD.md) and [TB21_FULL89_REPORT.md](results/harbor_tb21_full89/TB21_FULL89_REPORT.md).

---

## Architecture Overview

```mermaid
flowchart LR
    Q["Incoming Prompt"] --> BGE["BGE-Large Encoder"]
    BGE --> Gate{"In-Library Cone Gate"}
    Gate -->|"High Margin"| Single["CONE_SINGLE LoRA"]
    Gate -->|"Boundary"| Merge["CONE_TOP2_MERGE (Grassmann-Modulated)"]
    Gate -->|"Out-of-Cone"| OOD{"Procedural vs Factual Gate"}
    OOD -->|"Parametric Factual"| Base["BASE_FACTUAL_FALLBACK (0.06 ms)"]
    OOD -->|"Procedural Task"| Cache{"T2L Adapter Cache"}
    Cache -->|"Hit"| Hit["T2L_CACHE_HIT (0.07 ms)"]
    Cache -->|"Miss"| Synth["SakanaAI Text-to-LoRA Hot-Insert (7.9 s)"]
    Synth --> Idx["Exact Grassmann + DeltaW Index (rho=0.918)"]
    Single --> KV["Adapter-Keyed KV Prefix Cache (2.20x TTFT)"]
    Merge --> KV
    Base --> KV
    Hit --> KV
    Idx --> KV
    KV --> PIE["PIE Calibrated Verifier / Pruner (ECE 0.039)"]
    PIE --> Out["OpenAI /v1/chat/completions + PIE Authority Tier"]
```

---

## Headline Verified Benchmarks

### 1. Unified Multi-LoRA Serving Router (480 Prompts / 8 Benchmarks, Mistral-7B, Zero Test Leakage)

| Benchmark | In-Library? | Base Acc | **QT 3.14 Router** | Δ vs Base | Dominant Route Mode | Median Route |
|---|:-:|---:|---:|---:|---|---:|
| `gsm8k` | Yes | `6.67%` | **`30.00%`** | **`+23.33 pts`** | `CONE_SINGLE` (`55/60`) | `0.319 ms` |
| `arc_c` | Yes | `60.00%` | **`76.67%`** | **`+16.67 pts`** | `CONE_TOP2_MERGE` (`51/60`) | `0.301 ms` |
| `boolq` | Yes | `78.33%` | **`81.67%`** | **`+3.33 pts`** | `CONE_SINGLE` (`42/60`) | `0.299 ms` |
| `hellaswag` | Yes | `43.33%` | **`60.00%`** | **`+16.67 pts`** | `CONE_SINGLE` (`41/60`) | `0.306 ms` |
| `csqa` | Yes | `55.00%` | **`70.00%`** | **`+15.00 pts`** | `CONE_TOP2_MERGE` (`39/60`) | `0.305 ms` |
| `mmlu` | Yes | `48.33%` | **`50.00%`** | **`+1.67 pts`** | `BASE_FACTUAL_FALLBACK` (`33/60`) | `0.066 ms` |
| `triviaqa` | **No (OOD Factual)** | `65.00%` | **`65.00%`** | **`0.00 pts`** | `BASE_FACTUAL_FALLBACK` (`60/60`) | `0.058 ms` |
| `mbpp` | **No (OOD Procedural)** | `28.33%` | **`45.00%`** | **`+16.67 pts`** | `T2L_SYNTH` (`1`) + `T2L_CACHE_HIT` (`59`) | `0.069 ms` |
| **Overall 8-Eval Mean** | **All 480** | **`48.12%`** | **`59.79%`** | **`+11.67 pts`** | **Zero regressions on any eval** | **`< 0.32 ms`** |

- **PIE Selective Tiers (dev-fitted, `AUC = 0.6508`):** `HIGH_CONF_SERVE` **`82.61%`** (`9.6%` cov) > `STANDARD_SERVE` **`59.73%`** (`76.0%` cov) > `ABSTAIN_OR_ESCALATE` **`44.93%`** (`14.4%` cov); 50% coverage accuracy = **`73.75%`**.
- **Real GPU Adapter-Grouped KV Prefix Cache (24 mixed 6-LoRA requests, 777-tok prefix):** `naive_interleaved_6lora 313.45 ms (0% hit)` → **`adapter_grouped_6lora 142.21 ms (75.0% hit, 2.20× speedup vs interleaved, 1.42× vs uncached base)`**.

### 2. PIE Tier 1 v2 Pre-Registered Tree Search Pruning (Game of 24 `n=30`, `Qwen3-8B` + `Mistral-7B` Pruner)

| Condition | Solved | Solve Rate | Total Tokens | Tok / Solve | Token Δ vs `U` | `f_fatal` | `ECE` | `H1 / H2 / H3` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `U` (Unpruned) | `3/30` | `10.00%` | `15,067` | `5,022.3` | `0.00%` | `0.000` | — | Reference |
| `B` (Self-Judge) | `3/30` | `10.00%` | `21,415` | `7,138.3` | `+42.13%` | `0.000` | `0.8954` | Control |
| `C1_v1` (Fixed `τ=0.40`) | `0/30` | `0.00%` | `1,353` | `∞` | `-91.02%` | `1.000` | `0.0391` | `PASS / KILLED / PASS` |
| **`C2_state_floor` (`k_floor=2`)** | **`5/30`** | **`16.67%`** | **`6,899`** | **`1,379.8`** (`3.64×`) | **`-54.20%`** | **`0.143`** | **`0.0391`** | **`PASS / PASS / PASS`** |
| **`C3_adaptive_beam`** | **`5/30`** | **`16.67%`** | **`6,863`** | **`1,372.6`** (`3.66×`) | **`-54.44%`** | **`0.143`** | **`0.0391`** | **`PASS / PASS / PASS`** |

### 3. `Qwen4-Theta 1.5B` v2.1 Held-Out 4-Zoo Reconstruction, Kernels & Downstream Utility

| Model / Eval | `raw R²` | `ref10 R²` | `ref20 R²` | `gpt2 raw → ref20` | H100 `ms/win` | GB10 Train Speed |
|---|---:|---:|---:|---|---:|---:|
| `Qwen4-Theta 1.5B` (`v1 2k`) | `+0.3333` | `+0.3441` | `+0.3499` | `+0.0210 → +0.0539` | `89.38 ms` | `702 tok/s` |
| **`Qwen4-Theta 1.5B` (`v2.1 6k`)** | **`+0.3427`** | **`+0.3551`** | **`+0.3608`** | **`+0.0537 → +0.0836`** | **`47.06 ms` (`42.6` steady)** | **`1,747 tok/s` (`2.49×`)** |

- **Downstream Weight-Space Utility (`results/qwen4_theta_v21_utility_bench.json`):** `0.9714` pairwise AUC / `90.0%` 1-NN backbone fingerprinting across 40 checkpoints; `66.67%` R@1 / `0.7207` MRR `vit-cifar10` trajectory lineage retrieval (beating official `theta-200M` `0.4056` and `theta-1B` `0.6250`); `ρ = 0.9671` / `R² = 0.9560` epoch regression; `100%` paired tampering detection; `10.26%` CIFAR-10 midpoint functional reconstruction (honestly bounded by `~0.36` raw `R²` at 6k steps — see [MODEL_CARD.md](MODEL_CARD.md)).

### 4. QT-Fusion v3 on Official Terminal-Bench 2.1 (89/89 Native ARM64, Pinned Harbor Dataset)

Pinned dataset: `terminal-bench/terminal-bench-2-1@sha256:7d7bdc1cbedad549fc1140404bd4dc45e5fd0ea7c4186773687d177ad3a0699a` (`89/89` verified `linux/arm64`, `0` x86-incompatible).

| Configuration | Protocol | Official Score | Timeouts / Exc | Mean / Median Cost | Notes |
|---|---|---:|---:|---:|---|
| Baseline ReAct (`gemini-4-neon`) | 6-task arm64 control | `2 / 6` (`33.3%`) | `0` / `2` `BadRequestError` | `$0.0818` | Direct single-model baseline without Fusion/PIE |
| QT-Fusion (same 6-task subset) | Control / Full-89 v2 | **`4–5 / 6` (`66.7–83.3%`)** | `0` / `0` | `$0.17–$0.19` | **`+33.3` to `+50.0 pp`** harness lift over baseline |
| QT-Fusion v2 (Full 89) | Single-pass `pass@1` | **`76 / 89` (`85.39%`)** | `2` / `0` | `$0.3378` / `$0.2273` | Prior full sweep before v3 fixes |
| **QT-Fusion v3 (Full 89 Clean)** | **Strict `pass@1`, 0 retries** | **`78 / 89` (`87.64%`)** | **`0` / `1` (`cyber_policy`)** | **`$0.3515` / `$0.2422`** | **`78 / 87` (`89.66%`) excl. 2 cyber-policy blocks; `70.5%` turns on `gemini-4-neon`** |
| QT-Fusion `v2 ∪ v3_clean` | Two-run `pass@2` union | **`82 / 89` (`92.13%`)** | — | — | `83 / 89` (`93.26%`) incl. `v3_retry_2_oai` `vulnerable-secret` pass |

- **Cross-Family PIE Verifier (Cumulative across `190` verdicts / `201` Harbor trials):** **`6 / 6` (`100.0%`) rejection precision**, **`0` false rejections**, total PIE cost **`$0.3378`** (`0.48%` of `$71.07` total campaign spend; `$0.0947` = `0.30%` on the clean v3 pass).
- **Important leaderboard distinction:** TB 2.1 (`87.64%` clean `pass@1`) is a distinct benchmark from the much harder AA Coding Agent Index v2.1 / Terminal-Bench 4.1 (`~58` band). See [AGENT_CARD.md](AGENT_CARD.md) for full details and honest limitations.

---

## Honest Negative Findings & Key Systems Bugs Fixed

- **Exact Analytical Grassmann Beats Neural LoRA Indexing:** Even after infinite procedural LoRA co-training lifted `Qwen4-Theta`'s second-order LoRA modes from negative to positive (`delta_gram: -0.275 → +0.350`, `delta_energy: -0.525 → +0.318` `vs_ΔW`), exact `O(r^2 d)` analytical Grassmann (`ρ = +0.9179` vs behavioral cones across 100% of all 64 adapter matrices) stays the production router's indexer.
- **`transformers 5.x` Meta-Device `persistent=False` RoPE Bug:** `from_pretrained()` allocated `PartialRotaryEmbedding.inv_freq` via uninitialized `torch.empty`, leaving heap garbage/NaNs across all 6 full-attention layers. Fixed via lazy device-cached `_get_inv_freq(device)` and locked with a dedicated regression test in `qwen4-theta/tests/test_qwen4_theta.py`.
- **Sign-Flip Augmentation Tradeoff on `ViT-S`:** Random weight sign-flip augmentation (`--weight-aug`) boosted held-out reconstruction `R²` and raised `ResNet18→ViT-S` separation AUC to `1.0000`, but flattened intra-ViT residual rank ordering (`swap_spearman_rho = -0.0626` vs `v1`'s `+0.7991`). See [PAPER.md](PAPER.md) and [MODEL_CARD.md](MODEL_CARD.md) for full details.
- **QT-Fusion v2→v3 Systems Fixes & Honest Limits:** Fixed a silent trailing `\n` corruption in `BaseSandbox.write_file()` (`echo ... | base64 -d`), added native OpenAI `/v1/responses` support for GPT-6 reasoning + function tools (`gpt-6.2-sol`), capped empty refusal loops (`15×` cheaper on safety refusals), and added cooperative `780s` deadlines (`2 → 0` timeouts). Remaining misses on TB 2.1 are `2` upstream provider cybersecurity policy blocks (`break-filter-js-from-html`, `vulnerable-secret`), `5` persistent capability misses (`install-windows-3.11`, `make-doom-for-mips`, `make-mips-interpreter`, `pytorch-model-cli`, `video-processing`), and `4` stochastic `pass@1` flips. See [AGENT_CARD.md](AGENT_CARD.md).

---

## Quickstart

### 1. Run the OpenAI-Compatible Serving Server + Live Mission Control UI

```bash
pip install -e ".[serving]"
pip install -e ./qwen4-theta

# Launch on GPU (default port 8314, serves Dashboard UI at http://localhost:8314/)
python -m serving.server \
  --host 0.0.0.0 \
  --port 8314 \
  --routing-dir results/pillar3_routing

# Or test zero-GPU mock mode immediately:
python -m serving.server --mock --port 8314
```

Point any OpenAI SDK client at it:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8314/v1", api_key="qt314")
resp = client.chat.completions.create(
    model="qt314-router",
    messages=[{"role": "user", "content": "Janet's ducks lay 16 eggs per day..."}],
    max_tokens=160,
)
print(resp.choices[0].message.content)
```

### 2. Run QT-Fusion v3 Coding Agent (CLI, Proxy, or Harbor)

```bash
pip install -e ".[fusion]"

# Verify configured providers (GEMINI_API_KEY, ANTHROPIC_API_KEY, OPENAI_API_KEY)
qt-fusion check

# Run QT-Fusion v3 on a local repository task
qt-fusion run --workdir . --mode swe_pr --prompt "Fix the bug in foo.py and add a regression test."

# Or start the OpenAI-compatible /v1 Fusion proxy (port 8315)
qt-fusion proxy --host 127.0.0.1 --port 8315
```

### 3. Run the Full Verification Suite

```bash
pytest -q tests/test_qt_fusion.py tests/test_serving_api.py qwen4-theta/tests/test_qwen4_theta.py
python tests/live_smoke_test.py --base-url http://localhost:8314
```

### 4. Load `Qwen4-Theta-1.5B-v2.1` Weights

```python
import torch
from qwen4_theta import Qwen4ThetaModel

model = Qwen4ThetaModel.from_pretrained("Droptops/Qwen4-Theta-1.5B-v2.1").to("cuda", dtype=torch.bfloat16).eval()
```

---

## Repository Layout

- `qt_fusion/` — **QT-Fusion v3** cross-family coding agent (`agent.py`, `config.py`, `providers.py`, `pie_verifier.py`, `sandbox.py`, `harbor_agent.py`, `openai_proxy.py`, `repo_indexer.py`, `cli.py`)
- `serving/` — OpenAI-compatible FastAPI engine (`server.py`, `engine.py`, `schemas.py`, `dashboard.html`, `launch_spark_server.sh`)
- `unified_router/` — `O(r^2 d)` Grassmann indexer, zero-leakage procedural vs. factual gate, `QT314UnifiedRouter`, and 8-benchmark evaluator
- `pillar3_pie_routing/` — Pre-registered PIE Tier 1 v1/v2 search pruning harnesses and Pillar 3B cone routing
- `qwen4-theta/` — `Qwen4-Theta 1.5B` model package, custom Triton DeltaNet + CUTLASS `grouped_mm` MoE kernels, Muon+AdamW DDP trainer, and 17-test suite
- `benchmarks/` — Downstream weight-space utility evaluation suite (`utility_bench_qwen4_theta.py`)
- `pillar1_benchmark/`, `pillar2_blindspots_range/` — 11-model head-to-head and Pillar 2 range-expansion evaluation scripts
- `tests/` — Unit and smoke tests (`test_qt_fusion.py` 28 tests, `test_serving_api.py`, `live_smoke_test.py`)
- `results/` — Verified JSON/CSV outputs, pre-registration SHA-256 digests, utility benchmark JSON, and full 89-task Harbor TB 2.1 archives (`results/harbor_tb21_full89/`)
- `AGENT_CARD.md` — Agent & benchmark card for **QT-Fusion v3**
- `MODEL_CARD.md` — Hugging Face model card for `Qwen4-Theta-1.5B-v2.1`
- `PAPER.md` — Full technical report & experimental write-up

## Citation

```bibtex
@misc{qt314_2026,
  title  = {QT 3.14: Unified Multi-LoRA Serving, Calibrated Cross-Family Pruning, Linear-Attention Weight Autoencoding, and PIE-Verified Multi-Model Coding Agents},
  author = {Droptops},
  year   = {2026},
  url    = {https://github.com/Droptops/qt314}
}
```
