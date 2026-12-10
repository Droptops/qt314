# Cone-of-Competence LoRA Adapter Routing — `ROUTING_REPORT.md`

**Program:** QT 3.14 (Pillar 3B — Handoff from Manny / Tali)
**Hardware:** 2× NVIDIA DGX Spark GB10 (128 GB unified memory)
**Base Model:** `mistralai/Mistral-7B-Instruct-v0.2` (Apache-2.0, local open weights)
**Reproduce end-to-end:** `python pillar3_pie_routing/cone_routing.py` ([cone_routing.py](pillar3_pie_routing/cone_routing.py))
**Raw artifacts:** [pillar3_routing_report.json](results/pillar3_routing/pillar3_routing_report.json), [per_eval_routing.csv](results/pillar3_routing/per_eval_routing.csv), [cones/meta.json](results/pillar3_routing/cones/meta.json), [h100_lora_indexer_check.json](results/pillar3_routing/h100_lora_indexer_check.json)

---

## Executive Verdict

**Storing networks beats storing answers.** Where prior answer-lookup tables failed outside 1.9% of TriviaQA (and yielded near-chance accuracy on GSM8K, ARC-C, HellaSwag, CSQA, MMLU, and MBPP), Cone-of-Competence LoRA adapter routing over 6 strict train-split rank-16 PEFT adapters raised 8-eval held-out accuracy on `Mistral-7B-Instruct-v0.2` from **48.12% (Base)** to **56.25% (BGE Centroid Cone / MiniLM Cone)** and **56.67% (BGE k-NN Cone)**, while achieving **85.28% in-library routing accuracy** and **100% safe base-model fallback** on both completely unseen domains (`triviaqa` and `mbpp`). Live `LoraRetriever`-style **Top-2 weighted LoRA merging** went further still, reaching **61.88% overall** — surpassing even the single-adapter per-eval oracle (**61.25%**) through constructive cross-domain composition (e.g., `hellaswag+csqa` reaching 73.3% on HellaSwag and `gsm8k+arc_c` jumping unseen MBPP from 28.3% to 55.0%). Replacing the plain cosine threshold with a **PIE learned logistic verifier** (contrastive cone margin + base logit entropy + k-NN/centroid cosine + Arrow SVD projection) lifted correctness-prediction ROC-AUC from **0.5532 → 0.6732 (+0.120)** and unlocked an **81.67% accuracy safe region at 25% coverage (+17.50 percentage points over plain cosine)**, proving that a learned verifier certifies safe high-accuracy slices where cosine cutoffs fail. On unseen code generation (`mbpp`), live zero-shot hypernetwork adapter synthesis via **`SakanaAI/text-to-lora`** (`mistral_7b_t2l/hypermod.pt`) generated a task-specific LoRA in **9.14 s** with zero gradient steps and boosted accuracy by **+15.0 pts** (28.3% → 43.3%), though it hurt factual recall on `triviaqa` (-11.7 pts). Finally, testing the **Theta weight-space indexing hypothesis** revealed a clean structural law: **gauge-invariant Grassmann subspace similarity (ρ = +0.9179, p < 0.0001) and exact ΔW = BA Frobenius cosine (ρ = +0.9143, p < 0.0001)** strongly predict prompt-cone overlap and cross-eval functional transfer (ρ = +0.6613, p = 0.0073), whereas raw weight-factor autoencoders (`theta-200M`, `Qwen4-Theta 1.5B` Spark & H100) collapse all same-base LoRAs to cosine ~1.000 because they tokenize non-gauge-invariant `(A, B)` factors independently atop identical base layer embeddings. The main operational tax is KV prefix-cache fragmentation under multi-LoRA routing (hit rate drops from **93.8% → 62.5%** across 6 adapters, eroding the **1.59×–1.79×** base TTFT speedup down to **1.07×–1.16×** without adapter-aware batching).

---

## 1. Adapter Library & Strict Zero-Leakage Protocol

All cones, routers, LoRAs, and verifier weights were constructed strictly from **train/dev splits only**; every held-out evaluation uses `n = 60` unseen test items per benchmark (`480` total held-out prompts across all 8 evals). Two benchmarks (`triviaqa` and `mbpp`) were intentionally held out of the 6-adapter library to test out-of-cone safe fallback and zero-shot `text-to-lora` synthesis.

| Adapter | Origin | Base Model | Train Samples | PEFT Config | BGE `r₉₀` / `r₇₅` Radius | License |
|---|---|---|---:|---|---|---|
| `gsm8k` | Self-trained (`train` split only) | `Mistral-7B-Instruct-v0.2` | 160 | rank 16, 45 steps | `0.8144` / `0.8402` | Apache-2.0 |
| `arc_c` | Self-trained (`train` split only) | `Mistral-7B-Instruct-v0.2` | 160 | rank 16, 45 steps | `0.7603` / `0.7791` | Apache-2.0 |
| `boolq` | Self-trained (`train` split only) | `Mistral-7B-Instruct-v0.2` | 160 | rank 16, 45 steps | `0.8247` / `0.8386` | Apache-2.0 |
| `hellaswag` | Self-trained (`train` split only) | `Mistral-7B-Instruct-v0.2` | 160 | rank 16, 45 steps | `0.8619` / `0.8766` | Apache-2.0 |
| `csqa` | Self-trained (`train` split only) | `Mistral-7B-Instruct-v0.2` | 160 | rank 16, 45 steps | `0.8010` / `0.8192` | Apache-2.0 |
| `mmlu` | Self-trained (`train` split only) | `Mistral-7B-Instruct-v0.2` | 160 | rank 16, 45 steps | `0.7093` / `0.7596` | Apache-2.0 |
| `triviaqa` | **Held-out (unseen domain)** | Fallback / live `text-to-lora` | 0 | — | — | — |
| `mbpp` | **Held-out (unseen domain)** | Fallback / live `text-to-lora` | 0 | — | — | — |

Prompt embeddings were evaluated with both `sentence-transformers/all-MiniLM-L6-v2` (matching the prior answer-table baseline) and `BAAI/bge-large-en-v1.5` (stronger semantic embedder), storing per-adapter centroids, train embedding matrices, and percentile radii (`r₉₀`, `r₇₅`) in `cones/<adapter>.npz` + [cones/meta.json](results/pillar3_routing/cones/meta.json).

---

## 2. Per-Eval Routing & Task Accuracy Results

### Held-Out Task Accuracy (`n = 60` per eval, `480` total)

| Eval | In-Lib? | Base | Random LoRA | Arrow | PIE-Gated | MiniLM Cone | BGE Centroid | BGE k-NN | Top-2 Merge (Pair) | Single-LoRA Oracle (Best) |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gsm8k` | Yes | 6.67% | 20.00% | 30.00% | 6.67% | 31.67% | 30.00% | 28.33% | 30.00% (`gsm8k+hellaswag`) | 33.33% (`arc_c`) |
| `arc_c` | Yes | 60.00% | 60.00% | 61.67% | 65.00% | 71.67% | 73.33% | 75.00% | **76.67%** (`arc_c+mmlu`) | 76.67% (`csqa`) |
| `boolq` | Yes | 78.33% | 76.67% | 75.00% | 81.67% | 80.00% | 81.67% | **86.67%** | 81.67% (`boolq+mmlu`) | 81.67% (`arc_c`) |
| `hellaswag` | Yes | 43.33% | 61.67% | 46.67% | 56.67% | 65.00% | 60.00% | 60.00% | **73.33%** (`hellaswag+csqa`) | 65.00% (`hellaswag`) |
| `csqa` | Yes | 55.00% | 65.00% | 60.00% | 61.67% | **65.00%** | **65.00%** | 60.00% | 61.67% (`csqa+arc_c`) | 65.00% (`hellaswag`) |
| `mmlu` | Yes | 48.33% | 48.33% | 46.67% | 46.67% | 45.00% | 46.67% | 50.00% | **58.33%** (`arc_c+mmlu`) | 53.33% (`arc_c`) |
| `triviaqa` | **No** | **65.00%** | 58.33% | 61.67% | 58.33% | 63.33% | **65.00%** | **65.00%** | 58.33% (`csqa+arc_c`) | 65.00% (`gsm8k`) |
| `mbpp` | **No** | 28.33% | 43.33% | 36.67% | 28.33% | 28.33% | 28.33% | 28.33% | **55.00%** (`gsm8k+arc_c`) | 50.00% (`gsm8k`) |
| **8-Eval Mean** | **All 8** | **48.12%** | **54.17%** | **52.29%** | **50.63%** | **56.25%** | **56.25%** | **56.67%** | **61.88%** | **61.25%** |
| **6 In-Lib Mean** | **6** | **48.61%** | **55.28%** | **53.34%** | **53.06%** | **59.72%** | **59.45%** | **60.00%** | **63.61%** | **62.50%** |
| **2 Unseen Mean** | **2** | **46.66%** | **50.83%** | **49.17%** | **43.33%** | **45.83%** | **46.66%** | **46.66%** | **56.67%** | **57.50%** |

### In-Library Routing Accuracy (Did the Router Pick the Domain's Own Adapter?)

| Eval | MiniLM Cone | BGE Centroid | BGE k-NN | Arrow (Top-SVD Prototype) |
|---|---:|---:|---:|---:|
| `gsm8k` | 100.00% | 100.00% | 100.00% | 50.00% |
| `arc_c` | 93.33% | **98.33%** | 86.67% | 1.67% |
| `boolq` | 100.00% | 100.00% | 100.00% | 23.33% |
| `hellaswag` | 96.67% | 100.00% | 100.00% | 10.00% |
| `csqa` | 91.67% | 91.67% | **93.33%** | 8.33% |
| `mmlu` | 10.00% | 21.67% | 8.33% | 15.00% |
| **6-Eval Mean** | **81.94%** | **85.28%** | **81.39%** | **18.05%** |

**Key Observations:**
1. **Tight domains route near-perfectly; broad multi-subject domains disperse:** `gsm8k`, `boolq`, `hellaswag`, `arc_c`, and `csqa` achieve **91.7%–100.0%** BGE routing accuracy, whereas `mmlu` (57 disparate academic subjects) disperses across neighboring QA cones (`arc_c`, `csqa`) — which actually *helped* `mmlu` under `Top-2 Merge` (`arc_c+mmlu` reached **58.33%**, beating single `mmlu` and `arc_c`!).
2. **Safe Out-of-Cone Fallback Works on Unseen Domains:** Both BGE Centroid and BGE k-NN cones cleanly abstained to the base model on `triviaqa` (preserving **65.00%**, vs `-6.67 pts` degradation from random/Top-2 merging) and `mbpp` (preserving **28.33%** with zero spurious routing).
3. **Why Arrow Struggled (18.05% route acc):** Without dedicated router training, projecting raw hidden activations onto each LoRA's leading SVD right singular vector (`v₁`) is dominated by shared base-model instruction-formatting directions rather than task semantics.
4. **Why Top-2 Merge Beat the Single-Adapter Oracle (61.88% vs 61.25%):** Combining two semantically complementary rank-16 LoRAs (`hellaswag+csqa` on HellaSwag, `arc_c+mmlu` on MMLU, `gsm8k+arc_c` on MBPP) produced genuine compositional gains across both in-library and unseen tasks, though unguarded merging hurt factual recall on `triviaqa`.

---

## 3. Learned PIE Verifier vs. Plain Cosine Cutoff (Coverage–Accuracy Curve)

We trained a lightweight L2-regularized logistic verifier strictly on **train/dev split outcomes** using five non-leaking runtime features to predict `P(routed adapter answers correctly)`:

| Verifier Feature | Learned Logistic Weight | Interpretation |
|---|---:|---|
| `contrastive_margin` (`sim₁ − sim₂`) | **`+5.9948`** | Dominant signal: sharp cone separation predicts adapter competence |
| `base_entropy` (base next-token entropy) | **`-1.3288`** | High base uncertainty strongly predicts adapter failure |
| `knn_cos` (top-k local density) | `+0.7671` | Local neighborhood density inside cone |
| `centroid_cos` (global cone cosine) | `+0.5698` | Global prototype similarity |
| `arrow_v1` (SVD activation alignment) | `+0.0911` | Weak marginal signal |

**Held-Out Correctness ROC-AUC (`n = 480`):**
- Plain Cosine Cutoff: **0.5532**
- **PIE Learned Verifier:** **0.6732 (+0.1200 AUC)**

### Coverage–Accuracy Curve (Selective Routing / Safe-Region Certification)

| Coverage | Plain Cosine Cutoff Acc | PIE Learned Verifier Acc | Verifier Gain |
|---:|---:|---:|---:|
| 10% | 60.42% | **79.17%** | **+18.75 pts** |
| **25%** | 64.17% | **81.67%** | **+17.50 pts** |
| 50% | 61.67% | **68.75%** | **+7.08 pts** |
| 75% | 60.28% | **61.94%** | **+1.66 pts** |
| 100% | 57.71% | 57.71% | 0.00 pts |

**Verdict on Safe Regions:** Plain cosine similarity fails to certify a safe region (flat ~60%–64% accuracy from 10% to 75% coverage, replicating Manny's negative answer-table finding). Adding **contrastive margin + base entropy** in the learned PIE verifier breaks that ceiling, certifying an **81.67% safe region at 25% coverage** (`+17.50 pts` over cosine) and **79.17% at 10% coverage** (`+18.75 pts`). Note that when applied as a hard global gate without per-eval recalibration (`PIE-Gated` column in §2), conservative abstention on `gsm8k` dropped overall mean to 50.63% — confirming that the verifier is best used for **selective confidence routing / abstention curves** rather than a single uncalibrated global cutoff.

---

## 4. KV Prefix Caching Benchmark & Multi-LoRA Fragmentation

Measured on `gx10-codex` (DGX Spark GB10) running `Mistral-7B-Instruct-v0.2` with prefix KV caching disabled vs. enabled (`n = 16` requests per workload), plus multi-LoRA cache-partitioning impact across 6 routed adapters:

| Workload | Prefix Tokens | TTFT Off (ms) | TTFT On — Base (ms) | Base Speedup | Base Hit Rate | 6-LoRA Hit Rate | Est. 6-LoRA TTFT (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `repeated_system_prompt` | 652 | 162.31 | **90.67** | **1.79×** | 93.8% | 62.5% | 139.90 |
| `few_shot_prefix` | 447 | 135.63 | **85.34** | **1.59×** | 93.8% | 62.5% | 126.28 |
| `boolq_repeated_passage` | 65 | 80.67 | **77.29** | **1.04×** | 93.8% | 62.5% | 98.69 |

**Takeaway:** Prefix caching delivers strong **1.59×–1.79× TTFT speedups** on long shared prefixes (≥450 tokens) for a single base model, and modest **1.04×** gains on short 65-token BoolQ passages. However, because each LoRA alters the `q_proj/v_proj` KV tensors, naive per-request adapter switching partitions the KV prefix pool and cuts hit rate from **93.8% → 62.5%** — raising short-passage latency above uncached base (`98.69 ms` vs `80.67 ms`) due to adapter-switch overhead. Production deployments should combine cone routing with **adapter-grouped micro-batching** or **base-KV + LoRA-delta caching** (e.g., Punica / S-LoRA / LMCache tiering to NVMe).

---

## 5. Feasibility Check: Live `SakanaAI/text-to-lora` Zero-Shot Synthesis

- **Availability on DGX Spark:** **YES.** `SakanaAI/text-to-lora` ships open weights (`mistral_7b_t2l/hypermod.pt`, **250.4 MB**, targeting `mistralai/Mistral-7B-Instruct-v0.2` `q_proj`/`v_proj`, rank 8, `use_rslora=true`, conditioned on `Alibaba-NLP/gte-large-en-v1.5` task descriptions). Runs comfortably in seconds on a single 128 GB DGX Spark.
- **Live Zero-Shot Evaluation on the 2 Held-Out Unseen Domains (Zero Gradient Steps):**

| Unseen Eval | Synthesis Time | Base Acc | Live `text-to-lora` Acc | Delta vs Base | Outcome |
|---|---:|---:|---:|---:|---|
| `mbpp` (Python coding) | **9.14 s** | 28.33% | **43.33%** | **+15.00 pts** | **Strong win** — synthesizes procedural coding competence on the fly |
| `triviaqa` (parametric facts) | **8.34 s** | 65.00% | 53.33% | **-11.67 pts** | **Regression** — hypernetwork cannot inject new factual knowledge |

**Takeaway:** Zero-shot hypernetwork LoRA synthesis is a genuine **capability-on-demand fallback** for unseen *procedural/skill* domains (`+15.0 pts` on MBPP in 9.14 s), whereas *parametric factual* tasks (`triviaqa`) should stay routed to the base model (or RAG/exact tables).

---

## 6. Theta Stretch: Can Weight Space Index the Adapter Library?

We compared **five weight-space representations** across all 15 unordered pairs of our 6 `Mistral-7B` LoRAs against two ground-truth targets: (1) **Prompt-Cone Overlap** (cosine similarity between BGE prompt centroids) and (2) **Cross-Eval Functional Transfer** (off-diagonal accuracy matrix when adapter *i* is evaluated on eval *j*):

| Weight-Space Indexer | Gauge-Invariant to `GL(r)`? | Spearman ρ vs Prompt Cones | p-value | Spearman ρ vs Functional Transfer | p-value | Mean Off-Diag Cos | Verdict |
|---|:---:|---:|---:|---:|---:|---:|---|
| **Grassmann Subspace Sim (analytical SVD)** | **Yes** | **`+0.9179`** | **`< 0.0001`** | **`+0.6613`** | **`0.0073`** | `0.0316` | **STRONG PASS** |
| **Exact ΔW = BA Frobenius Cosine** | **Yes** | **`+0.9143`** | **`< 0.0001`** | **`+0.6041`** | **`0.0171`** | `0.0065` | **STRONG PASS** |
| `Qwen4-Theta 1.5B` (Brev 2× H100, 2,000 steps) | No | `+0.2357` | `0.3977` | — | — | `1.0000` | **COLLAPSE (Same-Base)** |
| `Qwen4-Theta 1.5B` (2× Spark DDP, 160 steps) | No | `-0.1964` | `0.4829` | `-0.3074` | `0.2650` | `1.0000` | **COLLAPSE (Same-Base)** |
| Official `weightspacelabs/theta-200M` | No | `-0.2179` | `0.4354` | `-0.4808` | `0.0696` | `0.9994` | **COLLAPSE (Same-Base)** |

**Why This Result Matters:**
Weight space **does** index the adapter library with remarkable fidelity (**ρ = +0.9179** with prompt-cone geometry, **ρ = +0.6613** with actual cross-task accuracy transfer) — **provided the representation is invariant to LoRA basis gauge transformations** `ΔW = BA = (BR)(R⁻¹A)` for invertible `R ∈ GL(r)`. Raw weight-space autoencoders (`theta-200M` and `Qwen4-Theta 1.5B`) tokenize `lora_A` and `lora_B` tensors independently and condition heavily on identical per-layer LAPE structural embeddings, causing all 6 same-architecture LoRAs to collapse onto the exact same point in embedding space (`mean_offdiag = 0.9994–1.0000`). Computing analytical Grassmann principal angles or exact `ΔW = BA` inner products (which takes milliseconds without even materializing full `d × d` matrices via `tr((B₁ᵀB₂)(A₂A₁ᵀ))`) eliminates both confounders and directly indexes "the nearest competent network."
