# QT 3.14: Unified Multi-LoRA Serving, State-Level Calibrated Tree Pruning, Linear-Attention Weight Autoencoding, and Cross-Family PIE Coding Agents

**Author:** Droptops Research  
**Date:** December 2026  
**Code:** [github.com/Droptops/qt314](https://github.com/Droptops/qt314)  
**Weights:** [huggingface.co/Droptops/Qwen4-Theta-1.5B-v2.1](https://huggingface.co/Droptops/Qwen4-Theta-1.5B-v2.1)  
**Agent Card:** [AGENT_CARD.md](AGENT_CARD.md)  
**License:** Apache-2.0

---

## Abstract

Serving specialized low-rank adapters (LoRAs), verifying autonomous coding agents, and indexing checkpoints in parameter space are typically built as disconnected engineering stacks. We present **QT 3.14 (v3.0)**, an end-to-end research, serving, and agentic systems stack evaluated under strict zero-leakage protocols and pre-registered falsification criteria across four tightly linked contributions:

1. **State-Level Calibrated Cross-Family Pruning (PIE v2).** We identify why naive branch-level confidence thresholds suffer catastrophic search collapse (`f_fatal = 1.000`, `0/30` solved) under high dead-branch base rates (`92.75%`), and introduce **state-level fatal-kill calibration** (`k_floor = 2` surviving siblings per state, dev-calibrated state-level fatal-kill bound `τ_fatal`). On Game of 24 (`n = 30`, SHA-256 pre-registered), `Qwen3-8B` guided by a Platt-calibrated `Mistral-7B-Instruct-v0.2` pruner (`ECE = 0.0391`, `22.9×` better than self-judge `0.8954`) raises solve rate **above unpruned search** (`10.00% → 16.67%`, `+6.67 pts`) while reducing token consumption by **`54.44%`** (`3.66×` tokens per solve, `2.54×` wall-clock speedup), passing all three pre-registered gates (`H1 / H2 / H3`). On Mini-Crosswords (`n = 12`), the pruner attains `ranking_auc_dead = 0.9782` and improves row accuracy `3.5×` (`3.33% → 11.67%`).
2. **Unified Weight-Space Multi-LoRA Serving Router.** We combine prompt-space BGE task cones, exact **$O(r^2 d)$ Grassmann subspace geometry** (`ρ = +0.9179` with task cones in `< 15 ms` without forming dense `ΔW`), an out-of-cone procedural-vs-factual gate, on-demand **`SakanaAI/text-to-lora`** hot-insertion, PIE selective authority tiers, and **adapter-grouped KV prefix caching** in a single OpenAI-compatible serving engine. Across `480` held-out prompts spanning `8` benchmarks (`6` in-library + `2` completely unseen OOD), accuracy rises from **`48.12% → 59.79%` (`+11.67 pts`, zero regressions)**: unseen factual `triviaqa` routes `60/60` to base fallback (`0.0 pts` harm, `0.058 ms`), unseen procedural `mbpp` hot-synthesizes a single adapter (`7.88 s`) and serves `59` cache hits (`0.069 ms`, `28.33% → 45.00%`), PIE confidence tiers stratify accuracy cleanly (`82.61% > 59.73% > 44.93%`), and adapter-grouped KV caching accelerates time-to-first-token (TTFT) by **`2.20×`** over interleaved multi-LoRA serving (`142.21 ms` vs `313.45 ms`, `75.0%` hit rate).
3. **Linear-Attention Sparse-MoE Weight Autoencoding (`Qwen4-Theta 1.5B` v2.1).** We build a `1.52B`-parameter (`462.5M` active, `30.3%` active) weight-space variational autoencoder combining 18 alternating bidirectional Gated DeltaNet linear-attention layers, 6 bidirectional block-sparse full-attention layers, 4-stream low-rank Hyper-Connections (`hc_count=4, hc_lowrank=128`), and 36-expert (`top-6` active + shared) Sparse MoE. Kernel optimizations deliver **`2.49×`** faster GB10 training, **`1.90×`** faster H100 inference (`42.63 ms/win` steady-state), and `-19.62 GB` peak VRAM. Trained for `6,000` cumulative H100 steps (cloud GPU spend `$63.07`), `v2.1` achieves `10/10` monotonic held-out 4-zoo reconstruction gains (`raw R² +0.3427`, `ref20 R² +0.3608`, `gpt2 +156%` relative raw `R²`), aligns global 64-model weight geometry at `ρ = +0.7976` with official `theta-200M`, achieves **`AUC = 1.0000`** on `ResNet18 → ViT-S` shift detection, and reaches **`0.9714` AUC / `90.0%` 1-NN** backbone fingerprinting, **`66.67%` R@1 / `0.7207` MRR** `vit-cifar10` lineage retrieval (beating official `theta-200M` and `theta-1B`), and **`ρ = 0.9671`** epoch regression on a downstream weight-space utility suite.
4. **Cross-Family PIE-Verified Multi-Model Coding Agent (`QT-Fusion v3`).** Extending cross-family calibrated verification from tree search to autonomous terminal/SWE execution, we pair an upfront **`claude-opus-5-5`** Architect & 2-turn Rescue escalation layer with a low-cost **`gemini-4-neon`** Executor (`70.5%` of execution turns), an OpenAI **`gpt-6.2-sol`** (`/v1/responses`) third-family failover, and a two-stage **Cross-Family PIE Terminal Verifier** (`gemini-decision-1` fast-path + `gpt-6-luna` deep auditor). Evaluated on **all `89/89` Official Pinned Terminal-Bench 2.1 tasks** rebuilt natively for `linux/arm64` (`0` x86-incompatible) under Harbor, strict single-pass `pass@1` (zero retries) reaches **`78 / 89` (`87.64%`)** with **`0` timeouts** (**`78 / 87` = `89.66%`** excluding `2` upstream provider cyber-policy blocks) at **`$0.2422`** median / **`$0.3515`** mean cost per task (`+33.3` to `+50.0 pp` over the controlled `2/6 = 33.3%` single-model `gemini-4-neon` baseline on the same 6 tasks), **`82 / 89` (`92.13%`)** two-run `pass@2`, and **`6 / 6` (`100.0%`) PIE rejection precision** with **`0` false rejections** across `190` verdicts (`0.30%` of clean v3 spend).

Equally important, we report three **honest negative findings** and five **real systems bugs** caught during evaluation: (i) analytical Grassmann geometry (`ρ = +0.9179`) still decisively beats strided-8 neural LoRA indexing (`+0.350`–`+0.468`), so production serving keeps exact Grassmann; (ii) global weight sign-flip augmentation (`--weight-aug`) improved reconstruction `R²` and family AUC (`1.0000`) while compressing within-`ViT-S` variance (`swap_spearman_rho: +0.7991 → -0.0626`), and `6k`-step CIFAR-10 midpoint reconstruction remains functional-accuracy-limited (`10.26%`); and (iii) on Official TB 2.1, `2` security tasks remain gated by upstream provider cybersecurity filters and `5` tasks represent persistent frontier capability gaps (`install-windows-3.11`, `make-doom-for-mips`, `make-mips-interpreter`, `pytorch-model-cli`, `video-processing`).

---

## 1. Introduction

Modern LLM deployments increasingly operate as **multi-adapter, multi-budget inference systems** rather than monolithic static checkpoints. Three recurring bottlenecks limit reliability and efficiency in practice:

- **Search collapse in test-time pruning.** Self-judging language models are famously overconfident (`ECE ≈ 0.90`), wasting tokens on dead reasoning branches. Yet replacing self-judging with a well-calibrated verifier is still insufficient if branch pruning uses a naive fixed threshold when the base rate of dead branches exceeds `90%`: every sibling at a valid search state gets killed simultaneously.
- **Routing brittleness and KV cache thrashing under multi-LoRA serving.** Prompt-only adapter routers cannot assess compatibility between unseen adapters or prevent parametric factual degradation when an out-of-domain (OOD) prompt falls near an adapter boundary. Meanwhile, naive interleaved multi-LoRA scheduling thrashes shared system-prompt KV caches (`0%` hit rate), inflating TTFT above uncached base inference.
- **Scalability limits of dense weight autoencoders.** Analyzing or indexing checkpoints in parameter space (e.g., `Theta-200M`/`Theta-1B`) relies on dense quadratic attention over long weight-token sequences. Extending weight autoencoders to linear-attention hybrid sparse-MoE backbones (`Qwen4-Theta 1.5B`) raises open questions around kernel speed, LoRA `GL(r)` gauge invariance, and whether neural weight encoders outperform exact analytical low-rank geometry.
- **Cost, silence, and verification failures in single-family coding agents.** Running a frontier reasoning model on every bash step of a multi-turn CLI benchmark is expensive (`$1–$3+/task`), while running a single cheap model suffers planning errors, silent empty-turn refusal loops, and unverified premature completion. Combining asymmetric multi-family delegation with an independent low-cost PIE completion verifier tests whether cross-family calibration generalizes from toy tree search to real Dockerized engineering tasks.

QT 3.14 addresses all four questions inside one reproducible, falsification-first framework. Every benchmark in this paper obeys strict train/dev/test isolation, zero test-set tuning, and explicit pre-registered or head-to-head acceptance gates.

---

## 2. Method

### 2.1 Track 1 — PIE v2: State-Level Fatal-Kill Calibration

Consider a tree-search explorer $E$ (`Qwen3-8B`) expanding search state $s$ into candidate child branches $\{c_1, \dots, c_m\}$. A cross-family pruner $P$ (`Mistral-7B-Instruct-v0.2`) scores each candidate's uncalibrated log-odds $z(s, c_i)$ of being a dead branch, mapped to a calibrated probability via Platt scaling fitted strictly on dev traces:

$$p_{\text{dead}}(s, c_i) = \sigma\!\left(\frac{z(s, c_i)}{T} + b\right)$$

#### Failure Mode of Branch-Level Thresholding (`C1_v1`)
When the empirical dead-branch rate is high (e.g., `92.75%` in Game of 24), even an accurately calibrated pruner assigns $p_{\text{dead}}(s, c_i) \ge 0.40$ to almost every branch, including rare winning paths. Pruning every branch above a fixed scalar threshold $\tau$ causes **state-level extinction**: all $m$ children of a solvable state are pruned simultaneously, yielding $f_{\text{fatal}} = 1.000$ and zero solves.

#### State-Level Survival Floor & Calibrated Extinction Bound (`C2` and `C3`)
We replace branch-level thresholding with **state-level fatal-kill control**:
1. **Per-state survival floor (`C2_state_floor`):** For every search state $s$, sort candidates by ascending $p_{\text{dead}}(s, c_i)$. Always retain at least $k_{\text{floor}} = 2$ lowest-risk siblings unless the *minimum* risk across the entire state exceeds a dev-calibrated state-level extinction threshold $\tau_{\text{fatal}}$, where $\tau_{\text{fatal}}$ is chosen on dev splits so that the empirical fraction of solvable states extinguished is bounded ($f_{\text{fatal}}^{\text{dev}} \le \alpha$). Remaining siblings beyond $k_{\text{floor}}$ are pruned whenever $p_{\text{dead}}(s, c_i) \ge \tau_{\text{branch}}$.
2. **Adaptive beam narrowing (`C3_adaptive_beam`):** Dynamically shrinks the beam budget at deeper steps when the top surviving sibling's calibrated risk stays low, harvesting additional token savings without increasing $f_{\text{fatal}}$.

Pre-registration parameters (`T = 10.0`, `b = 3.0695`, `τ_fatal = 0.96156`, `k_floor = 2`) and pass/kill predicates (`H1`: calibration ECE, `H2`: state-level fatal-kill & solve parity/gain vs unpruned, `H3`: token efficiency) were SHA-256 hashed (`3603de32ead32b8e295b6e806094992888f308c1ee93aa17798755d41cc69566`) prior to evaluating any test puzzle.

---

### 2.2 Track 2 — QT 3.14 Unified Multi-LoRA Serving Router

The serving router unifies five stages behind an OpenAI-compatible `/v1/chat/completions` API:

#### Stage 1: Exact $O(r^2 d)$ Grassmann & `ΔW` Weight-Space Index
For any rank-$r$ LoRA adapter $\Delta W_\ell = \frac{\alpha}{r} B_\ell A_\ell$ ($B_\ell \in \mathbb{R}^{d_{\text{out}} \times r}$, $A_\ell \in \mathbb{R}^{r \times d_{\text{in}}}$) at layer $\ell$, forming the dense matrix $\Delta W_\ell$ costs $O(r d_{\text{out}} d_{\text{in}})$. Instead, we compute exact thin QR factorizations $B_\ell = Q_{B,\ell} R_{B,\ell}$ and $A_\ell^\top = Q_{A,\ell} R_{A,\ell}$ in $O(r^2 (d_{\text{out}} + d_{\text{in}}))$ time. Both the **principal-angle Grassmann similarity** and the **exact Frobenius inner product** between adapters $i$ and $j$ reduce to tiny $r \times r$ matrices:

$$S_{\text{Grassmann}}(i, j) = \frac{1}{L} \sum_{\ell=1}^{L} \frac{1}{2r}\left(\|Q_{B,\ell}^{(i)\top} Q_{B,\ell}^{(j)}\|_F^2 + \|Q_{A,\ell}^{(i)\top} Q_{A,\ell}^{(j)}\|_F^2\right)$$

$$\langle \Delta W_\ell^{(i)}, \Delta W_\ell^{(j)} \rangle_F = \operatorname{tr}\!\left((B_\ell^{(i)\top} B_\ell^{(j)}) (A_\ell^{(j)} A_\ell^{(i)\top})\right)$$

For Mistral-7B (`64` LoRA matrices, `r = 16`), exact indexing takes **`< 15 ms`** per adapter, inspects **`100%`** of all parameters, and is **provably invariant** to arbitrary invertible gauge transforms $(B G, G^{-1} A)$ for $G \in GL(r)$.

#### Stage 2: Prompt-Space Task Cones + Grassmann-Modulated Top-2 Merging
Each in-library adapter $k$ owns a dev-fitted spherical cone $(\mu_k, \tau_k)$ in `BAAI/bge-large-en-v1.5` embedding space. Incoming prompt embedding $x$ enters one of four paths:
- **`CONE_SINGLE`:** Inside cone $k^*$ with comfortable margin over the runner-up $k_2$.
- **`CONE_TOP2_MERGE`:** Near the boundary between $k_1$ and $k_2$; linear merge weights $(w_1, w_2)$ are modulated by the precomputed Grassmann compatibility $S_{\text{Grassmann}}(k_1, k_2)$ to avoid destructive interference between orthogonal subspaces.
- **`BASE_FACTUAL_FALLBACK`:** Out-of-cone prompt classified as parametric/factual by a dev-fitted lightweight procedural-vs-factual logistic gate (`0.058 ms`), protecting world-knowledge recall from adapter distortion.
- **`T2L_SYNTHESIZED_HOT_INSERT` / `T2L_CACHE_HIT`:** Out-of-cone prompt classified as procedural/skill-based. If a previously forged adapter matches in semantic cache (`0.069 ms`), reuse it immediately; otherwise synthesize a fresh LoRA on the fly using `SakanaAI/text-to-lora`, compute its exact Grassmann signature, register its cone, and hot-load it directly into the live `PeftModel`.

#### Stage 3: Adapter-Keyed GPU KV Prefix Cache & PIE Selective Tiers
Because a LoRA modifies every layer's key/value projections, prefix KV tensors depend on `(adapter_id, system_prompt_hash)`. Our serving engine maintains an LRU GPU `DynamicCache` keyed by `(active_adapter_key, prefix_sha256)` and groups batched multi-adapter requests by adapter key to avoid cache thrashing. At generation time, a dev-fitted PIE logistic verifier combines router cone margin, Grassmann compatibility, and first-token logit entropy to tag every response as `HIGH_CONF_SERVE`, `STANDARD_SERVE`, or `ABSTAIN_OR_ESCALATE`.

---

### 2.3 Track 3 — `Qwen4-Theta 1.5B` v2.1 Architecture & Kernel Stack

`Qwen4-Theta 1.5B` adapts the `Theta` weight-autoencoder paradigm (tokenizing raw model checkpoints into fixed-size 256-float weight slices with 512-dim LAPE layer positional encodings) onto a modern hybrid linear-attention sparse-MoE backbone (`1,524.2M` total, `462.52M` active per token, `30.3%` active):

- **Hybrid 3:1 Depth Schedule (`24` layers: `12` encoder + `12` decoder, `d_model = 1280`):** `18` alternating **Bidirectional Gated DeltaNet** linear-attention layers (`WY` 2×2 Block Schur inverse, chunk size `64`, custom DV-tiled Triton kernels, `10` key / `20` value heads of dim `64`) interleaved every 4th layer with `6` **Bidirectional Block-Sparse Full-Attention** layers (`10` Q / `2` KV heads of dim `128`, `partial_rotary_factor = 0.25`, `indexer_budget = 2048`).
- **Low-Rank Hyper-Connections:** `4`-stream residual routing (`hc_count = 4`, `hc_lowrank = 128`) in BF16 matmul with BF16 AdaLN decoder conditioning.
- **Fine-Grained Sparse MoE:** `36` routed experts (`top-6` active) + `1` shared expert (`moe_intermediate_size = 384`), accelerated via zero-sync CUTLASS `torch._grouped_mm` dispatch with zero Python expert loops.
- **Weight-Space Objectives & LoRA Canonicalization:** Standardized per-token MSE + auxiliary load-balancing loss, co-trained with `GL(r)` SVD-canonicalized procedural rank-16 LoRAs (`512..4096`-dim) and non-cancelling second-order pooling (`delta_energy`, `delta_gram`, `delta_hybrid`) to overcome zero-mean sign cancellation (`mean_t(ΔZ_t)` collapse).
- **Optimizer:** Hybrid **Muon** (Newton–Schulz orthogonalized updates on 2D hidden weights) + **AdamW** on embeddings/norms/projections, strictly maintaining **FP32 master weights** under BF16 autocast.

---

### 2.4 Track 4 — QT-Fusion v3: Asymmetric Three-Family Coding Harness & PIE Terminal Verification

QT-Fusion v3 (`qt_fusion/`) applies cross-family calibration and asymmetric model routing to autonomous shell/code agents running inside Docker sandboxes (Harbor / LocalSandbox):

1. **Asymmetric Architect + Executor Split:** At turn 0, **`claude-opus-5-5`** acts as a single-call **Architect** (`8.2%` of total spend) producing a structured execution plan, file hypotheses, and verification checklist. Routine multi-step shell, edit, and test turns execute on fast, inexpensive **`gemini-4-neon`** (`max_tokens = 16,384`, handling `70.5%` of turns in the full-89 run).
2. **Empty-Response-Aware 3-Family Failover & Sustained `architect_rescue`:** Whenever the primary Executor throws a provider error, returns an empty refusal/thought-only turn, or stalls for `3+` consecutive failing/no-op turns, QT-Fusion escalates across model families — first to **`claude-opus-5-5`** for a sustained `2`-turn `architect_rescue` window (`escalation_turns = 2`) and then to OpenAI **`gpt-6.2-sol`** via native `/v1/responses` (`_chat_openai_responses()`) when both Gemini and Anthropic refuse. Consecutive empty/refusal turns are capped (`max_consecutive_empty_turns = 3`) to prevent runaway token burn.
3. **Two-Stage Cross-Family PIE Terminal Verifier (`qt_fusion/pie_verifier.py`):** Before accepting a candidate completion, a fast calibrated decision model (**`gemini-decision-1`**, `$0.0008/call`) inspects the task prompt, git/file artifacts, and final command evidence. Whenever calibrated confidence falls below the decision band (`p < 0.72` or zero independent evidence), PIE escalates to a third-family deep auditor (**`gpt-6-luna`**) that returns specific actionable defects and forces the Executor to keep working instead of terminating prematurely.
4. **Cooperative Wall-Clock Deadlines & Byte-Exact File I/O:** A cooperative `780s` deadline inside `QTFusionAgent.run()` triggers a forced final verification/synthesis pass before Harbor's `900s` hard kill, eliminating abrupt timeouts while preserving 100% of partial token/cost telemetry on cancellation. `BaseSandbox.write_file()` writes wrapped base64 streams via `printf '%s' ... | base64 -d > <path>` (and `: > <path>` for empty files) to guarantee byte-exact fidelity.

---

## 3. Experimental Results

### 3.1 Track 1 — PIE Tier 1 v2 (`H1 / H2 / H3` Triple Pass)

Evaluated on `30` held-out Game of 24 puzzles and `12` held-out Mini-Crosswords (`4,918` total logged decisions). All thresholds were frozen before test execution.

| Condition (Game of 24, `n=30`) | Solved | Solve Rate | Total Tokens | Tok / Solve | Token Δ vs `U` | Wall s / Puzzle | `f_fatal` (State) | Pruner `ECE` | Verdict (`H1/H2/H3`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A` (Direct 1-shot) | `6 / 30` | `20.00%` | `508` | `84.7` | — | `1.53 s` | — | — | Baseline |
| `U` (Unpruned Tree) | `3 / 30` | `10.00%` | `15,067` | `5,022.3` | `0.00%` | `52.87 s` | `0.0000` | — | Reference |
| `B` (Self-Judge) | `3 / 30` | `10.00%` | `21,415` | `7,138.3` | `+42.13%` | `51.89 s` | `0.0000` | `0.8954` | Control |
| `C1_v1` (Fixed `τ=0.40`) | `0 / 30` | `0.00%` | `1,353` | `∞` | `-91.02%` | `4.14 s` | `1.0000` | `0.0391` | `PASS / KILLED / PASS` |
| **`C2_state_floor` (`k=2`)** | **`5 / 30`** | **`16.67%`** | **`6,899`** | **`1,379.8`** (`3.64×`) | **`-54.20%`** | **`20.98 s`** (`2.52×`) | **`0.1429`** | **`0.0391`** | **`PASS / PASS / PASS`** |
| **`C3_adaptive_beam`** | **`5 / 30`** | **`16.67%`** | **`6,863`** | **`1,372.6`** (`3.66×`) | **`-54.44%`** | **`20.83 s`** (`2.54×`) | **`0.1429`** | **`0.0391`** | **`PASS / PASS / PASS`** |

- **Shadow Diagnostics (`1,103` Game-of-24 decisions):** Cross-family pruner achieves `ranking_auc_dead = 0.6678` (vs self-judge `0.5452`), `ECE = 0.0391` (`22.9×` improvement over `0.8954`), and net expected saving `S = +30.89` tokens/decision (`-20.93` for self-judge).
- **Mini-Crosswords (`n = 12`, `152` shadow decisions):** Cross-family pruner achieves **`ranking_auc_dead = 0.9782`** and `ECE = 0.0783` (vs self-judge `0.9671`, AUC `0.5000`); mean row accuracy rises **`3.5×`** from `3.33%` (`U`) to **`11.67%`** (`C2`) while reducing wall time (`16.56 s → 14.19 s`), whereas self-judge collapses to `0.00%`.

---

### 3.2 Track 2 — Unified Serving Router (480 Prompts / 8 Benchmarks)

Base model: `mistralai/Mistral-7B-Instruct-v0.2` (`bf16`) with `6` rank-16 in-library LoRAs and `2` completely unseen OOD benchmarks.

| Benchmark | In-Library? | `n` | Base Acc | **Unified Router Acc** | Δ vs Base | Dominant Route Mode | Median Route Time |
|---|:-:|---:|---:|---:|---:|---|---:|
| `gsm8k` | Yes | 60 | `6.67%` | **`30.00%`** | **`+23.33 pts`** | `CONE_SINGLE` (`55/60`) | `0.319 ms` |
| `arc_c` | Yes | 60 | `60.00%` | **`76.67%`** | **`+16.67 pts`** | `CONE_TOP2_MERGE` (`51/60`) | `0.301 ms` |
| `boolq` | Yes | 60 | `78.33%` | **`81.67%`** | **`+3.33 pts`** | `CONE_SINGLE` (`42/60`) | `0.299 ms` |
| `hellaswag` | Yes | 60 | `43.33%` | **`60.00%`** | **`+16.67 pts`** | `CONE_SINGLE` (`41/60`) | `0.306 ms` |
| `csqa` | Yes | 60 | `55.00%` | **`70.00%`** | **`+15.00 pts`** | `CONE_TOP2_MERGE` (`39/60`) | `0.305 ms` |
| `mmlu` | Yes | 60 | `48.33%` | **`50.00%`** | **`+1.67 pts`** | `BASE_FACTUAL_FALLBACK` (`33/60`) | `0.066 ms` |
| `triviaqa` | **No (OOD Factual)** | 60 | `65.00%` | **`65.00%`** | **`0.00 pts`** | `BASE_FACTUAL_FALLBACK` (`60/60`) | `0.058 ms` |
| `mbpp` | **No (OOD Procedural)** | 60 | `28.33%` | **`45.00%`** | **`+16.67 pts`** | `T2L_SYNTH` (`1`) + `T2L_CACHE_HIT` (`59`) | `0.069 ms` (`7.88s` 1st) |
| **In-Library Mean (6)** | Yes | 360 | `48.61%` | **`61.39%`** | **`+12.78 pts`** | — | — |
| **Unseen OOD Mean (2)** | No | 120 | `46.67%` | **`55.00%`** | **`+8.33 pts`** | `100%` gate precision | — |
| **Overall Mean (8)** | All | **480** | **`48.12%`** | **`59.79%`** | **`+11.67 pts`** | **0 regressions** | **`< 0.32 ms`** |

- **PIE Selective Serving Tiers (`AUC = 0.6508`, dev-fitted `τ_high = 0.6907`, `τ_abstain = 0.5042`):** `HIGH_CONF_SERVE` = **`82.61%`** (`9.58%` coverage), `STANDARD_SERVE` = **`59.73%`** (`76.04%` coverage), `ABSTAIN_OR_ESCALATE` = **`44.93%`** (`14.37%` coverage); accuracy at `50%` coverage reaches **`73.75%`** (`+13.96 pts`).
- **Real GPU Adapter-Grouped KV Prefix Cache (`24` mixed requests across `6` LoRAs, `777`-token shared prefix):** Naive interleaved 6-LoRA serving suffers `0.0%` hit rate (`313.45 ms` TTFT, worse than `201.58 ms` uncached base). QT 3.14 adapter-grouped scheduling achieves **`75.0%` hit rate** and **`142.21 ms` TTFT** — **`2.20×` faster** than interleaved multi-LoRA and **`1.42×` faster** than uncached base (approaching the single-model `87.42 ms` cached-base upper bound).

---

### 3.3 Track 3 — `Qwen4-Theta 1.5B` v2.1 Kernels, Scaling & Weight-Space Geometry

#### Kernel Efficiency Gains (`17/17` Unit Tests Passing)

| Workload (`1.52B` total / `462.5M` active) | v1 Baseline | **v2.1 Upgraded** | Speedup / Savings |
|---|---:|---:|---:|
| DGX Spark GB10 Training (`bs=2, T=2048`) | `5,837.1 ms` (`702 tok/s`) | **`2,344.5 ms` (`1,747 tok/s`)** | **`2.49×` faster** |
| DGX Spark GB10 Inference (11-model steady) | `366.34 ms/win` | **`311.61 ms/win`** | **`1.18×`–`1.28×` faster** |
| DGX Spark GB10 Peak VRAM (11-model eval) | `52.64 GB` | **`45.65 GB`** | **`-6.99 GB`** |
| H100 NVL 96 GB Inference (overall / steady) | `89.38 / 63.00 ms/win` | **`47.06 / 42.63 ms/win`** | **`1.90×` / `1.48×` faster** |
| H100 NVL 96 GB Peak VRAM (16-model eval) | `56.93 GB` | **`37.31 GB`** | **`-19.62 GB`** |
| `2× H100` DDP Training Throughput | `~11,000 tok/s` | **`18,651 tok/s`** (`35.04 GB/GPU`) | **`~1.70×` faster** |

#### Held-Out 16-Model 4-Zoo Reconstruction (`v1 2k` → `v2.1 6k`, Exact Strided-8 Parity)

`v2.1` hit **`10/10` consecutive `[NEW BEST]`** checkpoints across `4,000` additional steps (`6,000` cumulative):

| Held-Out Zoo (`n=4` each) | v1 2k `raw R²` | **v2.1 6k `raw R²`** | v1 2k `ref10 R²` | **v2.1 6k `ref10 R²`** | v1 2k `ref20 R²` | **v2.1 6k `ref20 R²`** |
|---|---:|---:|---:|---:|---:|---:|
| `gpt2-lm1b` | `+0.0210` | **`+0.0537`** (`+156%`) | `+0.0450` | **`+0.0715`** | `+0.0539` | **`+0.0836`** (`+55%`) |
| `resnet18-cifar10` | `+0.4799` | `+0.4768` | `+0.4860` | **`+0.4905`** | `+0.4903` | **`+0.4953`** |
| `resnet18-cifar100` | `+0.3746` | **`+0.3788`** | `+0.3819` | **`+0.3909`** | `+0.3874` | **`+0.3952`** |
| `vit-cifar10` | `+0.4577` | **`+0.4613`** | `+0.4633` | **`+0.4674`** | `+0.4677` | **`+0.4689`** |
| **16-Model Mean** | `+0.3333` | **`+0.3427` (`+0.0094`)** | `+0.3441` | **`+0.3551` (`+0.0110`)** | `+0.3499` | **`+0.3608` (`+0.0109`)** |

#### Apples-to-Apples 11-Model DGX Spark Benchmark, Global Weight Geometry & Downstream Utility
On the held-out `11`-model DGX Spark suite, `Qwen4-Theta 1.5B v2.1` advances from Spark 160-step (`raw -0.0234 / ref20 +0.1959`) and H100 `v1 2k` (`+0.4487 / +0.4596`) to **`raw +0.4496 / ref10 +0.4615 / ref20 +0.4653`** (vs heavily pretrained official dense baselines `theta-200M` `+0.8711` and `theta-1B` `+0.9058`). Crucially, in latent weight geometry across all `64` checkpoints, `v2.1` aligns pairwise distances with official `theta-200M` at **`ρ = +0.7976`** and with `theta-1B` at **`ρ = +0.6181`** (exceeding `theta-200M` vs `theta-1B` itself at `+0.5260`), and separates `ResNet18` from `ViT-S` with **`AUC = 1.0000`** (up from `0.9613` in `v1`).

On our downstream weight-space utility benchmark (`benchmarks/utility_bench_qwen4_theta.py`, archived in `results/qwen4_theta_v21_utility_bench.json`), `v2.1` attains **`0.9714` pairwise AUC / `90.0%` 1-NN** backbone fingerprinting across 40 checkpoints, **`66.67%` R@1 / `0.7207` MRR** on `vit-cifar10` trajectory lineage retrieval (outperforming official `theta-200M` `0.4056` and `theta-1B` `0.6250`; overall 4-zoo `26.67%` R@1 / `0.3501` MRR), **`ρ = 0.9671` / `R² = 0.9560`** epoch regression (`resnet18-cifar10`), and **`100%`** paired tampering detection (`σ ∈ [1e-4, 1e-1]`), while remaining bounded on direct functional weight reconstruction/midpoint merging (`10.26%` CIFAR-10 accuracy at 6k steps).

---

### 3.4 Track 4 — QT-Fusion v3 on Official Terminal-Bench 2.1 (`89 / 89` Native ARM64)

We rebuilt all `89 / 89` pinned Official Terminal-Bench 2.1 Docker environments (`terminal-bench/terminal-bench-2-1@sha256:7d7bdc1cbedad549fc1140404bd4dc45e5fd0ea7c4186773687d177ad3a0699a`) natively for `linux/arm64` on DGX Spark (`0` x86-incompatible tasks; `3` tasks required upstream Debian `bullseye` EOL archive / dead GitHub repo packaging fixes with zero task semantic changes, and all `3` passed in both full-89 sweeps). All Harbor runs used `qt-fusion-harbor:0.20.0`, `QT_FUSION_PROFILE=trifamily`, `QT_FUSION_MAX_TURNS=32`, `-n 4`, and `28/28` unit tests in `tests/test_qt_fusion.py`.

| Configuration | Protocol (Pinned TB 2.1 `arm64`) | Official Score | Timeouts / Exc | Mean / Median Cost | Key Outcome |
|---|---|---:|---:|---:|---|
| Baseline ReAct (`gemini-4-neon`) | 6-task controlled baseline | `2 / 6` (`33.3%`) | `0` / `2` `BadRequestError` | `$0.0818` | Single-model ReAct without Fusion/PIE |
| QT-Fusion (same 6 tasks) | Control / Full-89 v2 | **`4–5 / 6` (`66.7–83.3%`)** | `0` / `0` | `$0.17–$0.19` | **`+33.3` to `+50.0 pp`** harness lift, `0` errors |
| QT-Fusion v2 (Full 89) | Single-pass `pass@1` | **`76 / 89` (`85.39%`)** | `2` / `0` | `$0.3378` / `$0.2273` | Baseline full sweep (`$30.06` recorded) |
| **QT-Fusion v3 (Full 89 Clean)** | **Strict `pass@1`, 0 retries** | **`78 / 89` (`87.64%`)** | **`0` / `1` (`cyber_policy`)** | **`$0.3515` / `$0.2422`** | **`78 / 87` (`89.66%`) excl. 2 cyber-policy blocks (`$31.28`)** |
| QT-Fusion `v2 ∪ v3_clean` | Two-run `pass@2` union | **`82 / 89` (`92.13%`)** | — | — | `83 / 89` (`93.26%`) incl. `v3_retry_2_oai` `vulnerable-secret` pass |

- **Structural Fixes Held `100%` on Clean Single Pass:** Comparing `v2` (`76/89`) to independent zero-retry `v3_clean` (`78/89`), all `+6` structural gains flipped `FAIL/TIMEOUT → PASS` (`adaptive-rejection-sampler`, `dna-insert`, `fix-code-vulnerability`, `gcode-to-text`, `largest-eigenval`, `regex-chess`), while `4` multi-step CLI tasks exhibited ordinary `pass@1` stochastic flips (`configure-git-webserver`, `filter-js-from-html`, `rstan-to-pystan`, `winning-avg-corewars`). Only `5` tasks (`5.6%`) failed both sweeps due to genuine model capability limits (`install-windows-3.11`, `make-doom-for-mips`, `make-mips-interpreter`, `pytorch-model-cli`, `video-processing`), plus `2` upstream cybersecurity policy blocks (`break-filter-js-from-html`, `vulnerable-secret`).
- **Cross-Family PIE Verifier Precision (`201` Total Harbor Trials):** Across `190` PIE verdicts (`86` v2 + `19` v3 validation + `85` clean v3), PIE achieved **`6 / 6` (`100.0%`) rejection precision** and **`0` (`0.0%`) false rejections** at a total cumulative verifier spend of **`$0.3378`** (`0.48%` of `$71.07` total campaign spend; **`$0.0947` = `0.30%`** on the clean v3 run).
- **Explicit Benchmark Boundary:** Official Terminal-Bench 2.1 (`87.64%` clean `pass@1`, frontier reference band `85–92.8%` at `~$1–$3+/task`) is distinct from the substantially harder AA Coding Agent Index v2.1 / Terminal-Bench 4.1 (`~58` band), and these numbers must not be conflated.

---

## 4. Honest Negative Findings & Real Systems Bug Catches

We report every failure mode uncovered during development rather than filtering unfavorable outcomes:

### 4.1 Negative Finding 1: Analytical Grassmann Beats Strided-8 Neural LoRA Indexing
Co-training `Qwen4-Theta v2.1` on procedural rank-16 LoRAs (`512..4096`-dim) successfully flipped second-order LoRA indexing correlations from strongly negative to positive on the `6` held-out Mistral-7B task LoRAs (`15` pairs): `delta_energy` jumped `-0.5250 → +0.3179` and `delta_gram` jumped `-0.2750 → +0.3500` (`vs_ΔW`), while `v1` zero-shot `delta_flat` reached `+0.4679`. Nevertheless, **exact analytical Grassmann (`ρ = +0.9179` vs BGE cones)** and exact factored `ΔW` cosine (`+0.9143`) remain decisively stronger, faster (`< 15 ms`), and inspect `100%` of all `64` LoRA matrices versus `0.25%` strided-8 window coverage. **Architectural takeaway:** Use analytical Grassmann for production LoRA indexing, and reserve neural weight autoencoders for dense checkpoints without low-rank factorization.

### 4.2 Negative Finding 2: `--weight-aug` Sign-Flip vs Within-ViT Residual Ranking (`Pillar 2`)
In the strict Pillar 2 cross-family swap (`ResNet18` old span → `ViT-S` new span), `v2.1` improved family detection to **`AUC = 1.0000`** (`mean_e_new = 0.0987` vs `null_q99 = 0.0413`), yet within-`ViT-S` residual rank correlation dropped from `v1 2k`'s **`+0.7991` (`PASS`, `p = 2.8e-6`)** to **`-0.0626` (`KILL`, `p = 0.77`)**. Diagnostics trace this directly to global random weight sign-flip augmentation (`--weight-aug`), which acts as a regularizer for reconstruction `R²` and inter-family separation but collapses subtle symmetric intra-`ViT-S` variance (`within-ViT pairwise ρ = +0.1364`). Future runs optimizing intra-family ranking should disable global sign-flip augmentation.

### 4.3 Five Real Systems Bugs Caught & Fixed
1. **`transformers 5.x` Meta-Device `persistent=False` RoPE Corruption (`sparse_attention.py`):** Under `from_pretrained()`, `transformers 5.x` materializes non-persistent buffers via uninitialized `torch.empty`, silently filling `PartialRotaryEmbedding.inv_freq` with heap garbage (`0.0`, `6e-16`, or `NaN`). Replaced with deterministic lazy device-cached `_get_inv_freq(device)` and locked via unit test `test_from_pretrained_preserves_rope_inv_freq_and_exact_output`.
2. **BF16 Master Weights on `--resume` (`train.py`):** Resuming from a BF16 safetensors export without `.float()` silently ran Muon+AdamW on 7-bit-mantissa master weights, degrading `4zoo_R2` from `0.3333 → 0.3273`. Caught early (saving `~$25`), fixed with mandatory FP32 master promotion, and verified by `10/10` monotonic `[NEW BEST]` checkpoints in `v2.1`.
3. **Zero-Mean `ΔZ` Sign Cancellation (`autoencoder.py`):** Naive `mean_t(ΔZ_t)` pooling across zero-mean weight slices cancels LoRA delta norm to `0.0080` (`vs_cone = -0.4357`). Resolved via `GL(r)` canonicalization and second-order `delta_energy` / `delta_gram` pooling.
4. **Silent Trailing Newline Corruption in `BaseSandbox.write_file()` (`qt_fusion/sandbox.py`):** Piping `echo '<b64>' | base64 -d` injected a silent extra `\n` at the end of written files, breaking exact-byte tasks such as `dna-insert` and `regex-chess`. Fixed with wrapped `printf '%s' ... | base64 -d` (`: > path` for empty files) and locked with a live bash byte-exactness unit test.
5. **OpenAI GPT-6 Reasoning + Tool-Calling Endpoint Mismatch (`qt_fusion/providers.py`):** `gpt-6.2-sol` rejects `reasoning_effort='none'` on `/v1/chat/completions` when function tools are attached, causing failover `BadRequestError` crashes during v2/v3 validation. Resolved by routing GPT-6 models through native OpenAI `/v1/responses` (`_chat_openai_responses()`) with exact `function_call` / `function_call_output` translation, locked by `2` unit tests.

---

## 5. Reproducibility & Compute Ledger

All experiments were executed across two local NVIDIA DGX Spark (`GB10`) nodes, temporary NVIDIA Brev `2× H100 NVL 96 GB` cloud instances (`$5.69/hr`), and frontier provider APIs for the 201-trial Official Terminal-Bench 2.1 campaign:

| Phase | Compute / API | Total Spend | Key Artifacts |
|---|---|---:|---|
| QT 3.14 v1 (Pillar 1/2/3 + H100 2k) | `2× GB10` + `2× H100 NVL` | `$21.77` | `results/h100_run/`, `results/pillar3_pie/`, `results/pillar3_routing/` |
| QT 3.14 v2 (PIE v2 + Unified Router + H100 v2.1 6k) | `2× GB10` + `2× H100 NVL` | `$41.30` | `results/pillar3_pie_v2/`, `results/unified_router/`, `results/h100_v2_run/` |
| Serving Server + `Qwen4-Theta` Utility Bench | Local `GB10` (`Spark`) | `$0.00` | `serving/`, `benchmarks/utility_bench_qwen4_theta.py`, `results/qwen4_theta_v21_utility_bench.json` |
| QT-Fusion v2/v3 Full 89-Task Official TB 2.1 Campaign (`201` Harbor trials) | Local `Spark-FE` (`arm64`) + Frontier APIs | `$71.07` | `qt_fusion/`, `AGENT_CARD.md`, `results/harbor_tb21_full89/{v2,v3,v3_clean}/` |
| **Total End-to-End Project Spend** | **Cloud GPU (`$63.07`) + Agent API (`$71.07`)** | **`$134.14`** | Full JSON/CSV/Harbor archives, SHA-256 pre-registrations, `48` unit tests |

To reproduce the serving stack, QT-Fusion v3 harness, or test suite:
```bash
git clone https://github.com/Droptops/qt314.git
cd qt314
pip install -e ".[serving,fusion,dev]"
pytest -q tests/test_qt_fusion.py tests/test_serving_api.py qwen4-theta/tests/test_qwen4_theta.py
python -m serving.server --host 0.0.0.0 --port 8314
```

---

## 6. Conclusion

QT 3.14 demonstrates that unifying calibrated decision theory, exact algebraic weight geometry, hardware-aware serving, and asymmetric multi-family agent verification produces large, verifiable wins on disciplined budgets (`$63.07` GPU compute + `$71.07` 201-trial TB 2.1 API sweep). State-level fatal-kill control unlocks **`3.66×`** token-efficiency gains *while beating unpruned search accuracy*; exact $O(r^2 d)$ Grassmann indexing paired with task cones, procedural-vs-factual gating, live Text-to-LoRA synthesis, and adapter-keyed KV caching lifts 8-benchmark serving accuracy by **`+11.67 pts` with zero regressions** and **`2.20×` faster TTFT**; `Qwen4-Theta 1.5B v2.1` validates linear-attention sparse-MoE weight autoencoding with **`2.49×` faster kernels**, **`ρ = +0.7976`** global geometry alignment, and **`0.9714` AUC** backbone fingerprinting; and **QT-Fusion v3** extends cross-family PIE verification to **`87.64%` (`78/89`)** strict single-pass `pass@1` (**`0` timeouts**, **`$0.24` median/task**, **`100%` PIE rejection precision across 190 verdicts**) on Official Terminal-Bench 2.1 — while transparently documenting every negative finding, systems bug, and policy boundary encountered along the way.
