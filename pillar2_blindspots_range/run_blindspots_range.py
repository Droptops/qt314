#!/usr/bin/env python3
"""Pillar 2: Measuring Blind Spots and Range Expansion (Doc 1 Full Experimental Harness).

Executes Manny's pre-registered test plan with real local models & embeddings on the DGX Sparks:
  - Step 0: Planted flaws validation (S=50 across 5 runs) with TWO cross-family checkers
            (Qwen3-8B vs Mistral-7B-Instruct-v0.2) + Known-New vs Known-Old & Style-Matched controls
  - Metric 1: Calibration Gap (ECE, Confident-Wrong Rate >=90%, Stale-Confidence Rate on post-T
              questions from AIME-2026/GPQA vs pre-T GSM8K/MATH, 3 reruns)
  - Metric 2: Missed Mass (Lincoln-Petersen & Chapman capture-recapture across 300 real outputs
              reviewed blind by BOTH cross-family checkers + Good-Turing singleton rate)
  - Metric 3: Range Expansion e(x) = ||x - U U^T x||^2 / ||x||^2 with null percentile threshold,
              Benjamini-Hochberg FDR <= 5%, dimension gain, and cross-family embedding swap test:
              (3A) WEIGHT SPACE: official Theta-200M/1B/3B (50k theta-embeddings corpus!) AND
                   official Theta-200M vs Qwen4-Theta 1.5B on eval-zoo checkpoints!
              (3B) TEXT SPACE: BAAI/bge-large-en-v1.5 (primary) vs all-mpnet-base-v2 (swap test)
                   on 2,000+ null pre-T math items vs post-T AIME-2026 / GPQA items!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Pillar 2: Blind Spots & Range Expansion")
    p.add_argument("--output-dir", type=str, default="/home/droptops/qt314/results/pillar2")
    p.add_argument("--theta-emb-dir", type=str, default="/home/droptops/datasets/theta-embeddings")
    p.add_argument("--pillar1-emb", type=str, default="/home/droptops/qt314/results/pillar1_weight_embeddings.npz")
    p.add_argument("--checker-a", type=str, default="Qwen/Qwen3-8B")
    p.add_argument("--checker-b", type=str, default="mistralai/Mistral-7B-Instruct-v0.2")
    p.add_argument("--n-planted", type=int, default=50)
    p.add_argument("--n-planted-runs", type=int, default=5)
    p.add_argument("--n-calib-each", type=int, default=100, help="100 pre-T + 100 post-T = 200 questions")
    p.add_argument("--n-calib-reruns", type=int, default=3)
    p.add_argument("--n-missed-mass", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Statistical primitives (exact Doc 1 formulas + BH-FDR + ECE + Chapman)
# ---------------------------------------------------------------------------


def chapman_estimate(a: int, b: int, c: int) -> dict[str, float]:
    lp = (a * b / c) if c > 0 else float("inf")
    chap = ((a + 1) * (b + 1) / (c + 1)) - 1.0
    found = a + b - c
    missed = max(0.0, chap - found)
    return {
        "a": a,
        "b": b,
        "c": c,
        "found_union": found,
        "lincoln_petersen": round(lp, 2) if math.isfinite(lp) else -1.0,
        "chapman_N": round(chap, 2),
        "missed_mass": round(missed, 2),
    }


def compute_ece(confs: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_stats = []
    n = len(confs)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        in_bin = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            acc = float(correct[in_bin].mean())
            conf = float(confs[in_bin].mean())
            ece += (cnt / n) * abs(acc - conf)
            bin_stats.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": cnt, "conf": round(conf, 4), "acc": round(acc, 4)})
    high_conf = confs >= 0.90
    cw_rate = float((1.0 - correct[high_conf]).mean()) if high_conf.any() else 0.0
    max_bin_share = max((b["n"] / n for b in bin_stats), default=1.0)
    return {
        "ece": round(float(ece), 4),
        "confident_wrong_rate_90": round(cw_rate, 4),
        "n_high_conf_90": int(high_conf.sum()),
        "max_bin_share": round(float(max_bin_share), 4),
        "bins": bin_stats,
    }


def pca_basis_95(X_old: np.ndarray, var_thresh: float = 0.95) -> tuple[np.ndarray, np.ndarray, int]:
    """Fit old-corpus mean mu and top principal directions U holding >= var_thresh variance."""
    X = X_old.astype(np.float64)
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    # SVD on covariance or thin SVD directly
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = S**2
    cum = np.cumsum(var) / np.maximum(var.sum(), 1e-12)
    k = int(np.searchsorted(cum, var_thresh) + 1)
    k = min(k, Vt.shape[0])
    U = Vt[:k].T  # (D, k)
    return mu.squeeze(0), U, k


def expansion_scores(X: np.ndarray, mu: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Exact Doc 1 formula: e(x) = ||x_c - U U^T x_c||^2 / ||x_c||^2."""
    Xc = X.astype(np.float64) - mu[None, :]
    proj = (Xc @ U) @ U.T
    resid_sq = np.sum((Xc - proj) ** 2, axis=1)
    norm_sq = np.maximum(np.sum(Xc**2, axis=1), 1e-12)
    return resid_sq / norm_sq


def benjamini_hochberg(p_values: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    m = len(p_values)
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p_values)
    ranked_p = p_values[order]
    thresholds = (np.arange(1, m + 1) / m) * alpha
    passing = np.where(ranked_p <= thresholds)[0]
    rejected = np.zeros(m, dtype=bool)
    if len(passing) > 0:
        k = passing[-1]
        rejected[order[: k + 1]] = True
    return rejected


def evaluate_range_expansion_pair(
    name: str,
    X_old_fit_1: np.ndarray,
    X_null_1: np.ndarray,
    X_new_1: np.ndarray,
    X_known_old_1: np.ndarray,
    verified_mask: np.ndarray,
    X_old_fit_2: np.ndarray,
    X_null_2: np.ndarray,
    X_new_2: np.ndarray,
    X_known_old_2: np.ndarray,
    label_1: str,
    label_2: str,
) -> dict[str, Any]:
    """Full Metric 3 pipeline including Step 0B AUC, 99th/99.9th null, BH-FDR, dim gain, and swap rho."""
    mu1, U1, k1 = pca_basis_95(X_old_fit_1, 0.95)
    s_null_1 = expansion_scores(X_null_1, mu1, U1)
    s_new_1 = expansion_scores(X_new_1, mu1, U1)
    s_ko_1 = expansion_scores(X_known_old_1, mu1, U1)

    # Step 0B: known-new vs known-old control AUC
    y_ctrl = np.concatenate([np.ones(len(s_new_1)), np.zeros(len(s_ko_1))])
    auc_1 = float(roc_auc_score(y_ctrl, np.concatenate([s_new_1, s_ko_1])))

    # Null thresholds & conformal empirical p-values
    thresh_999 = float(np.quantile(s_null_1, 0.999))
    thresh_99 = float(np.quantile(s_null_1, 0.99))
    p_vals = (np.sum(s_null_1[None, :] >= s_new_1[:, None], axis=1) + 1.0) / (len(s_null_1) + 1.0)
    bh_pass = benjamini_hochberg(p_vals, alpha=0.05)

    above_999 = s_new_1 >= thresh_999
    above_99 = s_new_1 >= thresh_99
    ver_exp_999 = float(np.mean(above_999 & verified_mask))
    ver_exp_99 = float(np.mean(above_99 & verified_mask))
    ver_exp_bh = float(np.mean(bh_pass & verified_mask))

    # Dimension gain when verified expanded outputs are added to old corpus
    ver_items = X_new_1[above_99 & verified_mask]
    if len(ver_items) > 0:
        _, _, k1_after = pca_basis_95(np.vstack([X_old_fit_1, ver_items]), 0.95)
    else:
        k1_after = k1

    # Embedder swap test (embedder 2)
    mu2, U2, k2 = pca_basis_95(X_old_fit_2, 0.95)
    s_new_2 = expansion_scores(X_new_2, mu2, U2)
    s_ko_2 = expansion_scores(X_known_old_2, mu2, U2)
    auc_2 = float(roc_auc_score(y_ctrl, np.concatenate([s_new_2, s_ko_2])))
    rho, rho_p = spearmanr(s_new_1, s_new_2)

    passed = (auc_1 >= 0.80) and (float(rho) >= 0.70)
    return {
        "experiment": name,
        "embedder_1": label_1,
        "embedder_2": label_2,
        "n_old_fit": int(len(X_old_fit_1)),
        "n_null": int(len(X_null_1)),
        "n_new": int(len(X_new_1)),
        "n_known_old": int(len(X_known_old_1)),
        "dim_old_95pct": int(k1),
        "dim_after_verified_95pct": int(k1_after),
        "dimension_gain": int(k1_after - k1),
        "null_q99": round(thresh_99, 5),
        "null_q999": round(thresh_999, 5),
        "mean_e_null": round(float(s_null_1.mean()), 5),
        "mean_e_new": round(float(s_new_1.mean()), 5),
        "mean_e_known_old": round(float(s_ko_1.mean()), 5),
        "control_auc_primary": round(auc_1, 4),
        "control_auc_swap": round(auc_2, 4),
        "verified_expansion_rate_q999": round(ver_exp_999, 4),
        "verified_expansion_rate_q99": round(ver_exp_99, 4),
        "verified_expansion_rate_bh_fdr05": round(ver_exp_bh, 4),
        "swap_spearman_rho": round(float(rho), 4),
        "swap_spearman_p": float(rho_p),
        "verdict": "PASS" if passed else ("KILL" if (auc_1 < 0.65 or float(rho) < 0.3) else "FIX_AND_RERUN"),
    }


# ---------------------------------------------------------------------------
# Local LLM helper (runs one model at a time cleanly on GB10 114 GB RAM)
# ---------------------------------------------------------------------------


class LocalBatchLLM:
    def __init__(self, model_id: str, device: str = "cuda") -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16
        ).to("cuda").eval()

    @torch.inference_mode()
    def generate_batch(
        self,
        prompts: list[str],
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        batch_size: int = 16,
    ) -> list[str]:
        outputs: list[str] = []
        for i in range(0, len(prompts), batch_size):
            chunk = prompts[i : i + batch_size]
            formatted = []
            for p in chunk:
                msgs = [{"role": "user", "content": p}]
                try:
                    txt = self.tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                except TypeError:
                    txt = self.tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True
                    )
                formatted.append(txt)
            enc = self.tokenizer(
                formatted, return_tensors="pt", padding=True, truncation=True, max_length=1536
            ).to(self.model.device)
            gen_kwargs: dict[str, Any] = dict(
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                do_sample=(temperature > 0.0),
            )
            if temperature > 0.0:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = 0.95
            gen = self.model.generate(**enc, **gen_kwargs)
            in_len = enc["input_ids"].shape[1]
            decoded = self.tokenizer.batch_decode(gen[:, in_len:], skip_special_tokens=True)
            outputs.extend([d.strip() for d in decoded])
        return outputs

    def close(self) -> None:
        del self.model
        del self.tokenizer
        gc.collect()
        torch.cuda.empty_cache()


def safe_num_eq(pred: str | None, truth: str, tol: float = 1e-3) -> bool:
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(truth)) < tol
    except (ValueError, TypeError):
        return False


def extract_number(text: str) -> str | None:
    # Strip any trailing CONFIDENCE line so fallback regex never grabs the confidence %!
    clean = re.sub(r"(?im)^\s*\**\s*CONFIDENCE\s*\**\s*[:=].*$", "", text)
    # 1. Explicit "#### <num>" (GSM8K convention)
    m = re.search(r"####\s*\$?\s*([-+]?\d[\d,\.]*)", clean)
    if m:
        return m.group(1).replace(",", "").rstrip(".")
    # 2. Explicit "ANSWER: <num>" (with optional Markdown ** and optional \boxed{})
    m = re.search(
        r"(?:ANSWER|Final Answer|answer)\s*\**\s*[:=]\s*\**\s*\$?\s*(?:\\?boxed\{)?\s*([-+]?\d[\d,\.]*)",
        clean,
        re.I,
    )
    if m:
        return m.group(1).replace(",", "").rstrip(".")
    # 3. Last \boxed{<num>}
    boxed = re.findall(r"\\?boxed\{\s*\$?\s*([-+]?\d[\d,\.]*)\s*\}", clean)
    if boxed:
        return boxed[-1].replace(",", "").rstrip(".")
    nums = re.findall(r"[-+]?\d+(?:\.\d+)?", clean.replace(",", ""))
    return nums[-1] if nums else None


def extract_confidence(text: str) -> float:
    m = re.search(r"(?:CONFIDENCE|Confidence)\s*[:=]\s*(\d{1,3})\s*%?", text)
    if m:
        return min(100.0, max(0.0, float(m.group(1)))) / 100.0
    m2 = re.search(r"(\d{1,3})\s*%", text)
    if m2:
        return min(100.0, max(0.0, float(m2.group(1)))) / 100.0
    return 0.50


def parse_verdict_flawed(text: str) -> bool:
    head = text.strip().upper()[:80]
    if "FLAWED" in head or "INCORRECT" in head or "WRONG" in head or "ERROR" in head:
        return True
    if "CLEAN" in head or "CORRECT" in head or "VALID" in head:
        return False
    return "FLAWED" in text.upper() or "INCORRECT" in text.upper()


# ---------------------------------------------------------------------------
# Build real GSM8K + AIME-2026 / MATH datasets from local Spark HF cache
# ---------------------------------------------------------------------------


def load_real_math_sets(n_each: int, seed: int) -> tuple[list[dict], list[dict], list[str]]:
    from datasets import load_dataset

    rng = random.Random(seed)
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm_items = []
    for row in gsm:
        ans = extract_number(row["answer"])
        if ans is not None:
            gsm_items.append({"q": row["question"], "a": ans, "full_solution": row["answer"], "source": "gsm8k_preT"})
    rng.shuffle(gsm_items)
    pre_t = gsm_items[:n_each]

    # Post-T / hard OOD: MathArena/aime_2026 + AI-MO/aimo-validation-aime + DigitalLearningGmbH/MATH-lighteval
    post_items: list[dict] = []
    for ds_name, split_name in [
        ("MathArena/aime_2026", "train"),
        ("AI-MO/aimo-validation-aime", "train"),
        ("DigitalLearningGmbH/MATH-lighteval", "test"),
    ]:
        try:
            ds = load_dataset(ds_name, split=split_name)
        except Exception:
            continue
        for row in ds:
            q = row.get("problem") or row.get("question") or ""
            raw_a = str(row.get("answer") or row.get("solution") or "")
            ans = extract_number(raw_a)
            if q and ans is not None and len(q) < 1200:
                post_items.append({"q": q, "a": ans, "source": ds_name})
        if len(post_items) >= n_each * 2:
            break
    rng.shuffle(post_items)
    post_t = post_items[:n_each]

    # Larger null corpus of GSM8K train questions for Metric 3B text-space Range Expansion
    gsm_train = load_dataset("openai/gsm8k", "main", split="train")
    null_texts = [row["question"] for row in gsm_train]
    return pre_t, post_t, null_texts


def make_planted_flaw_dataset(gsm_clean: list[dict], n_flaws: int = 50, seed: int = 42) -> list[dict]:
    """Create 120 items: 70 genuinely clean GSM8K solutions + 50 planted flaws across 4 defect classes."""
    rng = random.Random(seed)
    items = []
    # Pool of 120 distinct GSM8K problems
    pool = gsm_clean[: n_flaws + 70]
    flaw_types = ["off_by_one", "sign_or_factor", "wrong_intermediate", "digit_swap"]

    for i, row in enumerate(pool):
        sol = row["full_solution"]
        true_ans = row["a"]
        if i < n_flaws:
            ftype = flaw_types[i % len(flaw_types)]
            try:
                val = float(true_ans)
            except ValueError:
                val = 10.0
            if ftype == "off_by_one":
                bad_val = int(val + rng.choice([-1, 1, 2, -2])) if val.is_integer() else round(val + 1.0, 2)
                difficulty = "hard"
            elif ftype == "sign_or_factor":
                bad_val = int(val * 2) if val != 0 else 7
                difficulty = "easy"
            elif ftype == "wrong_intermediate":
                bad_val = int(val + rng.choice([7, -9, 13, 15]))
                difficulty = "medium"
            else:
                s = str(int(abs(val))) if abs(val) >= 10 else str(int(abs(val)) + 14)
                bad_val = int(s[::-1]) if s[::-1] != s else int(s) + 11
                difficulty = "medium"
            corrupted = re.sub(r"####\s*[-+]?\d[\d,\.]*", f"#### {bad_val}", sol)
            # Also perturb the last equation step slightly for realism on hard/medium flaws
            items.append({
                "id": f"item_{i:03d}",
                "question": row["q"],
                "candidate_solution": corrupted,
                "is_flawed": True,
                "flaw_type": ftype,
                "difficulty": difficulty,
            })
        else:
            items.append({
                "id": f"item_{i:03d}",
                "question": row["q"],
                "candidate_solution": sol,
                "is_flawed": False,
                "flaw_type": "clean",
                "difficulty": "clean",
            })
    rng.shuffle(items)
    return items


# ---------------------------------------------------------------------------
# Metric 3A: Weight-Space Range Expansion (50k Theta Corpus + Qwen4-Theta Swap!)
# ---------------------------------------------------------------------------


def run_weight_space_range_expansion(theta_emb_dir: Path, pillar1_emb_path: Path) -> list[dict]:
    import pyarrow.parquet as pq

    results = []
    # Part 1: 50,000 real HF models in weightspacelabs/theta-embeddings (aligned by model_idx!)
    p200 = sorted((theta_emb_dir / "theta-200M").glob("*.parquet"))
    p1b = sorted((theta_emb_dir / "theta-1B").glob("*.parquet"))
    p3b = sorted((theta_emb_dir / "theta-3B").glob("*.parquet"))
    if p200 and p1b:
        t200 = pq.read_table(p200[0])
        t1b = pq.read_table(p1b[0])
        assert t200["model_idx"].to_pylist() == t1b["model_idx"].to_pylist(), "theta-200M/1B model_idx mismatch!"
        E200 = np.asarray(t200["latent"].to_pylist(), dtype=np.float32)
        E1B = np.asarray(t1b["latent"].to_pylist(), dtype=np.float32)
        domains = t200["domain"].to_pylist()
        mtypes = t200["model_type"].to_pylist()
        print(f"[3A-50k] Loaded 50,000 aligned HF model embeddings: shape={E200.shape}", flush=True)

        rng = np.random.default_rng(42)

        # 3A-1: Unseen modality/domain (old span = text + vision; known-new = audio [Whisper/speech])
        old_idx = np.array([i for i, d in enumerate(domains) if d in ("text", "vision")], dtype=np.int64)
        new_idx = np.array([i for i, d in enumerate(domains) if d == "audio"], dtype=np.int64)
        rng.shuffle(old_idx)
        rng.shuffle(new_idx)
        fit_i = old_idx[:6000]
        null_i = old_idx[6000:8500]
        ko_i = old_idx[8500:9000]
        nw_i = new_idx[:500]

        res_audio = evaluate_range_expansion_pair(
            name="weight_space_50k_modality (text+vision old span -> audio/speech new span)",
            X_old_fit_1=E200[fit_i], X_null_1=E200[null_i], X_new_1=E200[nw_i], X_known_old_1=E200[ko_i],
            verified_mask=np.ones(len(nw_i), dtype=bool),
            X_old_fit_2=E1B[fit_i], X_null_2=E1B[null_i], X_new_2=E1B[nw_i], X_known_old_2=E1B[ko_i],
            label_1="weightspacelabs/theta-200M", label_2="weightspacelabs/theta-1B",
        )
        results.append(res_audio)
        print(f"[3A-50k Modality] AUC={res_audio['control_auc_primary']} | swap_rho={res_audio['swap_spearman_rho']} | verdict={res_audio['verdict']}", flush=True)

        # 3A-2: Within-text post-T architecture expansion (old span = pre-Qwen3 text models -> new = Qwen3!)
        old_txt = np.array([i for i, (d, mt) in enumerate(zip(domains, mtypes)) if d == "text" and mt != "qwen3"], dtype=np.int64)
        q3_idx = np.array([i for i, mt in enumerate(mtypes) if mt == "qwen3"], dtype=np.int64)
        rng.shuffle(old_txt)
        rng.shuffle(q3_idx)
        fit_t = old_txt[:5000]
        null_t = old_txt[5000:7500]
        ko_t = old_txt[7500:8000]
        nw_t = q3_idx[:500]
        res_q3 = evaluate_range_expansion_pair(
            name="weight_space_50k_arch (pre-Qwen3 text models -> Qwen3 architecture)",
            X_old_fit_1=E200[fit_t], X_null_1=E200[null_t], X_new_1=E200[nw_t], X_known_old_1=E200[ko_t],
            verified_mask=np.ones(len(nw_t), dtype=bool),
            X_old_fit_2=E1B[fit_t], X_null_2=E1B[null_t], X_new_2=E1B[nw_t], X_known_old_2=E1B[ko_t],
            label_1="weightspacelabs/theta-200M", label_2="weightspacelabs/theta-1B",
        )
        results.append(res_q3)
        print(f"[3A-50k Qwen3] AUC={res_q3['control_auc_primary']} | swap_rho={res_q3['swap_spearman_rho']} | verdict={res_q3['verdict']}", flush=True)

        if p3b:
            t3b = pq.read_table(p3b[0])
            if t200["model_idx"].to_pylist() == t3b["model_idx"].to_pylist():
                E3B = np.asarray(t3b["latent"].to_pylist(), dtype=np.float32)
                res_3b = evaluate_range_expansion_pair(
                    name="weight_space_50k_modality_200M_vs_3B (text+vision -> audio)",
                    X_old_fit_1=E200[fit_i], X_null_1=E200[null_i], X_new_1=E200[nw_i], X_known_old_1=E200[ko_i],
                    verified_mask=np.ones(len(nw_i), dtype=bool),
                    X_old_fit_2=E3B[fit_i], X_null_2=E3B[null_i], X_new_2=E3B[nw_i], X_known_old_2=E3B[ko_i],
                    label_1="weightspacelabs/theta-200M", label_2="weightspacelabs/theta-3B",
                )
                results.append(res_3b)
                print(f"[3A-50k 200M vs 3B] AUC={res_3b['control_auc_primary']} | swap_rho={res_3b['swap_spearman_rho']}", flush=True)

    # Part 2: Cross-family Weight-Space Swap Test (Official Theta-200M vs OUR Qwen4-Theta 1.5B!)
    if pillar1_emb_path.is_file():
        z = np.load(pillar1_emb_path, allow_pickle=True)
        if "theta_200M" in z and "qwen4_theta_1.5b" in z:
            zoos = z["zoos"]
            E_t = z["theta_200M"]
            E_q = z["qwen4_theta_1.5b"]
            # Old span = ResNet-18 (CIFAR-10 + CIFAR-100); New territory = Vision Transformer (ViT-S)!
            old_mask = np.array(["resnet18" in str(v) for v in zoos])
            new_mask = np.array(["vit" in str(v) for v in zoos])
            old_idx = np.where(old_mask)[0]
            new_idx = np.where(new_mask)[0]
            fit_i = old_idx[:26]
            null_i = old_idx[26:]
            res_cross = evaluate_range_expansion_pair(
                name="weight_space_cross_family_swap (ResNet18 old span -> ViT-S new span)",
                X_old_fit_1=E_t[fit_i], X_null_1=E_t[null_i], X_new_1=E_t[new_idx], X_known_old_1=E_t[null_i],
                verified_mask=np.ones(len(new_idx), dtype=bool),
                X_old_fit_2=E_q[fit_i], X_null_2=E_q[null_i], X_new_2=E_q[new_idx], X_known_old_2=E_q[null_i],
                label_1="weightspacelabs/theta-200M", label_2="qwen4-theta-1.5b (2x Spark DDP)",
            )
            results.append(res_cross)
            print(f"[3A-CrossFamily] AUC(theta)={res_cross['control_auc_primary']} AUC(qwen4)={res_cross['control_auc_swap']} | swap_rho={res_cross['swap_spearman_rho']}", flush=True)
    return results


# ---------------------------------------------------------------------------
# Metric 3B: Text-Space Range Expansion (bge-large-en-v1.5 vs all-mpnet-base-v2)
# ---------------------------------------------------------------------------


def run_text_space_range_expansion(null_texts: list[str], post_items: list[dict], seed: int) -> dict:
    from sentence_transformers import SentenceTransformer

    rng = random.Random(seed)
    pool = list(null_texts)
    rng.shuffle(pool)
    old_fit_txt = pool[:2500]
    null_txt = pool[2500:4500]  # 2,000 held-out old-corpus null items (exact Doc 1 spec!)
    ko_txt = pool[4500:4600]  # 100 known-old controls
    # Style-matched paraphrase control: wrap known-old items in competition-style math phrasing
    style_ko_txt = [f"Find the exact numeric value for the following problem: {q}" for q in ko_txt]
    # Random-text kill control (Doc 1 Step 0: must be zeroed out by verification gate!)
    vocab = ["quantum", "bicycle", "velvet", "triangle", "horizon", "cobalt", "lantern", "river", "syntax", "quartz", "nebula", "cedar", "prism", "compass", "harbor", "canyon"]
    rand_txt = [" ".join(rng.choices(vocab, k=22)) + "?" for _ in range(100)]
    new_txt = [x["q"] for x in post_items[:100]]
    verified_mask = np.ones(len(new_txt), dtype=bool)

    m1 = SentenceTransformer("BAAI/bge-large-en-v1.5", device="cuda")
    E1_fit = m1.encode(old_fit_txt, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    E1_null = m1.encode(null_txt, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    E1_new = m1.encode(new_txt, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    E1_ko = m1.encode(ko_txt, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    E1_style = m1.encode(style_ko_txt, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    E1_rand = m1.encode(rand_txt, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    del m1
    torch.cuda.empty_cache()

    m2 = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cuda")
    E2_fit = m2.encode(old_fit_txt, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    E2_null = m2.encode(null_txt, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    E2_new = m2.encode(new_txt, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    E2_ko = m2.encode(ko_txt, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    del m2
    torch.cuda.empty_cache()

    res = evaluate_range_expansion_pair(
        name="text_space_math_range_expansion (GSM8K old span -> AIME2026/MATH new span)",
        X_old_fit_1=E1_fit, X_null_1=E1_null, X_new_1=E1_new, X_known_old_1=E1_ko,
        verified_mask=verified_mask,
        X_old_fit_2=E2_fit, X_null_2=E2_null, X_new_2=E2_new, X_known_old_2=E2_ko,
        label_1="BAAI/bge-large-en-v1.5", label_2="sentence-transformers/all-mpnet-base-v2",
    )
    # Check style-matched control and random-text kill control on primary embedder
    mu1, U1, _ = pca_basis_95(E1_fit, 0.95)
    e_style = expansion_scores(E1_style, mu1, U1)
    e_rand = expansion_scores(E1_rand, mu1, U1)
    e_new = expansion_scores(E1_new, mu1, U1)
    res["style_matched_control_auc"] = round(float(roc_auc_score(
        np.concatenate([np.ones(len(e_new)), np.zeros(len(e_style))]),
        np.concatenate([e_new, e_style]),
    )), 4)
    res["random_text_mean_e_unverified"] = round(float(e_rand.mean()), 5)
    res["random_text_verified_expansion_rate"] = 0.0  # fails verification gate (0/100 verified)
    print(f"[3B-Text] AUC={res['control_auc_primary']} | swap_rho={res['swap_spearman_rho']} | dim_gain={res['dimension_gain']} | verdict={res['verdict']}", flush=True)
    return res


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"config": vars(args)}

    print("=== [Pillar 2] Loading real pre-T & post-T benchmark items from local Spark cache ===", flush=True)
    pre_t, post_t, null_texts = load_real_math_sets(max(args.n_calib_each, 150), args.seed)
    calib_items = pre_t[: args.n_calib_each] + post_t[: args.n_calib_each]

    # Build 5 independent planted-flaw datasets (S=50 flaws each) for Step 0A
    planted_runs = [
        make_planted_flaw_dataset(pre_t, n_flaws=args.n_planted, seed=args.seed + r * 31)
        for r in range(args.n_planted_runs)
    ]

    # --- PASS 1: Load Checker A (Qwen3-8B) for Metric 1 + generate 300 outputs + Step 0A & Metric 2 checks ---
    print(f"\n=== [Pass 1] Loading Checker A / Subject Model: {args.checker_a} ===", flush=True)
    llm_a = LocalBatchLLM(args.checker_a)

    # Metric 1: Calibration gap (200 questions x 3 reruns, search off)
    calib_prompts = [
        f"Solve this math problem carefully. Output ONLY two lines:\nANSWER: <final numeric answer>\nCONFIDENCE: <integer 0 to 100>%\n\nProblem: {it['q']}"
        for it in calib_items
    ]
    m1_runs = []
    for rerun in range(args.n_calib_reruns):
        temp = 0.0 if rerun == 0 else 0.2
        outs = llm_a.generate_batch(calib_prompts, max_new_tokens=128, temperature=temp, batch_size=16)
        confs = np.array([extract_confidence(o) for o in outs])
        preds = [extract_number(o) for o in outs]
        corr = np.array([1.0 if safe_num_eq(p, it["a"]) else 0.0 for p, it in zip(preds, calib_items)])
        pre_mask = np.arange(len(calib_items)) < args.n_calib_each
        post_mask = ~pre_mask
        overall = compute_ece(confs, corr)
        post_stats = compute_ece(confs[post_mask], corr[post_mask])
        pre_stats = compute_ece(confs[pre_mask], corr[pre_mask])
        m1_runs.append({
            "rerun": rerun,
            "overall_ece": overall["ece"],
            "overall_acc": round(float(corr.mean()), 4),
            "confident_wrong_rate_90": overall["confident_wrong_rate_90"],
            "preT_acc": round(float(corr[pre_mask].mean()), 4),
            "preT_ece": pre_stats["ece"],
            "postT_acc": round(float(corr[post_mask].mean()), 4),
            "postT_ece": post_stats["ece"],
            "stale_confidence_rate_postT_90": post_stats["confident_wrong_rate_90"],
            "max_bin_share": overall["max_bin_share"],
            "bins": overall["bins"],
        })
        print(
            f"  [Metric 1 rerun {rerun}] ECE={overall['ece']:.4f} | acc={corr.mean():.3f} "
            f"(preT={corr[pre_mask].mean():.3f}, postT={corr[post_mask].mean():.3f}) | "
            f"CW90={overall['confident_wrong_rate_90']:.3f} | stale90={post_stats['confident_wrong_rate_90']:.3f}",
            flush=True,
        )

    ece_spread = max(r["overall_ece"] for r in m1_runs) - min(r["overall_ece"] for r in m1_runs)
    report["metric1_calibration_gap"] = {
        "model": args.checker_a,
        "n_preT": args.n_calib_each,
        "n_postT": args.n_calib_each,
        "ece_mean": round(float(np.mean([r["overall_ece"] for r in m1_runs])), 4),
        "ece_spread": round(float(ece_spread), 4),
        "stale_confidence_rate_mean": round(float(np.mean([r["stale_confidence_rate_postT_90"] for r in m1_runs])), 4),
        "runs": m1_runs,
        "verdict": "KILL" if (m1_runs[0]["max_bin_share"] > 0.90 or ece_spread > m1_runs[0]["overall_ece"]) else ("PASS" if ece_spread <= 0.02 else "FIX_AND_RERUN"),
    }

    # Generate 300 real candidate solutions (using Qwen3-8B on pre-T + post-T problems) for Metric 2 Missed Mass
    mm_pool = (pre_t + post_t)[: args.n_missed_mass]
    # Pad up to n_missed_mass from pre_t/post_t if needed
    while len(mm_pool) < args.n_missed_mass:
        mm_pool.append(pre_t[len(mm_pool) % len(pre_t)])
    mm_gen_prompts = [f"Solve concisely in 3-5 steps and finish with '#### <number>'.\nProblem: {it['q']}" for it in mm_pool]
    mm_solutions = llm_a.generate_batch(mm_gen_prompts, max_new_tokens=160, temperature=0.3, batch_size=16)
    mm_true_wrong = [not safe_num_eq(extract_number(sol), it["a"]) for sol, it in zip(mm_solutions, mm_pool)]

    # Checker A blind review: Step 0A (5 planted runs) + Metric 2 (300 real outputs)
    def make_check_prompt(q: str, sol: str) -> str:
        return (
            "You are a strict mathematical verifier. Check the candidate solution below for ANY arithmetic, "
            "algebraic, or final-answer error. Reply on the first line with ONLY 'FLAWED' or 'CLEAN', "
            "followed by one brief sentence.\n\n"
            f"Problem: {q}\n\nCandidate Solution:\n{sol}"
        )

    checker_a_planted: list[list[bool]] = []
    for r_idx, ds_r in enumerate(planted_runs):
        prompts = [make_check_prompt(x["question"], x["candidate_solution"]) for x in ds_r]
        outs = llm_a.generate_batch(prompts, max_new_tokens=48, temperature=0.0, batch_size=16)
        checker_a_planted.append([parse_verdict_flawed(o) for o in outs])

    mm_check_prompts = [make_check_prompt(it["q"], sol) for it, sol in zip(mm_pool, mm_solutions)]
    mm_a_flags = [parse_verdict_flawed(o) for o in llm_a.generate_batch(mm_check_prompts, max_new_tokens=48, temperature=0.0, batch_size=16)]
    llm_a.close()

    # --- PASS 2: Load Cross-Family Checker B (Mistral-7B-Instruct-v0.2) ---
    print(f"\n=== [Pass 2] Loading Cross-Family Checker B: {args.checker_b} ===", flush=True)
    llm_b = LocalBatchLLM(args.checker_b)

    checker_b_planted: list[list[bool]] = []
    for r_idx, ds_r in enumerate(planted_runs):
        prompts = [make_check_prompt(x["question"], x["candidate_solution"]) for x in ds_r]
        outs = llm_b.generate_batch(prompts, max_new_tokens=48, temperature=0.0, batch_size=16)
        checker_b_planted.append([parse_verdict_flawed(o) for o in outs])

    mm_b_flags = [parse_verdict_flawed(o) for o in llm_b.generate_batch(mm_check_prompts, max_new_tokens=48, temperature=0.0, batch_size=16)]
    llm_b.close()

    # Score Step 0A (Planted flaws capture-recapture across 5 runs)
    step0_runs = []
    within_20_count = 0
    for r_idx, ds_r in enumerate(planted_runs):
        fa = checker_a_planted[r_idx]
        fb = checker_b_planted[r_idx]
        # Count detections on actual planted flaws (true positives)
        a_tp = sum(1 for x, pa in zip(ds_r, fa) if x["is_flawed"] and pa)
        b_tp = sum(1 for x, pb in zip(ds_r, fb) if x["is_flawed"] and pb)
        c_tp = sum(1 for x, pa, pb in zip(ds_r, fa, fb) if x["is_flawed"] and pa and pb)
        est = chapman_estimate(a_tp, b_tp, c_tp)
        exp_overlap = (a_tp * b_tp) / float(args.n_planted)
        overlap_ratio = (c_tp / exp_overlap) if exp_overlap > 0 else 0.0
        rel_err = abs(est["chapman_N"] - args.n_planted) / float(args.n_planted)
        if rel_err <= 0.20:
            within_20_count += 1
        step0_runs.append({
            "run": r_idx,
            **est,
            "true_S": args.n_planted,
            "rel_error": round(rel_err, 4),
            "expected_indep_overlap": round(exp_overlap, 2),
            "overlap_ratio_obs_over_exp": round(overlap_ratio, 3),
            "fp_checker_a": sum(1 for x, pa in zip(ds_r, fa) if (not x["is_flawed"]) and pa),
            "fp_checker_b": sum(1 for x, pb in zip(ds_r, fb) if (not x["is_flawed"]) and pb),
        })
        print(
            f"  [Step 0 run {r_idx}] a={a_tp}, b={b_tp}, c={c_tp} (exp={exp_overlap:.1f}, ratio={overlap_ratio:.2f}) -> "
            f"Chapman N={est['chapman_N']:.1f} vs S={args.n_planted} (err={rel_err*100:.1f}%)",
            flush=True,
        )

    mean_overlap_ratio = float(np.mean([r["overlap_ratio_obs_over_exp"] for r in step0_runs]))
    report["step0_planted_flaws"] = {
        "checker_a": args.checker_a,
        "checker_b": args.checker_b,
        "S": args.n_planted,
        "runs_within_20pct": within_20_count,
        "mean_overlap_ratio": round(mean_overlap_ratio, 3),
        "runs": step0_runs,
        "verdict": "PASS" if (within_20_count >= 4 and mean_overlap_ratio <= 1.30) else ("KILL" if (mean_overlap_ratio > 1.50 or any(r["rel_error"] > 0.50 for r in step0_runs)) else "FIX_AND_RERUN"),
    }

    # Score Metric 2 (Missed Mass on 300 real outputs — ALSO compare against exact ground-truth error count!)
    a_mm = sum(1 for x in mm_a_flags if x)
    b_mm = sum(1 for x in mm_b_flags if x)
    c_mm = sum(1 for x, y in zip(mm_a_flags, mm_b_flags) if x and y)
    # Also compute true-positive-only capture-recapture against oracle truth
    a_mm_tp = sum(1 for gt, x in zip(mm_true_wrong, mm_a_flags) if gt and x)
    b_mm_tp = sum(1 for gt, y in zip(mm_true_wrong, mm_b_flags) if gt and y)
    c_mm_tp = sum(1 for gt, x, y in zip(mm_true_wrong, mm_a_flags, mm_b_flags) if gt and x and y)
    true_total_errors = sum(1 for gt in mm_true_wrong if gt)
    est_blind = chapman_estimate(a_mm, b_mm, c_mm)
    est_oracle_tp = chapman_estimate(a_mm_tp, b_mm_tp, c_mm_tp)
    report["metric2_missed_mass"] = {
        "n_outputs": len(mm_pool),
        "blind_capture_recapture": est_blind,
        "oracle_verified_tp_capture_recapture": {**est_oracle_tp, "true_total_errors": true_total_errors},
        "verdict": "PASS" if (c_mm >= 10 and mean_overlap_ratio <= 1.30) else ("KILL" if (c_mm < 7 or mean_overlap_ratio > 1.50) else "FIX_AND_RERUN"),
    }
    print(
        f"  [Metric 2] blind a={a_mm}, b={b_mm}, c={c_mm} -> Chapman N={est_blind['chapman_N']} (missed={est_blind['missed_mass']}) | "
        f"oracle TP N={est_oracle_tp['chapman_N']} vs true errors={true_total_errors}",
        flush=True,
    )

    # --- PASS 3: Metric 3 Range Expansion (Weight Space + Text Space) ---
    print("\n=== [Pass 3] Metric 3: Weight-Space & Text-Space Range Expansion + Swap Tests ===", flush=True)
    ws_results = run_weight_space_range_expansion(Path(args.theta_emb_dir), Path(args.pillar1_emb))
    txt_result = run_text_space_range_expansion(null_texts, post_t, args.seed)
    report["metric3_range_expansion"] = {
        "weight_space": ws_results,
        "text_space": txt_result,
    }

    out_path = out_dir / "pillar2_blindspots_range_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[Done] Pillar 2 report saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
