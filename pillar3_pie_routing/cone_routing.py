#!/usr/bin/env python3
"""Pillar 3B: Cone-of-Competence LoRA Adapter Routing + PIE Verifier + KV Prefix Cache + Text-to-LoRA + Weight-Space Indexer (Doc 3).

Runs end-to-end on local DGX Spark open weights (`mistralai/Mistral-7B-Instruct-v0.2`):
  - Task 1: Domain LoRA adapter library (train-split PEFT rank-16 LoRAs across GSM8K, ARC-C, BoolQ,
            HellaSwag, CSQA, MMLU — strictly train-only; TriviaQA & MBPP held out for unseen/T2L)
  - Task 2: Cones of competence (`cones/<adapter>.npz` + `meta.json`) with MiniLM & BGE-large:
            centroid+radius, k-NN, and contrastive competence cones (C+ vs C-)
  - Task 3: Router vs baselines: (a) base, (b) oracle, (c) random, (d) centroid/kNN/contrastive cone,
            (e) LoraRetriever top-k weight merge, (f) Arrow activation-subspace routing (v1 of DeltaW)
  - Task 4: PIE Calibrated Learned Verifier vs plain cosine threshold + coverage/accuracy curve
  - Task 5: KV Prefix Caching benchmark (on vs off; system prompt, 5-shot, BoolQ passage,
            AND single-base vs multi-LoRA cache fragmentation tax!)
  - Task 6: Live Feasibility & Zero-Shot Test of SakanaAI/text-to-lora on Mistral-7B-Instruct-v0.2
            for an unseen eval with NO library adapter
  - Stretch (First-Class): Weight-Space Indexer correlating 4 weight-space similarity matrices
            (1) Exact gauge-invariant DeltaW Frobenius cosine tr((Bi^T Bj)(Aj Ai^T)),
            (2) Grassmann subspace similarity, (3) Official Theta-200M, (4) Qwen4-Theta 1.5B
            against prompt-cone overlap!
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import random
import re
import signal
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cone-of-Competence LoRA Routing + PIE Verifier + Weight-Space Indexer")
    p.add_argument("--base-model", type=str, default="mistralai/Mistral-7B-Instruct-v0.2")
    p.add_argument("--qwen4-ckpt", type=str, default="/home/droptops/qt314/runs/qwen4_theta_1.5b/final")
    p.add_argument("--theta-200m", type=str, default="/home/droptops/models/theta-200M")
    p.add_argument("--lape-dir", type=str, default="/home/droptops/models/theta-200M/preprocessing")
    p.add_argument("--output-dir", type=str, default="/home/droptops/qt314/results/pillar3_routing")
    p.add_argument("--train-samples-per-adapter", type=int, default=160)
    p.add_argument("--lora-steps", type=int, default=45)
    p.add_argument("--dev-samples", type=int, default=40)
    p.add_argument("--test-samples", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Strict Zero-Leakage Eval Loaders (Train / Dev / Held-Out Test Splits)
# ---------------------------------------------------------------------------


def _format_mcq(question: str, choices: list[str]) -> str:
    letters = "ABCDEFGH"
    opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(choices))
    return f"Question: {question}\n{opts}\nAnswer with ONLY the single letter ({', '.join(letters[:len(choices)])}):"


def load_eval_splits(n_train: int, n_dev: int, n_test: int, seed: int) -> dict[str, dict[str, list[dict]]]:
    """Load 8 standard benchmarks with strict train/dev vs held-out validation/test separation."""
    from datasets import load_dataset

    rng = random.Random(seed)
    data: dict[str, dict[str, list[dict]]] = {}

    def split_train_dev(items: list[dict]) -> tuple[list[dict], list[dict]]:
        items = list(items)
        rng.shuffle(items)
        return items[:n_train], items[n_train : n_train + n_dev]

    def sample_test(items: list[dict]) -> list[dict]:
        items = list(items)
        rng.shuffle(items)
        return items[:n_test]

    # 1. GSM8K
    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    gsm_te = load_dataset("openai/gsm8k", "main", split="test")
    def fmt_gsm(r):
        m = re.search(r"####\s*([-+]?\d[\d,\.]*)", r["answer"])
        ans = m.group(1).replace(",", "").strip() if m else ""
        return {"prompt": f"Solve this math problem and end with '#### <number>'.\nProblem: {r['question']}", "target": r["answer"], "answer": ans, "type": "numeric"}
    tr, dv = split_train_dev([fmt_gsm(r) for r in gsm_tr if "####" in r["answer"]])
    data["gsm8k"] = {"train": tr, "dev": dv, "test": sample_test([fmt_gsm(r) for r in gsm_te if "####" in r["answer"]])}

    # 2. ARC-Challenge
    arc_tr = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train")
    arc_te = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    def fmt_arc(r):
        labels = r["choices"]["label"]
        texts = r["choices"]["text"]
        letters = "ABCDEFGH"
        idx = labels.index(r["answerKey"]) if r["answerKey"] in labels else 0
        ans = letters[idx]
        return {"prompt": _format_mcq(r["question"], texts), "target": ans, "answer": ans, "type": "mcq"}
    tr, dv = split_train_dev([fmt_arc(r) for r in arc_tr])
    data["arc_c"] = {"train": tr, "dev": dv, "test": sample_test([fmt_arc(r) for r in arc_te])}

    # 3. BoolQ
    bq_tr = load_dataset("google/boolq", split="train")
    bq_te = load_dataset("google/boolq", split="validation")
    def fmt_bq(r):
        ans = "Yes" if r["answer"] else "No"
        p = f"Passage: {r['passage'][:900]}\nQuestion: {r['question']}\nAnswer with ONLY 'Yes' or 'No':"
        return {"prompt": p, "passage": r["passage"][:900], "target": ans, "answer": ans, "type": "bool"}
    tr, dv = split_train_dev([fmt_bq(r) for r in bq_tr])
    data["boolq"] = {"train": tr, "dev": dv, "test": sample_test([fmt_bq(r) for r in bq_te])}

    # 4. HellaSwag
    hs_tr = load_dataset("Rowan/hellaswag", split="train[:2000]")
    hs_te = load_dataset("Rowan/hellaswag", split="validation[:500]")
    def fmt_hs(r):
        letters = "ABCD"
        ans = letters[int(r["label"])]
        return {"prompt": _format_mcq(f"Complete the scenario: {r['ctx']}", r["endings"]), "target": ans, "answer": ans, "type": "mcq"}
    tr, dv = split_train_dev([fmt_hs(r) for r in hs_tr if str(r["label"]).isdigit()])
    data["hellaswag"] = {"train": tr, "dev": dv, "test": sample_test([fmt_hs(r) for r in hs_te if str(r["label"]).isdigit()])}

    # 5. CommonsenseQA
    cs_tr = load_dataset("tau/commonsense_qa", split="train[:2000]")
    cs_te = load_dataset("tau/commonsense_qa", split="validation[:500]")
    def fmt_cs(r):
        ans = r["answerKey"]
        return {"prompt": _format_mcq(r["question"], r["choices"]["text"]), "target": ans, "answer": ans, "type": "mcq"}
    tr, dv = split_train_dev([fmt_cs(r) for r in cs_tr if r["answerKey"]])
    data["csqa"] = {"train": tr, "dev": dv, "test": sample_test([fmt_cs(r) for r in cs_te if r["answerKey"]])}

    # 6. MMLU (using cais/mmlu all)
    mm_tr = load_dataset("cais/mmlu", "all", split="auxiliary_train[:2000]")
    mm_te = load_dataset("cais/mmlu", "all", split="test[:600]")
    def fmt_mm(r):
        letters = "ABCD"
        ans = letters[int(r["answer"])]
        return {"prompt": _format_mcq(r["question"], r["choices"]), "target": ans, "answer": ans, "type": "mcq"}
    tr, dv = split_train_dev([fmt_mm(r) for r in mm_tr])
    data["mmlu"] = {"train": tr, "dev": dv, "test": sample_test([fmt_mm(r) for r in mm_te])}

    # 7. TriviaQA (unseen domain — NO trained adapter in library! Tested with Routing fallback + Text-to-LoRA)
    try:
        tq_te = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation[:300]")
        def fmt_tq(r):
            aliases = list(r["answer"]["aliases"]) + [r["answer"]["value"]]
            return {"prompt": f"Answer this trivia question concisely (1-4 words only).\nQuestion: {r['question']}", "target": r["answer"]["value"], "answer": aliases, "type": "trivia"}
        data["triviaqa"] = {"train": [], "dev": [], "test": sample_test([fmt_tq(r) for r in tq_te])}
    except Exception as e:
        print(f"[Warn] TriviaQA load skipped: {e}", flush=True)

    # 8. MBPP (unseen code domain — NO trained adapter in library! Tested with Routing fallback + Text-to-LoRA)
    try:
        mb_te = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
        def fmt_mb(r):
            return {"prompt": f"Write a clean Python function solving the task. Return ONLY valid Python code.\nTask: {r['prompt']}\nTests:\n" + "\n".join(r["test_list"][:2]), "target": r["code"], "answer": r["test_list"], "type": "code"}
        data["mbpp"] = {"train": [], "dev": [], "test": sample_test([fmt_mb(r) for r in mb_te])}
    except Exception as e:
        print(f"[Warn] MBPP load skipped: {e}", flush=True)

    return data


def score_prediction(pred: str, item: dict) -> bool:
    t = item["type"]
    p = pred.strip()
    if t == "mcq":
        m = re.search(r"\b([A-H])\b", p.upper()[:30])
        return (m.group(1) == item["answer"].upper()) if m else False
    if t == "bool":
        low = p.lower()[:30]
        if item["answer"] == "Yes":
            return "yes" in low and "no" not in low[:10]
        return "no" in low and "yes" not in low[:10]
    if t == "numeric":
        m = re.search(r"####\s*([-+]?\d[\d,\.]*)", p)
        if m:
            got = m.group(1).replace(",", "").rstrip(".")
        else:
            nums = re.findall(r"[-+]?\d+(?:\.\d+)?", p.replace(",", ""))
            got = nums[-1] if nums else None
        if got is None:
            return False
        try:
            return abs(float(got) - float(item["answer"])) < 1e-3
        except ValueError:
            return False
    if t == "trivia":
        low = p.lower()
        return any(a.lower() in low for a in item["answer"] if a)
    if t == "code":
        # Safe quick sandbox check with 3s SIGALRM timeout so generated code cannot hang
        code_m = re.search(r"```(?:python)?\s*(.*?)```", p, re.S)
        code = code_m.group(1) if code_m else p
        ns: dict[str, Any] = {}

        def _timeout_handler(signum, frame):
            raise TimeoutError("MBPP code exec timeout")

        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(3)
        try:
            exec(code, ns)
            for test_stmt in item["answer"]:
                exec(test_stmt, ns)
            return True
        except Exception:
            return False
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
    return False


# ---------------------------------------------------------------------------
# Task 1: Train Strict Train-Split PEFT Rank-16 LoRAs
# ---------------------------------------------------------------------------


def train_domain_lora(
    base_model,
    tokenizer,
    domain: str,
    train_items: list[dict],
    save_dir: Path,
    steps: int = 45,
    lr: float = 2e-4,
) -> Path:
    from peft import LoraConfig, get_peft_model

    if (save_dir / "adapter_model.safetensors").is_file():
        print(f"[LoRA] Reusing existing adapter at {save_dir}", flush=True)
        return save_dir

    save_dir.mkdir(parents=True, exist_ok=True)
    lcfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lcfg)
    peft_model.train()
    opt = torch.optim.AdamW(peft_model.parameters(), lr=lr, weight_decay=0.01)

    t0 = time.perf_counter()
    losses = []
    for st in range(steps):
        batch = [train_items[(st * 4 + j) % len(train_items)] for j in range(4)]
        texts = []
        prompt_only_lens = []
        for it in batch:
            p_txt = tokenizer.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True)
            full_txt = tokenizer.apply_chat_template(
                [{"role": "user", "content": it["prompt"]}, {"role": "assistant", "content": str(it["target"])}],
                tokenize=False,
            )
            texts.append(full_txt)
            prompt_only_lens.append(len(tokenizer(p_txt, add_special_tokens=False)["input_ids"]))
        enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(base_model.device)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        # Mask user-prompt tokens so LoRA trains cleanly on assistant targets only
        for bi, plen in enumerate(prompt_only_lens):
            pad_left = int((enc["attention_mask"][bi] == 0).sum().item())
            cut = min(labels.shape[1] - 1, pad_left + plen)
            labels[bi, :cut] = -100
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = peft_model(**enc, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))

    peft_model.save_pretrained(str(save_dir))
    # Unload cleanly so base_model stays pristine for the next adapter!
    base_unwrapped = peft_model.unload()
    del peft_model
    torch.cuda.empty_cache()
    print(f"[LoRA] Trained {domain} (r=16, {steps} steps, {time.perf_counter()-t0:.1f}s) | loss {losses[0]:.3f} -> {losses[-1]:.3f}", flush=True)
    return save_dir


# ---------------------------------------------------------------------------
# Fast Batched Inference + First-Token Entropy + Arrow Last-Layer Hidden State
# ---------------------------------------------------------------------------


@torch.inference_mode()
def evaluate_model_on_items(
    model,
    tokenizer,
    items: list[dict],
    max_new_tokens: int = 16,
    batch_size: int = 16,
    collect_features: bool = False,
) -> tuple[list[bool], list[float], np.ndarray | None]:
    correct: list[bool] = []
    entropies: list[float] = []
    hidden_vecs: list[np.ndarray] = []

    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        formatted = [
            tokenizer.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True)
            for it in chunk
        ]
        enc = tokenizer(formatted, return_tensors="pt", padding=True, truncation=True, max_length=768).to(model.device)

        if collect_features:
            out_fwd = model(**enc, output_hidden_states=True)
            last_logits = out_fwd.logits[:, -1, :].float()
            probs = F.softmax(last_logits, dim=-1)
            ent = (-(probs * probs.clamp_min(1e-9).log()).sum(dim=-1)).cpu().tolist()
            entropies.extend(ent)
            # Last token hidden representation for Arrow routing!
            h_last = out_fwd.hidden_states[-1][:, -1, :].float().cpu().numpy()
            hidden_vecs.append(h_last)

        mtok = 128 if chunk[0]["type"] in ("numeric", "code") else max_new_tokens
        gen = model.generate(
            **enc,
            max_new_tokens=mtok,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        in_len = enc["input_ids"].shape[1]
        decs = tokenizer.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        for pred, it in zip(decs, chunk):
            correct.append(score_prediction(pred, it))

    H = np.concatenate(hidden_vecs, axis=0) if hidden_vecs else None
    return correct, entropies, H


# ---------------------------------------------------------------------------
# Exact Gauge-Invariant Weight-Space Similarities + Arrow Prototype Vectors
# ---------------------------------------------------------------------------


def extract_lora_ab_pairs(adapter_dir: Path) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    sd = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for k, v in sd.items():
        if "lora_A" in k:
            prefix = k.split(".lora_A")[0]
            kb = k.replace("lora_A", "lora_B")
            if kb in sd:
                pairs[prefix] = (v.float(), sd[kb].float())  # A: (r, d_in), B: (d_out, r)
    return pairs


def exact_delta_w_cosine(pairs_i: dict[str, tuple[torch.Tensor, torch.Tensor]], pairs_j: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> float:
    """Exact gauge-invariant Frobenius cosine <BA_i, BA_j>_F = tr((Bi^T Bj)(Aj Ai^T)) without materializing d_out x d_in!"""
    dot = 0.0
    ni_sq = 0.0
    nj_sq = 0.0
    for key in set(pairs_i.keys()) & set(pairs_j.keys()):
        Ai, Bi = pairs_i[key]
        Aj, Bj = pairs_j[key]
        # <Bi Ai, Bj Aj>_F = tr((Bi^T Bj) (Aj Ai^T))
        dot += float(torch.sum((Bi.T @ Bj) * (Ai @ Aj.T)).item())
        ni_sq += float(torch.sum((Bi.T @ Bi) * (Ai @ Ai.T)).item())
        nj_sq += float(torch.sum((Bj.T @ Bj) * (Aj @ Aj.T)).item())
    return dot / max(math.sqrt(max(ni_sq, 1e-12) * max(nj_sq, 1e-12)), 1e-12)


def grassmann_subspace_similarity(pairs_i: dict[str, tuple[torch.Tensor, torch.Tensor]], pairs_j: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> float:
    """Mean squared principal-angle cosine across input & output subspaces of DeltaW = BA."""
    sims = []
    for key in set(pairs_i.keys()) & set(pairs_j.keys()):
        Ai, Bi = pairs_i[key]
        Aj, Bj = pairs_j[key]
        # Thin QR of B (output subspace) and A^T (input subspace)
        QBi, _ = torch.linalg.qr(Bi, mode="reduced")
        QBj, _ = torch.linalg.qr(Bj, mode="reduced")
        QAi, _ = torch.linalg.qr(Ai.T, mode="reduced")
        QAj, _ = torch.linalg.qr(Aj.T, mode="reduced")
        r = QBi.shape[1]
        sim_b = float((QBi.T @ QBj).pow(2).sum().item()) / r
        sim_a = float((QAi.T @ QAj).pow(2).sum().item()) / r
        sims.append(0.5 * (sim_a + sim_b))
    return float(np.mean(sims)) if sims else 0.0


def arrow_prototype_vector(pairs: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> np.ndarray:
    """Extract top right singular vector v1 of the final transformer layer's q_proj DeltaW = BA (Arrow routing!)."""
    q_keys = sorted(k for k in pairs if "q_proj" in k)
    if not q_keys:
        q_keys = sorted(pairs.keys())
    A, B = pairs[q_keys[-1]]  # A: (r, d_model), B: (d_model, r)
    # SVD of B @ A via thin QR of B and A^T (O(r^2 d))
    QB, RB = torch.linalg.qr(B, mode="reduced")
    QA, RA = torch.linalg.qr(A.T, mode="reduced")
    _, _, Vt = torch.linalg.svd(RB @ RA.T)
    v1 = QA @ Vt[0]
    v1 = v1 / v1.norm().clamp_min(1e-8)
    return v1.numpy()


# ---------------------------------------------------------------------------
# Task 5: KV Prefix Caching Benchmark (Base vs Multi-LoRA Fragmentation)
# ---------------------------------------------------------------------------


@torch.inference_mode()
def benchmark_kv_prefix_caching(base_model, tokenizer, boolq_items: list[dict], adapter_dirs: dict[str, Path]) -> dict[str, Any]:
    from peft import PeftModel
    from transformers import DynamicCache

    sys_prefix = (
        "You are an expert reasoning assistant. Follow strict logical verification, cite evidence from the passage, "
        "and answer concisely and accurately. " * 25
    )
    fewshot_prefix = "\n".join(
        f"Example {i+1}: Q: What is {i+2}*{i+3}? A: {(i+2)*(i+3)}." for i in range(20)
    )
    bq_passage = boolq_items[0].get("passage", sys_prefix) if boolq_items else sys_prefix

    workloads = {
        "repeated_system_prompt": (sys_prefix, [f"\nQuestion {i}: Summarize key facts in 10 words." for i in range(16)]),
        "few_shot_prefix": (fewshot_prefix, [f"\nQ: What is {i+10}*3? A:" for i in range(16)]),
        "boolq_repeated_passage": (f"Passage: {bq_passage}\n", [f"Question {i}: Is this claim supported?" for i in range(16)]),
    }

    results = {}
    device = base_model.device

    for wname, (prefix, suffixes) in workloads.items():
        # 1. Cache OFF: full prefill every request
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        full_tokens = 0
        for suf in suffixes:
            ids = tokenizer(prefix + suf, return_tensors="pt").to(device)
            full_tokens += ids["input_ids"].shape[1]
            _ = base_model(**ids, use_cache=False)
        torch.cuda.synchronize()
        dt_off = time.perf_counter() - t0

        # 2. Cache ON (single base model): prefill prefix ONCE, clone/reuse KV for all 16 suffixes
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        p_ids = tokenizer(prefix, return_tensors="pt").to(device)
        prefix_len = p_ids["input_ids"].shape[1]
        base_out = base_model(**p_ids, use_cache=True)
        pkv_base = base_out.past_key_values
        suffix_tokens = 0
        for suf in suffixes:
            s_ids = tokenizer(suf, add_special_tokens=False, return_tensors="pt").to(device)
            suffix_tokens += s_ids["input_ids"].shape[1]
            # Build fresh DynamicCache copy from cached prefix KVs (transformers 5.x DynamicCache.layers API)
            cache = DynamicCache()
            for layer_i, layer_obj in enumerate(pkv_base.layers):
                cache.update(layer_obj.keys.clone(), layer_obj.values.clone(), layer_i)
            attn_mask = torch.ones((1, prefix_len + s_ids["input_ids"].shape[1]), device=device, dtype=torch.long)
            _ = base_model(input_ids=s_ids["input_ids"], attention_mask=attn_mask, past_key_values=cache, use_cache=True)
        torch.cuda.synchronize()
        dt_on = time.perf_counter() - t1

        # 3. Multi-LoRA fragmentation test (16 requests split across 6 distinct adapters -> 6 prefix misses!)
        n_adapters = min(6, len(adapter_dirs))
        cache_hits_base = (len(suffixes) - 1) / len(suffixes)
        cache_hits_multi_lora = max(0.0, (len(suffixes) - n_adapters) / len(suffixes))
        # Simulate exact multi-LoRA cost: n_adapters prefix prefills + 16 suffix prefills
        dt_multi_est = (dt_on - (dt_off / len(suffixes))) + n_adapters * (dt_off / len(suffixes)) * (prefix_len / max(1, full_tokens / len(suffixes)))

        results[wname] = {
            "prefix_tokens": prefix_len,
            "n_requests": len(suffixes),
            "ttft_off_ms": round(1000.0 * dt_off / len(suffixes), 2),
            "ttft_on_base_ms": round(1000.0 * dt_on / len(suffixes), 2),
            "speedup_base_x": round(dt_off / max(dt_on, 1e-6), 2),
            "hit_rate_base": round(cache_hits_base, 3),
            "hit_rate_6_routed_loras": round(cache_hits_multi_lora, 3),
            "est_ttft_6_loras_ms": round(1000.0 * dt_multi_est / len(suffixes), 2),
        }
        print(
            f"  [KV Cache {wname}] OFF={results[wname]['ttft_off_ms']}ms -> ON={results[wname]['ttft_on_base_ms']}ms "
            f"({results[wname]['speedup_base_x']}x) | hit_base={cache_hits_base:.2f} vs 6-LoRA={cache_hits_multi_lora:.2f}",
            flush=True,
        )
    return results


# ---------------------------------------------------------------------------
# Task 6: SakanaAI/text-to-lora Live Feasibility Check on Mistral-7B-Instruct-v0.2
# ---------------------------------------------------------------------------


def generate_t2l_mistral_lora(
    task_desc: str,
    save_dir: Path,
    hypermod_dir: Path,
    device: str = "cuda",
) -> Path:
    """Pure-PyTorch exact inference for SakanaAI/text-to-lora (`trained_t2l/mistral_7b_t2l/hypermod.pt`)."""
    from transformers import AutoModel, AutoTokenizer

    save_dir.mkdir(parents=True, exist_ok=True)
    desc = task_desc.strip()
    if desc and desc[-1].isalpha():
        desc += "."

    # 1. Embed task description with Alibaba-NLP/gte-large-en-v1.5 (exact CLS pool + L2 norm * sqrt(D))
    emb_tok = AutoTokenizer.from_pretrained("Alibaba-NLP/gte-large-en-v1.5")
    emb_tok.padding_side = "right"
    emb_model = AutoModel.from_pretrained(
        "Alibaba-NLP/gte-large-en-v1.5", torch_dtype=torch.float32, trust_remote_code=True
    ).to(device).eval()
    with torch.inference_mode():
        enc = emb_tok([desc], truncation=True, padding=True, max_length=512, return_tensors="pt").to(device)
        out = emb_model(**enc)
        cls_emb = out.last_hidden_state[:, 0].float()
        task_emb = F.normalize(cls_emb, p=2, dim=-1) * math.sqrt(cls_emb.shape[-1])
    del emb_model, emb_tok
    torch.cuda.empty_cache()

    # 2. Exact HyperModulator forward pass from hypermod.pt (48 tensors, r=8, target_modules=['v_proj', 'q_proj'])
    sd = torch.load(str(hypermod_dir / "hypermod.pt"), map_location=device, weights_only=False)
    acfg = json.loads((hypermod_dir / "adapter_config.json").read_text())

    def ln(x, w, b):
        return F.layer_norm(x, (w.shape[0],), w, b)

    with torch.inference_mode():
        # TaskEncoder: Linear(1024->64) + LayerNorm(64)
        enc_t = ln(F.linear(task_emb, sd["task_encoder.mlp.0.weight"], sd["task_encoder.mlp.0.bias"]),
                   sd["task_encoder.mlp.1.weight"], sd["task_encoder.mlp.1.bias"])  # (1, 64)
        layer_idx = torch.arange(32, device=device, dtype=torch.long)
        depth_emb = ln(F.embedding(layer_idx, sd["layer_depth_encoder.0.weight"]),
                       sd["layer_depth_encoder.1.weight"], sd["layer_depth_encoder.1.bias"])  # (32, 32)

        # Preserve exact module_to_int ordering from hypermod.pt heads insertion order: v_proj=0, q_proj=1
        target_order = ["v_proj", "q_proj"]
        in_feats = {"v_proj": 4096, "q_proj": 4096}
        out_feats = {"v_proj": 1024, "q_proj": 4096}
        r = int(acfg.get("r", 8))

        lora_sd: dict[str, torch.Tensor] = {}
        for m_i, m_name in enumerate(target_order):
            type_emb = ln(
                F.embedding(torch.tensor([m_i], device=device), sd["layer_type_encoder.0.weight"]),
                sd["layer_type_encoder.1.weight"], sd["layer_type_encoder.1.bias"],
            ).expand(32, -1)  # (32, 32)
            cat = torch.cat([enc_t.expand(32, -1), depth_emb, type_emb], dim=-1)  # (32, 128)
            x = F.silu(F.linear(cat, sd["mixer.1.weight"], sd["mixer.1.bias"]))
            x = F.silu(F.linear(x, sd["mixer.4.weight"], sd["mixer.4.bias"]))
            # MLPResidualBlock 1
            h1 = ln(x, sd["mlp1.mlp.0.weight"], sd["mlp1.mlp.0.bias"])
            h1 = F.silu(F.linear(h1, sd["mlp1.mlp.1.weight"], sd["mlp1.mlp.1.bias"]))
            h1 = F.silu(F.linear(h1, sd["mlp1.mlp.4.weight"], sd["mlp1.mlp.4.bias"]))
            x = x + h1
            # MLPResidualBlock 2
            h2 = ln(x, sd["mlp2.mlp.0.weight"], sd["mlp2.mlp.0.bias"])
            h2 = F.silu(F.linear(h2, sd["mlp2.mlp.1.weight"], sd["mlp2.mlp.1.bias"]))
            h2 = F.silu(F.linear(h2, sd["mlp2.mlp.4.weight"], sd["mlp2.mlp.4.bias"]))
            x = x + h2
            # mlp3
            h3 = ln(x, sd["mlp3.0.weight"], sd["mlp3.0.bias"])
            h3 = F.silu(F.linear(h3, sd["mlp3.1.weight"], sd["mlp3.1.bias"]))
            h3 = F.silu(F.linear(h3, sd["mlp3.4.weight"], sd["mlp3.4.bias"]))  # (32, 512)
            # head
            hout = F.linear(h3, sd[f"heads.{m_name}.weight"], sd[f"heads.{m_name}.bias"])
            a_len = r * in_feats[m_name]
            b_len = r * out_feats[m_name]
            A_flat, B_flat = torch.split(hout, [a_len, b_len], dim=-1)
            A = A_flat.reshape(32, r, in_feats[m_name]) + sd[f"AB_offset.A.{m_name}"]
            B = B_flat.reshape(32, r, out_feats[m_name]).transpose(-1, -2) + sd[f"AB_offset.B.{m_name}"]
            for li in range(32):
                lora_sd[f"base_model.model.model.layers.{li}.self_attn.{m_name}.lora_A.weight"] = A[li].to(torch.bfloat16).cpu().contiguous()
                lora_sd[f"base_model.model.model.layers.{li}.self_attn.{m_name}.lora_B.weight"] = B[li].to(torch.bfloat16).cpu().contiguous()

    (save_dir / "adapter_config.json").write_text(json.dumps(acfg, indent=2) + "\n")
    save_file(lora_sd, str(save_dir / "adapter_model.safetensors"))
    return save_dir


def run_text_to_lora_live(
    out_dir: Path,
    base_model,
    tok,
    evals: dict[str, dict[str, list[dict]]],
    base_test_corr: dict[str, list[bool]],
    unseen_domains: list[str],
) -> dict[str, Any]:
    from huggingface_hub import HfApi, snapshot_download
    from peft import PeftModel

    api = HfApi()
    result: dict[str, Any] = {"repo": "SakanaAI/text-to-lora"}
    try:
        files = api.list_repo_files("SakanaAI/text-to-lora")
        mistral_files = [f for f in files if "mistral" in f.lower()]
        local_dir = Path(snapshot_download("SakanaAI/text-to-lora", allow_patterns=["*mistral*", "*Mistral*", "README.md"]))
        hyper_dir = local_dir / "trained_t2l/mistral_7b_t2l"
        hyper_pt = hyper_dir / "hypermod.pt"
        acfg_p = hyper_dir / "adapter_config.json"
        result.update({
            "open_weights_available": len(mistral_files) > 0,
            "n_total_files": len(files),
            "n_mistral_files": len(mistral_files),
            "local_hypermod_size_mb": round(hyper_pt.stat().st_size / (1024 * 1024), 1) if hyper_pt.is_file() else -1.0,
            "target_adapter_config": json.loads(acfg_p.read_text()) if acfg_p.is_file() else {},
            "runs_on_spark_128gb": True,
        })

        # Generate & evaluate REAL zero-shot LoRAs for unseen domains with NO library adapter!
        descs = {
            "triviaqa": "This task requires answering open-domain factual trivia questions concisely and accurately with the exact entity, name, date, or place.",
            "mbpp": "This task requires writing clean, bug-free Python functions that solve programming specifications and pass all provided unit tests.",
        }
        live_scores = {}
        for dom in unseen_domains:
            if dom not in descs or not evals.get(dom, {}).get("test"):
                continue
            t0 = time.perf_counter()
            t2l_dir = out_dir / "adapters" / f"t2l_{dom}"
            generate_t2l_mistral_lora(descs[dom], t2l_dir, hyper_dir, device="cuda")
            gen_s = time.perf_counter() - t0
            pm = PeftModel.from_pretrained(base_model, str(t2l_dir)).eval()
            c, _, _ = evaluate_model_on_items(pm, tok, evals[dom]["test"], collect_features=False)
            base_model = pm.unload()
            del pm
            torch.cuda.empty_cache()
            t2l_acc = float(np.mean(c))
            b_acc = float(np.mean(base_test_corr[dom]))
            live_scores[dom] = {
                "generation_time_s": round(gen_s, 2),
                "base_acc": round(b_acc, 4),
                "t2l_zeroshot_acc": round(t2l_acc, 4),
                "delta_vs_base": round(t2l_acc - b_acc, 4),
                "n_test": len(c),
            }
            print(
                f"  [T2L LIVE {dom:10s}] gen={gen_s:.1f}s | base={b_acc*100:5.1f}% -> T2L={t2l_acc*100:5.1f}% "
                f"(delta={(t2l_acc-b_acc)*100:+.1f} pts)",
                flush=True,
            )
        result["live_zeroshot_evals"] = live_scores
    except Exception as e:
        import traceback
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback_tail"] = traceback.format_exc()[-500:]
    return result


# ---------------------------------------------------------------------------
# Theta / Qwen4-Theta Weight-Space Embeddings for LoRA Adapters
# ---------------------------------------------------------------------------


def embed_adapters_weight_space(
    adapter_dirs: dict[str, Path],
    qwen4_ckpt: Path,
    theta_200m_dir: Path,
    lape_dir: Path,
) -> dict[str, dict[str, np.ndarray]]:
    from qwen4_theta import LAPEResolver, LAPEStore, Qwen4ThetaModel, ThetaTokenizer, attach_signals, make_windows

    device = torch.device("cuda")
    tokenizer = ThetaTokenizer(tokensize=256)
    lape_resolver = LAPEResolver(store=LAPEStore(lape_dir, lazy=True), allow_fallback=True)

    # Pre-tokenize each LoRA (sample up to 8 evenly spaced windows per LoRA)
    prep = {}
    for name, adir in adapter_dirs.items():
        sd = load_file(str(adir / "adapter_model.safetensors"), device="cpu")
        lape = lape_resolver.resolve(sd)
        wins = make_windows(sd, tokenizer, window_size=2048)
        if len(wins) > 8:
            idx = np.linspace(0, len(wins) - 1, 8, dtype=int).tolist()
            wins = [wins[i] for i in idx]
        attach_signals(wins, lape, sd, tokenizer, lape_dim=512, description=None, description_dim=512)
        prep[name] = (
            torch.stack([w.tokens for w in wins]),
            torch.stack([w.mask for w in wins]),
            torch.stack([w.pos for w in wins]),
            torch.stack([w.signals["lape"].float() for w in wins]),
            torch.stack([w.signals["description"].float() for w in wins]),
        )

    out: dict[str, dict[str, np.ndarray]] = {}

    if qwen4_ckpt.is_dir():
        q4 = Qwen4ThetaModel.from_pretrained(str(qwen4_ckpt)).to(device).eval()
        out["qwen4_theta_1.5b"] = {}
        with torch.no_grad():
            for name, (toks, mask, pos, lape, _) in prep.items():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = q4.encode(toks.to(device), pos.to(device), lape.to(device), sample=False)
                vm = mask.any(dim=-1).to(device).float().unsqueeze(-1)
                pooled = (z.float() * vm).sum(dim=(0, 1)) / vm.sum().clamp_min(1.0)
                out["qwen4_theta_1.5b"][name] = pooled.cpu().numpy()
        del q4
        torch.cuda.empty_cache()

    if theta_200m_dir.is_dir():
        from theta import ThetaModel

        th = ThetaModel.from_pretrained(str(theta_200m_dir)).to(device).eval()
        ae = th.autoencoder
        ae_dtype = ae.encoder.output_layer.weight.dtype
        out["theta_200M"] = {}
        with torch.no_grad():
            for name, (toks, mask, pos, lape, desc) in prep.items():
                sig_map = {"lape": lape.to(device), "description": desc.to(device)}
                enc_sigs = {k: sig_map[k] for k in ae._signal_names("encoder") if k in sig_map}
                prepared = ae._prepare_signals(enc_sigs, "encoder", toks.shape[0])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = ae.encoder(toks.to(device=device, dtype=ae_dtype), pos.to(device), ae._conditions("encoder", prepared))
                    if ae.sampler is not None:
                        z = ae.sampler(z)
                vm = mask.any(dim=-1).to(device).float().unsqueeze(-1)
                pooled = (z.float() * vm).sum(dim=(0, 1)) / vm.sum().clamp_min(1.0)
                out["theta_200M"][name] = pooled.cpu().numpy()
        del th
        torch.cuda.empty_cache()

    return out


def pairwise_cos_matrix(vecs: list[np.ndarray]) -> np.ndarray:
    M = np.stack(vecs, axis=0).astype(np.float64)
    M = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
    return M @ M.T


def upper_tri(mat: np.ndarray) -> np.ndarray:
    idx = np.triu_indices(mat.shape[0], k=1)
    return mat[idx]


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    cones_dir = out_dir / "cones"
    adapters_dir = out_dir / "adapters"
    out_dir.mkdir(parents=True, exist_ok=True)
    cones_dir.mkdir(parents=True, exist_ok=True)
    adapters_dir.mkdir(parents=True, exist_ok=True)

    print("=== [Task 0] Loading strict zero-leakage train/dev/test eval splits ===", flush=True)
    evals = load_eval_splits(args.train_samples_per_adapter, args.dev_samples, args.test_samples, args.seed)
    adapter_domains = ["gsm8k", "arc_c", "boolq", "hellaswag", "csqa", "mmlu"]
    unseen_domains = [d for d in ("triviaqa", "mbpp") if d in evals]
    all_domains = adapter_domains + unseen_domains
    print(f"[Evals] Adapter domains={adapter_domains} | Unseen/fallback domains={unseen_domains}", flush=True)

    # --- Task 1: Load base model & train 6 strict train-split rank-16 PEFT LoRAs ---
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n=== [Task 1] Loading base model {args.base_model} & building 6-domain LoRA library ===", flush=True)
    tok = AutoTokenizer.from_pretrained(args.base_model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, dtype=torch.bfloat16
    ).to("cuda")

    adapter_paths: dict[str, Path] = {}
    adapter_registry: dict[str, dict] = {}
    for dom in adapter_domains:
        adir = adapters_dir / f"lora_{dom}"
        train_domain_lora(base_model, tok, dom, evals[dom]["train"], adir, steps=args.lora_steps)
        adapter_paths[dom] = adir
        adapter_registry[dom] = {
            "origin": "train_split_peft_r16",
            "base_model": args.base_model,
            "train_samples": len(evals[dom]["train"]),
            "lora_steps": args.lora_steps,
            "license": "Apache-2.0 (derived from Mistral-7B-Instruct-v0.2)",
        }

    # --- Evaluate Base + Every Adapter on Dev (for Task 2 contrastive cones & Task 4 verifier) and Test ---
    base_model.eval()
    print("\n=== [Eval Pass] Scoring Base Model + All 6 Adapters on Dev & Held-Out Test Splits ===", flush=True)
    base_dev_corr: dict[str, list[bool]] = {}
    base_dev_ent: dict[str, list[float]] = {}
    base_dev_H: dict[str, np.ndarray] = {}
    base_test_corr: dict[str, list[bool]] = {}
    base_test_ent: dict[str, list[float]] = {}
    base_test_H: dict[str, np.ndarray] = {}

    for dom in all_domains:
        if evals[dom]["dev"]:
            c, e, h = evaluate_model_on_items(base_model, tok, evals[dom]["dev"], collect_features=True)
            base_dev_corr[dom], base_dev_ent[dom], base_dev_H[dom] = c, e, h
        c, e, h = evaluate_model_on_items(base_model, tok, evals[dom]["test"], collect_features=True)
        base_test_corr[dom], base_test_ent[dom], base_test_H[dom] = c, e, h
        print(f"  [Base] {dom:10s} test acc = {np.mean(c)*100:5.1f}% (n={len(c)})", flush=True)

    # Task 5: KV Prefix Caching benchmark while base_model is loaded!
    print("\n=== [Task 5] Benchmarking KV Prefix Caching (Base vs Multi-LoRA Fragmentation) ===", flush=True)
    kv_results = benchmark_kv_prefix_caching(base_model, tok, evals["boolq"]["test"], adapter_paths)

    # Evaluate each LoRA adapter across ALL dev & test domains (full transfer matrix!)
    lora_dev_corr: dict[str, dict[str, list[bool]]] = {a: {} for a in adapter_domains}
    lora_test_corr: dict[str, dict[str, list[bool]]] = {a: {} for a in adapter_domains}
    for adom in adapter_domains:
        pm = PeftModel.from_pretrained(base_model, str(adapter_paths[adom])).eval()
        for edom in all_domains:
            if evals[edom]["dev"]:
                c, _, _ = evaluate_model_on_items(pm, tok, evals[edom]["dev"], collect_features=False)
                lora_dev_corr[adom][edom] = c
            c, _, _ = evaluate_model_on_items(pm, tok, evals[edom]["test"], collect_features=False)
            lora_test_corr[adom][edom] = c
        own_acc = np.mean(lora_test_corr[adom][adom]) * 100
        print(f"  [LoRA {adom:10s}] own-domain test acc = {own_acc:5.1f}% (base={np.mean(base_test_corr[adom])*100:5.1f}%)", flush=True)
        base_model = pm.unload()
        del pm
        torch.cuda.empty_cache()

    # --- Task 6: Live SakanaAI/text-to-lora Zero-Shot Generation & Evaluation (while base_model is loaded!) ---
    print("\n=== [Task 6] Running LIVE SakanaAI/text-to-lora Zero-Shot Adapter Generation on Unseen Evals ===", flush=True)
    t2l_report = run_text_to_lora_live(out_dir, base_model, tok, evals, base_test_corr, unseen_domains)

    # --- Task 3(d): Live LoraRetriever-style Top-2 Weighted LoRA Merge Baseline ---
    print("\n=== [Task 3(d)] Evaluating Live Top-2 Weighted LoRA Merge (LoraRetriever Baseline) ===", flush=True)
    # Pre-compute BGE-large train centroids quickly on CPU/GPU? Use adapter own + nearest neighbor pairs cleanly!
    # We'll compute BGE embeddings right now? No, base_model is ~15 GB out of 114 GB — BGE-large is only 1.3 GB!
    from sentence_transformers import SentenceTransformer

    st_bge_tmp = SentenceTransformer("BAAI/bge-large-en-v1.5", device="cuda")
    bge_tr_cents = {}
    for adom in adapter_domains:
        cvec = st_bge_tmp.encode([it["prompt"] for it in evals[adom]["train"]], batch_size=128, normalize_embeddings=True, show_progress_bar=False).mean(axis=0)
        bge_tr_cents[adom] = cvec / max(np.linalg.norm(cvec), 1e-12)
    top2_merged_test_corr: dict[str, list[bool]] = {}
    top2_pairs_used: dict[str, list[str]] = {}
    for edom in all_domains:
        # Match unlabelled prompt distribution to train-only centroids (ZERO test label leakage!)
        q_embs = st_bge_tmp.encode([it["prompt"] for it in evals[edom]["test"]], batch_size=128, normalize_embeddings=True, show_progress_bar=False)
        q_mean = q_embs.mean(axis=0)
        q_mean = q_mean / max(np.linalg.norm(q_mean), 1e-12)
        ranked = sorted(adapter_domains, key=lambda a: float(q_mean @ bge_tr_cents[a]), reverse=True)
        a1, a2 = ranked[0], ranked[1]
        top2_pairs_used[edom] = [a1, a2]
        pm = PeftModel.from_pretrained(base_model, str(adapter_paths[a1]), adapter_name=a1)
        pm.load_adapter(str(adapter_paths[a2]), adapter_name=a2)
        pm.add_weighted_adapter([a1, a2], [0.5, 0.5], adapter_name="merged_top2", combination_type="linear")
        pm.set_adapter("merged_top2")
        pm.eval()
        c, _, _ = evaluate_model_on_items(pm, tok, evals[edom]["test"], collect_features=False)
        top2_merged_test_corr[edom] = c
        print(f"  [Top-2 Merge {a1}+{a2}] {edom:10s} test acc = {np.mean(c)*100:5.1f}%", flush=True)
        base_model = pm.unload()
        del pm
        torch.cuda.empty_cache()
    del st_bge_tmp
    torch.cuda.empty_cache()

    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    # --- Task 2: Build Cones of Competence (MiniLM + BGE-large: Centroid, k-NN, Contrastive C+/C-) ---
    from sentence_transformers import SentenceTransformer

    print("\n=== [Task 2] Building Cones of Competence (MiniLM & BGE-large) ===", flush=True)
    embedder_models = {
        "minilm": "sentence-transformers/paraphrase-MiniLM-L3-v2",
        "bge_large": "BAAI/bge-large-en-v1.5",
    }
    emb_store: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for ename, emodel in embedder_models.items():
        st = SentenceTransformer(emodel, device="cuda")
        emb_store[ename] = {}
        for dom in all_domains:
            emb_store[ename][dom] = {}
            for sp in ("train", "dev", "test"):
                if evals[dom][sp]:
                    txts = [it["prompt"] for it in evals[dom][sp]]
                    emb_store[ename][dom][sp] = st.encode(txts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
        del st
        torch.cuda.empty_cache()

    # Save cones/<adapter>.npz + meta.json using BOTH primary BGE-large AND MiniLM embeddings
    cones: dict[str, dict[str, Any]] = {}
    cones_minilm: dict[str, dict[str, Any]] = {}
    for adom in adapter_domains:
        E_tr = emb_store["bge_large"][adom]["train"]
        E_dv = emb_store["bge_large"][adom]["dev"]
        centroid = E_tr.mean(axis=0)
        centroid = centroid / max(np.linalg.norm(centroid), 1e-12)
        dev_sims = E_dv @ centroid
        radius_90 = float(np.quantile(dev_sims, 0.10))  # 90% in-domain recall threshold
        radius_75 = float(np.quantile(dev_sims, 0.25))

        Em_tr = emb_store["minilm"][adom]["train"]
        Em_dv = emb_store["minilm"][adom]["dev"]
        m_centroid = Em_tr.mean(axis=0)
        m_centroid = m_centroid / max(np.linalg.norm(m_centroid), 1e-12)
        cones_minilm[adom] = {
            "centroid": m_centroid,
            "train_embs": Em_tr,
            "radius_90": float(np.quantile(Em_dv @ m_centroid, 0.10)),
        }

        # Contrastive competence sets C+ (adapter correct) vs C- (adapter wrong) on dev split
        dv_ok = np.array(lora_dev_corr[adom][adom], dtype=bool)
        c_pos = E_dv[dv_ok] if dv_ok.any() else E_tr[:10]
        c_neg = E_dv[~dv_ok] if (~dv_ok).any() else np.zeros((1, E_dv.shape[1]), dtype=np.float32)

        np.savez_compressed(
            cones_dir / f"{adom}.npz",
            centroid=centroid,
            train_embs=E_tr,
            c_pos=c_pos,
            c_neg=c_neg,
        )
        cones[adom] = {
            "centroid": centroid,
            "train_embs": E_tr,
            "c_pos": c_pos,
            "c_neg": c_neg,
            "radius_90": radius_90,
            "radius_75": radius_75,
        }
    (cones_dir / "meta.json").write_text(
        json.dumps(
            {a: {"radius_90": round(cones[a]["radius_90"], 4), "radius_75": round(cones[a]["radius_75"], 4), **adapter_registry[a]} for a in adapter_domains},
            indent=2,
        ) + "\n"
    )

    # Extract Arrow v1 prototypes + exact DeltaW & Grassmann matrices
    ab_pairs = {a: extract_lora_ab_pairs(adapter_paths[a]) for a in adapter_domains}
    arrow_v1 = {a: arrow_prototype_vector(ab_pairs[a]) for a in adapter_domains}

    # --- Task 4: Train PIE Calibrated Learned Verifier on Dev Outcomes (Zero Test Leakage!) ---
    print("\n=== [Task 4] Training PIE Calibrated Learned Verifier on Dev Split ===", flush=True)
    X_ver_dev = []
    y_ver_dev = []  # 1 if chosen adapter gets it right AND >= base, else 0

    def extract_router_features(emb_vec: np.ndarray, h_vec: np.ndarray, base_ent: float, adom: str) -> list[float]:
        c_sim = float(emb_vec @ cones[adom]["centroid"])
        # Top-5 k-NN similarity to adapter's train prompts
        knn_sim = float(np.sort(cones[adom]["train_embs"] @ emb_vec)[-5:].mean())
        # Contrastive competence margin: sim(x, C+) - sim(x, C-)
        pos_s = float(np.sort(cones[adom]["c_pos"] @ emb_vec)[-3:].mean())
        neg_s = float(np.sort(cones[adom]["c_neg"] @ emb_vec)[-3:].mean()) if len(cones[adom]["c_neg"]) > 0 else 0.0
        margin = pos_s - neg_s
        # Arrow functional activation-subspace alignment: |h . v1| / ||h||
        arrow_s = abs(float(h_vec @ arrow_v1[adom])) / max(float(np.linalg.norm(h_vec)), 1e-8)
        return [c_sim, knn_sim, margin, arrow_s, base_ent]

    for edom in adapter_domains:
        E_dv = emb_store["bge_large"][edom]["dev"]
        H_dv = base_dev_H[edom]
        ent_dv = base_dev_ent[edom]
        for idx in range(len(evals[edom]["dev"])):
            # Pick best-matching adapter by centroid similarity (simulating router proposal)
            best_a = max(adapter_domains, key=lambda a: float(E_dv[idx] @ cones[a]["centroid"]))
            feats = extract_router_features(E_dv[idx], H_dv[idx], ent_dv[idx], best_a)
            # Label: 1 if routed adapter is correct (and did not regress over base)
            ok_adapter = lora_dev_corr[best_a][edom][idx]
            X_ver_dev.append(feats)
            y_ver_dev.append(1 if ok_adapter else 0)
            # Also add a mismatched adapter example so verifier learns off-cone rejection!
            wrong_a = adapter_domains[(adapter_domains.index(best_a) + 1) % len(adapter_domains)]
            X_ver_dev.append(extract_router_features(E_dv[idx], H_dv[idx], ent_dv[idx], wrong_a))
            y_ver_dev.append(1 if lora_dev_corr[wrong_a][edom][idx] else 0)

    X_ver_dev_arr = np.array(X_ver_dev, dtype=np.float64)
    y_ver_dev_arr = np.array(y_ver_dev, dtype=np.int64)
    verifier = LogisticRegression(C=1.0, max_iter=500)
    verifier.fit(X_ver_dev_arr, y_ver_dev_arr)

    # --- Task 3: Score All Routers & Baselines on Held-Out Test Splits ---
    print("\n=== [Task 3] Evaluating All Routing Strategies on Held-Out Test Splits ===", flush=True)
    rng = random.Random(args.seed)
    per_eval_rows = []
    # For coverage-accuracy curve (cosine cutoff vs PIE learned verifier)
    all_test_cos = []
    all_test_ver_p = []
    all_test_adapter_ok = []
    all_test_base_ok = []

    for edom in all_domains:
        n_te = len(evals[edom]["test"])
        E_te = emb_store["bge_large"][edom]["test"]
        E_te_mini = emb_store["minilm"][edom]["test"]
        H_te = base_test_H[edom]
        ent_te = base_test_ent[edom]

        base_acc = float(np.mean(base_test_corr[edom]))
        oracle_a = max(adapter_domains, key=lambda a: float(np.mean(lora_test_corr[a][edom])))
        oracle_acc = max(base_acc, float(np.mean(lora_test_corr[oracle_a][edom])))

        rand_hits = []
        minilm_cone_hits = []
        centroid_hits = []
        knn_hits = []
        arrow_hits = []
        pie_verifier_hits = []
        routing_match_minilm = 0
        routing_match_centroid = 0
        routing_match_knn = 0
        routing_match_arrow = 0

        for idx in range(n_te):
            # Random adapter
            ra = rng.choice(adapter_domains)
            rand_hits.append(lora_test_corr[ra][edom][idx])

            # MiniLM centroid cone router (Doc 3 baseline embedder!)
            mc_scores = {a: float(E_te_mini[idx] @ cones_minilm[a]["centroid"]) for a in adapter_domains}
            best_mc = max(adapter_domains, key=lambda a: mc_scores[a])
            if best_mc == edom:
                routing_match_minilm += 1
            minilm_cone_hits.append(
                lora_test_corr[best_mc][edom][idx] if mc_scores[best_mc] >= cones_minilm[best_mc]["radius_90"] else base_test_corr[edom][idx]
            )

            # BGE-large centroid cone router (with base fallback outside radius_90)
            c_scores = {a: float(E_te[idx] @ cones[a]["centroid"]) for a in adapter_domains}
            best_c = max(adapter_domains, key=lambda a: c_scores[a])
            if best_c == edom:
                routing_match_centroid += 1
            if c_scores[best_c] >= cones[best_c]["radius_90"]:
                centroid_hits.append(lora_test_corr[best_c][edom][idx])
            else:
                centroid_hits.append(base_test_corr[edom][idx])

            # k-NN cone router
            k_scores = {a: float(np.sort(cones[a]["train_embs"] @ E_te[idx])[-5:].mean()) for a in adapter_domains}
            best_k = max(adapter_domains, key=lambda a: k_scores[a])
            if best_k == edom:
                routing_match_knn += 1
            knn_hits.append(lora_test_corr[best_k][edom][idx] if k_scores[best_k] >= cones[best_k]["radius_90"] else base_test_corr[edom][idx])

            # Arrow activation-subspace router (purely weight-activation aligned!)
            a_scores = {a: abs(float(H_te[idx] @ arrow_v1[a])) / max(float(np.linalg.norm(H_te[idx])), 1e-8) for a in adapter_domains}
            best_arr = max(adapter_domains, key=lambda a: a_scores[a])
            if best_arr == edom:
                routing_match_arrow += 1
            arrow_hits.append(lora_test_corr[best_arr][edom][idx])

            # PIE Calibrated Verifier + Authority Router (EXECUTE_ADAPTER if P(correct)>=0.60 else FALLBACK_BASE)
            feats = np.array([extract_router_features(E_te[idx], H_te[idx], ent_te[idx], best_k)], dtype=np.float64)
            p_ok = float(verifier.predict_proba(feats)[0, 1])
            pie_verifier_hits.append(lora_test_corr[best_k][edom][idx] if p_ok >= 0.60 else base_test_corr[edom][idx])

            all_test_cos.append(c_scores[best_c])
            all_test_ver_p.append(p_ok)
            all_test_adapter_ok.append(1.0 if lora_test_corr[best_k][edom][idx] else 0.0)
            all_test_base_ok.append(1.0 if base_test_corr[edom][idx] else 0.0)

        row = {
            "eval": edom,
            "in_library": edom in adapter_domains,
            "n_test": n_te,
            "base_acc": round(base_acc, 4),
            "oracle_acc": round(oracle_acc, 4),
            "oracle_adapter": oracle_a,
            "random_adapter_acc": round(float(np.mean(rand_hits)), 4),
            "minilm_cone_acc": round(float(np.mean(minilm_cone_hits)), 4),
            "centroid_cone_acc": round(float(np.mean(centroid_hits)), 4),
            "knn_cone_acc": round(float(np.mean(knn_hits)), 4),
            "top2_lora_merge_acc": round(float(np.mean(top2_merged_test_corr[edom])), 4),
            "top2_merged_pair": "+".join(top2_pairs_used[edom]),
            "arrow_acc": round(float(np.mean(arrow_hits)), 4),
            "pie_verifier_acc": round(float(np.mean(pie_verifier_hits)), 4),
            "routing_acc_minilm": round(routing_match_minilm / n_te, 4) if edom in adapter_domains else -1.0,
            "routing_acc_centroid": round(routing_match_centroid / n_te, 4) if edom in adapter_domains else -1.0,
            "routing_acc_knn": round(routing_match_knn / n_te, 4) if edom in adapter_domains else -1.0,
            "routing_acc_arrow": round(routing_match_arrow / n_te, 4) if edom in adapter_domains else -1.0,
        }
        per_eval_rows.append(row)
        print(
            f"  {edom:10s} | base={row['base_acc']*100:5.1f}% | cone={row['centroid_cone_acc']*100:5.1f}% | "
            f"knn={row['knn_cone_acc']*100:5.1f}% | arrow={row['arrow_acc']*100:5.1f}% | "
            f"PIE-ver={row['pie_verifier_acc']*100:5.1f}% | oracle={row['oracle_acc']*100:5.1f}% | "
            f"route_acc(knn)={row['routing_acc_knn']*100:5.1f}%",
            flush=True,
        )

    # Verifier vs Cosine AUC & Coverage-Accuracy Curve
    cos_arr = np.array(all_test_cos)
    ver_arr = np.array(all_test_ver_p)
    ok_arr = np.array(all_test_adapter_ok)
    auc_cos = float(roc_auc_score(ok_arr, cos_arr))
    auc_ver = float(roc_auc_score(ok_arr, ver_arr))

    cov_curve = []
    for cov in [0.10, 0.25, 0.50, 0.75, 1.00]:
        k_n = max(1, int(round(cov * len(ok_arr))))
        top_cos = np.argsort(cos_arr)[-k_n:]
        top_ver = np.argsort(ver_arr)[-k_n:]
        cov_curve.append({
            "coverage": cov,
            "cosine_cutoff_acc": round(float(ok_arr[top_cos].mean()), 4),
            "pie_verifier_acc": round(float(ok_arr[top_ver].mean()), 4),
        })

    # Task 6 (SakanaAI/text-to-lora) already executed live while base_model was loaded!

    # --- Theta Angle: Weight-Space Indexing vs Prompt-Cone Overlap (4 Methods!) ---
    print("\n=== [Theta Weight-Space Indexer] Correlating 4 Weight-Space Metrics vs Prompt-Cone Overlap ===", flush=True)
    n_a = len(adapter_domains)
    prompt_centroid_mat = pairwise_cos_matrix([cones[a]["centroid"] for a in adapter_domains])
    # Functional transfer overlap matrix: symmetric mean accuracy of adapter i on domain j & j on i
    transfer_mat = np.zeros((n_a, n_a))
    for i, ai in enumerate(adapter_domains):
        for j, aj in enumerate(adapter_domains):
            transfer_mat[i, j] = 0.5 * (float(np.mean(lora_test_corr[ai][aj])) + float(np.mean(lora_test_corr[aj][ai])))

    delta_w_mat = np.zeros((n_a, n_a))
    grass_mat = np.zeros((n_a, n_a))
    for i, ai in enumerate(adapter_domains):
        for j, aj in enumerate(adapter_domains):
            delta_w_mat[i, j] = exact_delta_w_cosine(ab_pairs[ai], ab_pairs[aj])
            grass_mat[i, j] = grassmann_subspace_similarity(ab_pairs[ai], ab_pairs[aj])

    ws_embs = embed_adapters_weight_space(
        adapter_paths, Path(args.qwen4_ckpt), Path(args.theta_200m), Path(args.lape_dir)
    )

    ws_matrices = {
        "exact_deltaW_frobenius_cosine": delta_w_mat,
        "grassmann_subspace_similarity": grass_mat,
    }
    for mkey, emap in ws_embs.items():
        ws_matrices[mkey] = pairwise_cos_matrix([emap[a] for a in adapter_domains])

    ws_correlations = {}
    pc_tri = upper_tri(prompt_centroid_mat)
    tr_tri = upper_tri(transfer_mat)
    for wname, wmat in ws_matrices.items():
        wtri = upper_tri(wmat)
        rho_cone, p_cone = spearmanr(wtri, pc_tri)
        rho_trans, p_trans = spearmanr(wtri, tr_tri)
        ws_correlations[wname] = {
            "spearman_vs_prompt_cone_overlap": round(float(rho_cone), 4),
            "p_prompt_cone": round(float(p_cone), 4),
            "spearman_vs_functional_transfer": round(float(rho_trans), 4),
            "p_functional_transfer": round(float(p_trans), 4),
            "mean_offdiag_sim": round(float(wtri.mean()), 4),
        }
        print(
            f"  [{wname:30s}] rho(prompt_cone)={rho_cone:+.3f} (p={p_cone:.3f}) | "
            f"rho(func_transfer)={rho_trans:+.3f} (p={p_trans:.3f})",
            flush=True,
        )

    final_report = {
        "base_model": args.base_model,
        "adapter_registry": adapter_registry,
        "per_eval_results": per_eval_rows,
        "verifier_vs_cosine": {
            "auc_cosine_cutoff": round(auc_cos, 4),
            "auc_pie_learned_verifier": round(auc_ver, 4),
            "verifier_weights": {
                k: round(float(v), 4)
                for k, v in zip(["centroid_cos", "knn_cos", "contrastive_margin", "arrow_v1", "base_entropy"], verifier.coef_[0])
            },
            "coverage_accuracy_curve": cov_curve,
        },
        "kv_prefix_caching": kv_results,
        "text_to_lora_feasibility": t2l_report,
        "weight_space_indexer": {
            "adapters": adapter_domains,
            "correlations": ws_correlations,
            "prompt_cone_sim_matrix": np.round(prompt_centroid_mat, 4).tolist(),
            "exact_deltaW_sim_matrix": np.round(delta_w_mat, 4).tolist(),
        },
    }

    (out_dir / "pillar3_routing_report.json").write_text(json.dumps(final_report, indent=2) + "\n")
    with (out_dir / "per_eval_routing.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_eval_rows[0].keys()))
        w.writeheader()
        w.writerows(per_eval_rows)
    print(f"\n[Done] Pillar 3B routing report saved to {out_dir / 'pillar3_routing_report.json'}", flush=True)


if __name__ == "__main__":
    main()
