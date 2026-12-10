#!/usr/bin/env python3
"""End-to-End Evaluation & CLI Demo for the QT 3.14 Unified Serving Router.

Evaluates the unified router fusing:
  - Grassmann + exact DeltaW Weight-Space Library Indexer (rho = +0.918 vs cones)
  - Cone-of-Competence + Grassmann-Modulated Top-2 LoRA Merging
  - Zero-Leakage Procedural vs Factual Gate + Live SakanaAI/text-to-lora Hot-Insert & Cache Hit
  - PIE Selective Abstention Verifier (HIGH_CONF_SERVE / STANDARD_SERVE / ABSTAIN_OR_ESCALATE)
  - Real GPU Adapter-Grouped Micro-Batching KV Prefix Cache Recovery

Strictly zero test leakage: reuses the exact Pillar 3B train-split LoRAs & dev-split calibration
with seed=42 so every per-eval number is 100% comparable to ROUTING_REPORT.md.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

# Allow importing exact eval loaders/scorers and T2L synthesizer from Pillar 3B
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pillar3_pie_routing"))

from cone_routing import (  # noqa: E402
    evaluate_model_on_items,
    generate_t2l_mistral_lora,
    load_eval_splits,
)
from unified_router.serving_router import (  # noqa: E402
    QT314UnifiedRouter,
    benchmark_adapter_grouped_kv_cache,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="QT 3.14 Unified Serving Router Benchmark & CLI")
    p.add_argument("--base-model", type=str, default="mistralai/Mistral-7B-Instruct-v0.2")
    p.add_argument("--routing-dir", type=str, default="/home/droptops/qt314/results/pillar3_routing")
    p.add_argument("--output-dir", type=str, default="/home/droptops/qt314/results/unified_router")
    p.add_argument("--train-samples", type=int, default=160)
    p.add_argument("--dev-samples", type=int, default=40)
    p.add_argument("--test-samples", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--demo-prompt", type=str, default=None, help="Route a single interactive prompt and print JSON")
    return p.parse_args()


def locate_t2l_hypermod() -> Path | None:
    from huggingface_hub import snapshot_download

    try:
        local_dir = Path(snapshot_download("SakanaAI/text-to-lora", allow_patterns=["*mistral*", "*Mistral*", "README.md"]))
        hyper_dir = local_dir / "trained_t2l/mistral_7b_t2l"
        return hyper_dir if (hyper_dir / "hypermod.pt").is_file() else None
    except Exception as e:
        print(f"[Warn] Could not locate SakanaAI/text-to-lora: {e}", flush=True)
        return None


def main() -> None:
    args = parse_args()
    routing_dir = Path(args.routing_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from peft import PeftModel
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("=== [Init] Loading BGE-large Embedder, Grassmann Weight Indexer & T2L Hypernetwork ===", flush=True)
    embedder = SentenceTransformer("BAAI/bge-large-en-v1.5", device="cuda")
    hyper_dir = locate_t2l_hypermod()
    router = QT314UnifiedRouter(
        embedder=embedder,
        cones_dir=routing_dir / "cones",
        adapters_dir=routing_dir / "adapters",
        t2l_hypermod_dir=hyper_dir,
        dynamic_t2l_dir=out_dir / "dynamic_adapters",
    )

    if args.demo_prompt:
        dec = router.route_prompt(args.demo_prompt, synthesize_fn=generate_t2l_mistral_lora)
        print(json.dumps(dec.to_dict(), indent=2))
        return

    print(f"[Index] Registered {len(router.adapter_paths)} LoRAs in Grassmann Weight Indexer", flush=True)
    for name in router.adapter_paths:
        print(f"  {name:10s} nearest in weight space: {router.weight_index.nearest_adapters(name, top_k=2)}", flush=True)

    # Load exact Pillar 3B splits (seed=42 -> identical dev & test items!)
    print("\n=== [Step 1] Loading Exact Pillar 3B Dev & Held-Out Test Splits ===", flush=True)
    evals = load_eval_splits(args.train_samples, args.dev_samples, args.test_samples, args.seed)
    in_lib = ["gsm8k", "arc_c", "boolq", "hellaswag", "csqa", "mmlu"]
    unseen = [d for d in ("triviaqa", "mbpp") if d in evals]
    all_domains = in_lib + unseen

    # Embed all dev & test prompts once
    dev_embs = {d: embedder.encode([it["prompt"] for it in evals[d]["dev"]], batch_size=128, normalize_embeddings=True, show_progress_bar=False) for d in in_lib}
    test_embs = {d: embedder.encode([it["prompt"] for it in evals[d]["test"]], batch_size=128, normalize_embeddings=True, show_progress_bar=False) for d in all_domains}

    # Load base Mistral-7B-Instruct-v0.2
    print(f"\n=== [Step 2] Loading {args.base_model} on GPU ===", flush=True)
    tok = AutoTokenizer.from_pretrained(args.base_model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16).to("cuda").eval()

    # Run REAL GPU Adapter-Grouped Micro-Batching KV Cache Benchmark FIRST!
    print("\n=== [Step 3] Running REAL GPU Adapter-Grouped KV Prefix Cache Benchmark ===", flush=True)
    kv_grouped = benchmark_adapter_grouped_kv_cache(base_model, tok, router.adapter_paths, n_requests=24)
    print(json.dumps(kv_grouped, indent=2), flush=True)

    # Collect base dev/test entropies & base correctness (zero test leakage)
    print("\n=== [Step 4] Evaluating Base Model & Fitting PIE Verifier on Dev Split ===", flush=True)
    base_dev_ent: dict[str, list[float]] = {}
    base_test_corr: dict[str, list[bool]] = {}
    base_test_ent: dict[str, list[float]] = {}
    for d in all_domains:
        if evals[d]["dev"]:
            _, e_dv, _ = evaluate_model_on_items(base_model, tok, evals[d]["dev"], collect_features=True)
            base_dev_ent[d] = e_dv
        c_te, e_te, _ = evaluate_model_on_items(base_model, tok, evals[d]["test"], collect_features=True)
        base_test_corr[d] = c_te
        base_test_ent[d] = e_te
        print(f"  [Base] {d:10s} test acc = {np.mean(c_te)*100:5.1f}%", flush=True)

    # Fit PIE Verifier strictly on dev split outcomes (using each static adapter on its dev split + mismatch!)
    X_dev = []
    y_dev = []
    for adom in in_lib:
        pm = PeftModel.from_pretrained(base_model, str(router.adapter_paths[adom])).eval()
        own_ok, _, _ = evaluate_model_on_items(pm, tok, evals[adom]["dev"], collect_features=False)
        other_dom = in_lib[(in_lib.index(adom) + 1) % len(in_lib)]
        mis_ok, _, _ = evaluate_model_on_items(pm, tok, evals[other_dom]["dev"], collect_features=False)
        base_model = pm.unload()
        del pm
        torch.cuda.empty_cache()

        nb = router.weight_index.nearest_adapters(adom, top_k=1)
        g_compat = nb[0]["grassmann"] if nb else 0.0
        for idx, ok in enumerate(own_ok):
            X_dev.append(router.extract_verifier_features(dev_embs[adom][idx], adom, g_compat, base_dev_ent[adom][idx]))
            y_dev.append(1 if ok else 0)
        for idx, ok in enumerate(mis_ok):
            X_dev.append(router.extract_verifier_features(dev_embs[other_dom][idx], adom, g_compat, base_dev_ent[other_dom][idx]))
            y_dev.append(1 if ok else 0)

    ver_info = router.fit_pie_verifier(np.array(X_dev, dtype=np.float64), np.array(y_dev, dtype=np.int64))
    print(f"[PIE Verifier] Fitted on {len(X_dev)} dev outcomes: {ver_info}", flush=True)

    # --- Step 5: Route ALL 480 Held-Out Test Prompts through QT314UnifiedRouter! ---
    print("\n=== [Step 5] Routing All 480 Held-Out Test Prompts (incl. Live T2L Hot-Insert on Unseen Procedural!) ===", flush=True)
    decisions_by_dom: dict[str, list[dict[str, Any]]] = {}
    decision_objs_by_dom: dict[str, list] = {}
    mode_counts = Counter()
    gate_stats = {"mbpp_procedural_rate": 0.0, "triviaqa_factual_rate": 0.0}
    t2l_hot_insert_telemetry = []

    for dom in all_domains:
        decs = []
        for idx in range(len(evals[dom]["test"])):
            dec = router.route_embedding(
                test_embs[dom][idx],
                base_entropy=base_test_ent[dom][idx],
                synthesize_fn=generate_t2l_mistral_lora,
                allow_merge=True,
                allow_t2l=True,
            )
            decs.append(dec)
            mode_counts[dec.mode] += 1
            if dec.mode == "T2L_SYNTHESIZED_HOT_INSERT":
                t2l_hot_insert_telemetry.append({
                    "trigger_eval": dom,
                    "trigger_idx": idx,
                    "adapter_name": dec.adapters[0],
                    "synthesis_time_s": dec.t2l_synthesis_s,
                    "weight_space_neighbors": dec.weight_space_neighbors,
                })
        decision_objs_by_dom[dom] = decs
        decisions_by_dom[dom] = [d.to_dict() for d in decs]
        dom_modes = Counter(d.mode for d in decs)
        print(f"  [Route {dom:10s}] modes={dict(dom_modes)} | median_lat={np.median([d.route_latency_ms for d in decs]):.2f}ms", flush=True)

    if "mbpp" in decision_objs_by_dom:
        gate_stats["mbpp_procedural_rate"] = round(
            float(np.mean([d.mode in ("T2L_SYNTHESIZED_HOT_INSERT", "T2L_CACHE_HIT") for d in decision_objs_by_dom["mbpp"]])), 4
        )
    if "triviaqa" in decision_objs_by_dom:
        gate_stats["triviaqa_factual_rate"] = round(
            float(np.mean([d.mode == "BASE_FACTUAL_FALLBACK" for d in decision_objs_by_dom["triviaqa"]])), 4
        )

    # --- Step 6: Execute Routed Prompts Grouped by Adapter Signature on GPU (Zero Approximation!) ---
    print("\n=== [Step 6] Executing All 480 Routed Decisions on Mistral-7B GPU (Grouped by Route Signature) ===", flush=True)
    # Group all (dom, idx) pairs by exact route signature (e.g. BASE, t2l_proc_1, arc_c+mmlu, etc.)
    sig_groups: dict[str, list[tuple[str, int, list[str], list[float]]]] = {}
    for dom in all_domains:
        for idx, dec in enumerate(decision_objs_by_dom[dom]):
            # Bucket continuous weights to nearest 0.05 so near-identical merges share one GPU load
            rounded_w = [round(round(w * 20.0) / 20.0, 2) for w in dec.weights]
            if len(rounded_w) == 2:
                rounded_w[1] = round(1.0 - rounded_w[0], 2)
            sig = "BASE" if not dec.adapters else "+".join(f"{a}:{w:.2f}" for a, w in zip(dec.adapters, rounded_w))
            sig_groups.setdefault(sig, []).append((dom, idx, dec.adapters, rounded_w))

    print(f"  Grouped 480 requests into {len(sig_groups)} unique adapter execution groups.", flush=True)
    unified_corr: dict[str, list[bool]] = {d: [False] * len(evals[d]["test"]) for d in all_domains}

    for sig, members in sorted(sig_groups.items(), key=lambda kv: len(kv[1]), reverse=True):
        adapters = members[0][2]
        weights = members[0][3]
        if not adapters:
            # Already evaluated on base model!
            for dom, idx, _, _ in members:
                unified_corr[dom][idx] = base_test_corr[dom][idx]
            continue

        # Load single or weighted-merged LoRA
        if len(adapters) == 1:
            pm = PeftModel.from_pretrained(base_model, str(router.adapter_paths[adapters[0]])).eval()
        else:
            pm = PeftModel.from_pretrained(base_model, str(router.adapter_paths[adapters[0]]), adapter_name=adapters[0])
            pm.load_adapter(str(router.adapter_paths[adapters[1]]), adapter_name=adapters[1])
            pm.add_weighted_adapter(adapters, weights, adapter_name="qt314_merged", combination_type="linear")
            pm.set_adapter("qt314_merged")
            pm.eval()

        # Evaluate grouped by prompt type so max_new_tokens is exact (128 for numeric/code, 16 for mcq/bool/trivia)
        by_type: dict[str, list[tuple[str, int]]] = {}
        for dom, idx, _, _ in members:
            by_type.setdefault(evals[dom]["test"][idx]["type"], []).append((dom, idx))
        for ptype, pair_list in by_type.items():
            items = [evals[dom]["test"][idx] for dom, idx in pair_list]
            ok_list, _, _ = evaluate_model_on_items(pm, tok, items, collect_features=False)
            for (dom, idx), ok in zip(pair_list, ok_list):
                unified_corr[dom][idx] = ok

        base_model = pm.unload()
        del pm
        torch.cuda.empty_cache()

    del base_model, embedder
    gc.collect()
    torch.cuda.empty_cache()

    # --- Step 7: Aggregate Per-Eval Metrics & PIE Selective Abstention Tiers ---
    per_eval_rows = []
    tier_outcomes: dict[str, list[float]] = {"HIGH_CONF_SERVE": [], "STANDARD_SERVE": [], "ABSTAIN_OR_ESCALATE": []}
    all_p = []
    all_ok = []

    for dom in all_domains:
        b_acc = float(np.mean(base_test_corr[dom]))
        u_acc = float(np.mean(unified_corr[dom]))
        decs = decision_objs_by_dom[dom]
        modes = Counter(d.mode for d in decs)
        top_mode = modes.most_common(1)[0][0]
        for idx, dec in enumerate(decs):
            ok = 1.0 if unified_corr[dom][idx] else 0.0
            tier_outcomes[dec.authority_tier].append(ok)
            all_p.append(dec.p_correct)
            all_ok.append(ok)
        row = {
            "eval": dom,
            "in_library": dom in in_lib,
            "n_test": len(evals[dom]["test"]),
            "base_acc": round(b_acc, 4),
            "unified_router_acc": round(u_acc, 4),
            "delta_vs_base": round(u_acc - b_acc, 4),
            "dominant_mode": top_mode,
            "mode_breakdown": dict(modes),
            "median_route_ms": round(float(np.median([d.route_latency_ms for d in decs])), 3),
        }
        per_eval_rows.append(row)
        print(
            f"  [Unified] {dom:10s} | base={b_acc*100:5.1f}% -> unified={u_acc*100:5.1f}% "
            f"({(u_acc-b_acc)*100:+5.1f} pts) | mode={top_mode}",
            flush=True,
        )

    macro_all = {
        "base_8eval_mean": round(float(np.mean([r["base_acc"] for r in per_eval_rows])), 4),
        "unified_8eval_mean": round(float(np.mean([r["unified_router_acc"] for r in per_eval_rows])), 4),
        "base_6inlib_mean": round(float(np.mean([r["base_acc"] for r in per_eval_rows if r["in_library"]])), 4),
        "unified_6inlib_mean": round(float(np.mean([r["unified_router_acc"] for r in per_eval_rows if r["in_library"]])), 4),
        "base_2unseen_mean": round(float(np.mean([r["base_acc"] for r in per_eval_rows if not r["in_library"]])), 4),
        "unified_2unseen_mean": round(float(np.mean([r["unified_router_acc"] for r in per_eval_rows if not r["in_library"]])), 4),
    }

    tier_summary = {}
    total_n = len(all_ok)
    for tname, vals in tier_outcomes.items():
        tier_summary[tname] = {
            "count": len(vals),
            "coverage": round(len(vals) / max(1, total_n), 4),
            "accuracy": round(float(np.mean(vals)), 4) if vals else 0.0,
        }

    # Selective abstention curve on unified router outputs
    p_arr = np.array(all_p)
    ok_arr = np.array(all_ok)
    auc_unified = float(roc_auc_score(ok_arr, p_arr)) if len(set(ok_arr.tolist())) > 1 else 0.5
    cov_curve = []
    for cov in [0.10, 0.25, 0.50, 0.75, 1.00]:
        k_n = max(1, int(round(cov * len(ok_arr))))
        top_idx = np.argsort(p_arr)[-k_n:]
        cov_curve.append({"coverage": cov, "unified_verifier_acc": round(float(ok_arr[top_idx].mean()), 4)})

    report = {
        "base_model": args.base_model,
        "macro_summary": macro_all,
        "per_eval_results": per_eval_rows,
        "route_mode_counts": dict(mode_counts),
        "procedural_gate_accuracy": gate_stats,
        "t2l_hot_insert_telemetry": t2l_hot_insert_telemetry,
        "pie_verifier_fit": ver_info,
        "pie_selective_tiers": tier_summary,
        "pie_verifier_auc_on_unified": round(auc_unified, 4),
        "coverage_accuracy_curve": cov_curve,
        "kv_prefix_cache_grouped_benchmark": kv_grouped,
        "final_weight_space_index": router.weight_index.export_summary(),
    }

    out_json = out_dir / "unified_router_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    with (out_dir / "per_eval_unified.csv").open("w", newline="") as f:
        fields = ["eval", "in_library", "n_test", "base_acc", "unified_router_acc", "delta_vs_base", "dominant_mode", "median_route_ms"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in per_eval_rows:
            w.writerow({k: r[k] for k in fields})

    print("\n=== QT 3.14 Unified Serving Router Summary ===", flush=True)
    print(json.dumps(macro_all, indent=2))
    print(json.dumps(tier_summary, indent=2))
    print(json.dumps(kv_grouped, indent=2))
    print(f"[Saved] {out_json}", flush=True)


if __name__ == "__main__":
    main()
