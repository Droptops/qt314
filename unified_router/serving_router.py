"""QT 3.14 Unified Serving Router: Grassmann Weight-Space Indexer + Cone Top-2 Merging
+ Procedural T2L Hot-Insert + PIE Selective Abstention + Adapter-Grouped KV Batching.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

from .procedural_gate import GateDecision, ProceduralDomainGate
from .weight_indexer import WeightSpaceLibraryIndex


@dataclass
class RouteDecision:
    mode: str  # CONE_TOP2_MERGE | CONE_SINGLE | T2L_SYNTHESIZED_HOT_INSERT | T2L_CACHE_HIT | BASE_FACTUAL_FALLBACK
    adapters: list[str]
    weights: list[float]
    primary_cos: float
    primary_knn: float
    contrastive_margin: float
    grassmann_pair_sim: float
    p_correct: float
    authority_tier: str  # HIGH_CONF_SERVE | STANDARD_SERVE | ABSTAIN_OR_ESCALATE
    route_latency_ms: float
    t2l_synthesis_s: float = 0.0
    gate_kind: str | None = None
    weight_space_neighbors: list[dict[str, Any]] | None = None

    def route_signature(self) -> str:
        if not self.adapters:
            return "BASE"
        return "+".join(f"{a}:{w:.2f}" for a, w in zip(self.adapters, self.weights))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class QT314UnifiedRouter:
    """End-to-end production serving router fusing all Pillar 3B & Theta components."""

    def __init__(
        self,
        embedder,
        cones_dir: Path,
        adapters_dir: Path,
        t2l_hypermod_dir: Path | None = None,
        dynamic_t2l_dir: Path | None = None,
    ) -> None:
        self.embedder = embedder
        self.cones_dir = cones_dir
        self.adapters_dir = adapters_dir
        self.t2l_hypermod_dir = t2l_hypermod_dir
        self.dynamic_t2l_dir = dynamic_t2l_dir or (adapters_dir / "dynamic_t2l")
        self.dynamic_t2l_dir.mkdir(parents=True, exist_ok=True)

        self.cones: dict[str, dict[str, Any]] = {}
        self.adapter_paths: dict[str, Path] = {}
        self.dynamic_adapters: set[str] = set()
        self._t2l_desc_to_adapter: dict[str, str] = {}
        self.weight_index = WeightSpaceLibraryIndex()
        self.procedural_gate = ProceduralDomainGate(embedder, margin_threshold=0.02)

        self.verifier: LogisticRegression | None = None
        self.tau_high_conf: float = 0.72
        self.tau_abstain: float = 0.45

        self._load_static_library()

    def _load_static_library(self) -> None:
        meta_path = self.cones_dir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for name, info in meta.items():
            npz = np.load(self.cones_dir / f"{name}.npz")
            adir = self.adapters_dir / f"lora_{name}"
            if not (adir / "adapter_model.safetensors").is_file():
                continue
            self.cones[name] = {
                "centroid": npz["centroid"].astype(np.float32),
                "train_embs": npz["train_embs"].astype(np.float32),
                "c_pos": npz["c_pos"].astype(np.float32),
                "c_neg": npz["c_neg"].astype(np.float32),
                "radius_90": float(info["radius_90"]),
                "radius_75": float(info["radius_75"]),
                "is_dynamic": False,
            }
            self.adapter_paths[name] = adir
            self.weight_index.register_adapter(name, adir, metadata=info)

    def fit_pie_verifier(
        self,
        X_dev: np.ndarray,
        y_dev: np.ndarray,
        high_conf_quantile: float = 0.75,
        abstain_quantile: float = 0.25,
    ) -> dict[str, Any]:
        """Fit PIE selective abstention logistic verifier strictly on dev-split outcomes (zero test leakage)."""
        self.verifier = LogisticRegression(C=1.0, max_iter=500)
        self.verifier.fit(X_dev, y_dev)
        p_dev = self.verifier.predict_proba(X_dev)[:, 1]
        self.tau_high_conf = float(np.quantile(p_dev, high_conf_quantile))
        self.tau_abstain = float(np.quantile(p_dev, abstain_quantile))
        return {
            "weights": {
                k: round(float(w), 4)
                for k, w in zip(["centroid_cos", "knn_cos", "contrastive_margin", "grassmann_compat", "base_entropy"], self.verifier.coef_[0])
            },
            "tau_high_conf": round(self.tau_high_conf, 4),
            "tau_abstain": round(self.tau_abstain, 4),
        }

    def extract_verifier_features(
        self,
        emb: np.ndarray,
        adapter_name: str,
        grassmann_compat: float,
        base_entropy: float,
    ) -> list[float]:
        c = self.cones[adapter_name]
        c_sim = float(emb @ c["centroid"])
        k_top = min(5, len(c["train_embs"]))
        knn_sim = float(np.sort(c["train_embs"] @ emb)[-k_top:].mean())
        pos_s = float(np.sort(c["c_pos"] @ emb)[-min(3, len(c["c_pos"])):].mean())
        neg_s = (
            float(np.sort(c["c_neg"] @ emb)[-min(3, len(c["c_neg"])):].mean())
            if len(c["c_neg"]) > 0 and np.linalg.norm(c["c_neg"][0]) > 1e-6
            else 0.0
        )
        margin = pos_s - neg_s
        return [c_sim, knn_sim, margin, grassmann_compat, base_entropy]

    def _hot_insert_t2l_adapter(
        self,
        seed_emb: np.ndarray,
        task_desc: str,
        synthesize_fn,
    ) -> tuple[str, float, list[dict[str, Any]]]:
        """Synthesize a zero-shot SakanaAI/text-to-lora adapter live and hot-insert it into
        BOTH the live Cone Registry and the Grassmann Weight-Space Indexer!
        """
        idx = len(self.dynamic_adapters) + 1
        name = f"t2l_proc_{idx}"
        save_dir = self.dynamic_t2l_dir / name
        t0 = time.perf_counter()
        synthesize_fn(task_desc, save_dir, self.t2l_hypermod_dir, device="cuda")
        synth_s = time.perf_counter() - t0

        # Register dynamic cone around the triggering prompt embedding (updated online as cache hits arrive)
        cent = seed_emb / max(float(np.linalg.norm(seed_emb)), 1e-12)
        self.cones[name] = {
            "centroid": cent.astype(np.float32),
            "train_embs": cent[None, :].astype(np.float32),
            "c_pos": cent[None, :].astype(np.float32),
            "c_neg": np.zeros((1, len(cent)), dtype=np.float32),
            "radius_90": 0.68,  # procedural cluster recall radius for subsequent unseen code/skill prompts
            "radius_75": 0.74,
            "is_dynamic": True,
        }
        self.adapter_paths[name] = save_dir
        self.dynamic_adapters.add(name)
        self._t2l_desc_to_adapter[task_desc.strip().lower()] = name
        self.weight_index.register_adapter(name, save_dir, metadata={"origin": "live_text_to_lora", "desc": task_desc})
        ws_neighbors = self.weight_index.nearest_adapters(name, top_k=3, metric="grassmann")
        return name, synth_s, ws_neighbors

    def route_embedding(
        self,
        emb: np.ndarray,
        base_entropy: float = 0.5,
        synthesize_fn=None,
        allow_merge: bool = True,
        allow_t2l: bool = True,
        freeform_chat_fallback: bool = False,
    ) -> RouteDecision:
        t0 = time.perf_counter()
        static_names = [n for n, c in self.cones.items() if not c["is_dynamic"]]
        dyn_names = [n for n, c in self.cones.items() if c["is_dynamic"]]

        # 1. Score static library cones (both centroid and top-5 kNN)
        scores = {}
        for a in static_names:
            c = self.cones[a]
            c_sim = float(emb @ c["centroid"])
            k_sim = float(np.sort(c["train_embs"] @ emb)[-min(5, len(c["train_embs"])):].mean())
            # Combined cone affinity
            scores[a] = (0.5 * c_sim + 0.5 * k_sim, c_sim, k_sim)

        ranked = sorted(static_names, key=lambda a: scores[a][0], reverse=True)
        a1, a2 = ranked[0], ranked[1]
        _, c1, k1 = scores[a1]
        _, c2, k2 = scores[a2]
        in_static_cone = (c1 >= self.cones[a1]["radius_90"]) or (k1 >= self.cones[a1]["radius_90"])

        # For free-form OpenAI chat queries lacking benchmark wrapper templates (e.g. "Solve this math problem..."),
        # fall back to contrastive cone-vs-OOD margin using the existing ProceduralDomainGate anchors (zero extra weights).
        gate_cached: GateDecision | None = None
        if not in_static_cone and freeform_chat_fallback:
            gate_cached = self.procedural_gate.classify(emb)
            ood_anchor_sim = max(gate_cached.sim_procedural, gate_cached.sim_factual)
            if scores[a1][0] >= 0.60 and (scores[a1][0] - ood_anchor_sim) >= 0.08:
                in_static_cone = True

        if in_static_cone:
            g_sim = self.weight_index.grassmann_sim(a1, a2)
            # Modulate merge weight using BOTH cone closeness and Grassmann weight-space compatibility!
            w2_geom = self.weight_index.compatibility_weight(a1, a2)
            # Check if a2 is reasonably close in cone space (within 0.14 of a1)
            cone_gap = max(0.0, scores[a1][0] - scores[a2][0])
            cone_blend = math.exp(-6.0 * cone_gap)
            w2 = round(float(w2_geom * cone_blend), 3) if allow_merge else 0.0

            if allow_merge and w2 >= 0.22:
                w1 = round(1.0 - w2, 3)
                mode = "CONE_TOP2_MERGE"
                adapters, weights = [a1, a2], [w1, w2]
            else:
                mode = "CONE_SINGLE"
                adapters, weights = [a1], [1.0]

            feats = self.extract_verifier_features(emb, a1, g_sim, base_entropy)
            p_ok = float(self.verifier.predict_proba(np.array([feats]))[0, 1]) if self.verifier is not None else 0.6
            tier = (
                "HIGH_CONF_SERVE"
                if p_ok >= self.tau_high_conf
                else ("ABSTAIN_OR_ESCALATE" if p_ok < self.tau_abstain else "STANDARD_SERVE")
            )
            return RouteDecision(
                mode=mode,
                adapters=adapters,
                weights=weights,
                primary_cos=round(c1, 4),
                primary_knn=round(k1, 4),
                contrastive_margin=round(feats[2], 4),
                grassmann_pair_sim=round(g_sim, 5),
                p_correct=round(p_ok, 4),
                authority_tier=tier,
                route_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                weight_space_neighbors=self.weight_index.nearest_adapters(a1, top_k=2, metric="grassmann"),
            )

        # 2. Out-of-static-cone: check dynamic synthesized T2L adapter cache first!
        if dyn_names:
            best_d = max(dyn_names, key=lambda d: float(emb @ self.cones[d]["centroid"]))
            d_sim = float(emb @ self.cones[best_d]["centroid"])
            if d_sim >= self.cones[best_d]["radius_90"]:
                # Online running centroid refinement (unsupervised prompt-only update, zero labels)
                c_obj = self.cones[best_d]
                new_embs = np.vstack([c_obj["train_embs"][-63:], emb[None, :]])
                new_cent = new_embs.mean(axis=0)
                c_obj["train_embs"] = new_embs
                c_obj["centroid"] = (new_cent / max(float(np.linalg.norm(new_cent)), 1e-12)).astype(np.float32)
                ws_nb = self.weight_index.nearest_adapters(best_d, top_k=2, metric="grassmann")
                return RouteDecision(
                    mode="T2L_CACHE_HIT",
                    adapters=[best_d],
                    weights=[1.0],
                    primary_cos=round(d_sim, 4),
                    primary_knn=round(d_sim, 4),
                    contrastive_margin=0.0,
                    grassmann_pair_sim=ws_nb[0]["grassmann"] if ws_nb else 0.0,
                    p_correct=0.55,
                    authority_tier="STANDARD_SERVE",
                    route_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    gate_kind="procedural",
                    weight_space_neighbors=ws_nb,
                )

        # 3. Out-of-cone Procedural vs Factual Gate!
        gate: GateDecision = gate_cached if gate_cached is not None else self.procedural_gate.classify(emb)
        if gate.domain_kind == "procedural" and allow_t2l and synthesize_fn is not None and self.t2l_hypermod_dir is not None:
            task_desc = gate.suggested_t2l_description or "Solve this procedural programming task accurately."
            desc_key = task_desc.strip().lower()
            # Deduplicate deterministic hypernetwork conditioning: never re-synthesize the exact same task_desc!
            if desc_key in self._t2l_desc_to_adapter:
                best_d = self._t2l_desc_to_adapter[desc_key]
                c_obj = self.cones[best_d]
                d_sim = float(emb @ c_obj["centroid"])
                new_embs = np.vstack([c_obj["train_embs"][-63:], emb[None, :]])
                new_cent = new_embs.mean(axis=0)
                c_obj["train_embs"] = new_embs
                c_obj["centroid"] = (new_cent / max(float(np.linalg.norm(new_cent)), 1e-12)).astype(np.float32)
                ws_nb = self.weight_index.nearest_adapters(best_d, top_k=2, metric="grassmann")
                return RouteDecision(
                    mode="T2L_CACHE_HIT",
                    adapters=[best_d],
                    weights=[1.0],
                    primary_cos=round(d_sim, 4),
                    primary_knn=round(d_sim, 4),
                    contrastive_margin=0.0,
                    grassmann_pair_sim=ws_nb[0]["grassmann"] if ws_nb else 0.0,
                    p_correct=0.55,
                    authority_tier="STANDARD_SERVE",
                    route_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    gate_kind="procedural",
                    weight_space_neighbors=ws_nb,
                )

            dyn_name, synth_s, ws_nb = self._hot_insert_t2l_adapter(emb, task_desc, synthesize_fn)
            return RouteDecision(
                mode="T2L_SYNTHESIZED_HOT_INSERT",
                adapters=[dyn_name],
                weights=[1.0],
                primary_cos=round(c1, 4),
                primary_knn=round(k1, 4),
                contrastive_margin=0.0,
                grassmann_pair_sim=ws_nb[0]["grassmann"] if ws_nb else 0.0,
                p_correct=0.55,
                authority_tier="STANDARD_SERVE",
                route_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                t2l_synthesis_s=round(synth_s, 2),
                gate_kind="procedural",
                weight_space_neighbors=ws_nb,
            )

        # 4. Parametric factual or T2L unavailable -> Safe Base Model Fallback!
        return RouteDecision(
            mode="BASE_FACTUAL_FALLBACK",
            adapters=[],
            weights=[],
            primary_cos=round(c1, 4),
            primary_knn=round(k1, 4),
            contrastive_margin=0.0,
            grassmann_pair_sim=0.0,
            p_correct=round(max(0.05, min(0.95, 1.0 - 0.35 * base_entropy)), 4),
            authority_tier="STANDARD_SERVE" if base_entropy < 1.2 else "ABSTAIN_OR_ESCALATE",
            route_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            gate_kind=gate.domain_kind,
        )

    def route_prompt(self, prompt: str, base_entropy: float = 0.5, synthesize_fn=None) -> RouteDecision:
        emb = self.embedder.encode([prompt], normalize_embeddings=True, show_progress_bar=False)[0]
        return self.route_embedding(emb, base_entropy=base_entropy, synthesize_fn=synthesize_fn)


# ---------------------------------------------------------------------------
# Real GPU Adapter-Grouped Micro-Batching KV Prefix Cache Benchmark
# ---------------------------------------------------------------------------


@torch.inference_mode()
def benchmark_adapter_grouped_kv_cache(
    base_model,
    tokenizer,
    adapter_paths: dict[str, Path],
    n_requests: int = 24,
) -> dict[str, Any]:
    """Measure REAL GPU TTFT & KV hit-rate recovery on a mixed 6-domain request stream:
      1. uncached_base          : no prefix cache
      2. cached_base            : single base model prefix KV cache
      3. naive_interleaved_lora : round-robin interleaved 6-LoRA stream (switches adapter every req -> KV misses!)
      4. adapter_grouped_lora   : sorts micro-batch by routed adapter -> prefills prefix ONCE per adapter,
                                  reuses adapter KV cache for all suffixes in that group!
    """
    from peft import PeftModel
    from transformers import DynamicCache

    device = base_model.device
    domains = list(adapter_paths.keys())[:6]
    sys_prefix = (
        "You are an expert reasoning assistant. Follow strict logical verification, cite evidence clearly, "
        "and produce exact, well-formatted answers with zero fluff. " * 25
    )
    p_ids = tokenizer(sys_prefix, return_tensors="pt").to(device)
    prefix_len = int(p_ids["input_ids"].shape[1])

    # Build a realistic mixed multi-domain stream (24 requests = 4 per adapter, interleaved round-robin)
    requests = [
        {"req_id": i, "adapter": domains[i % len(domains)], "suffix": f"\nRequest #{i}: Analyze domain item {i+1} concisely."}
        for i in range(n_requests)
    ]

    # 1. Uncached Base
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for req in requests:
        ids = tokenizer(sys_prefix + req["suffix"], return_tensors="pt").to(device)
        _ = base_model(**ids, use_cache=False)
    torch.cuda.synchronize()
    dt_uncached = time.perf_counter() - t0

    # 2. Cached Base
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    pkv_base = base_model(**p_ids, use_cache=True).past_key_values
    for req in requests:
        s_ids = tokenizer(req["suffix"], add_special_tokens=False, return_tensors="pt").to(device)
        cache = DynamicCache()
        for li, lobj in enumerate(pkv_base.layers):
            cache.update(lobj.keys.clone(), lobj.values.clone(), li)
        attn_mask = torch.ones((1, prefix_len + s_ids["input_ids"].shape[1]), device=device, dtype=torch.long)
        _ = base_model(input_ids=s_ids["input_ids"], attention_mask=attn_mask, past_key_values=cache, use_cache=True)
    torch.cuda.synchronize()
    dt_cached_base = time.perf_counter() - t1

    # Load all 6 LoRA adapters simultaneously onto one PeftModel (fast in-memory set_adapter switching!)
    pm = PeftModel.from_pretrained(base_model, str(adapter_paths[domains[0]]), adapter_name=domains[0])
    for d in domains[1:]:
        pm.load_adapter(str(adapter_paths[d]), adapter_name=d)
    pm.eval()

    # 3. Naive Interleaved 6-LoRA (LRU-1 KV cache invalidated on every adapter switch -> 0% hit rate!)
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    active_cache_adapter = None
    active_pkv = None
    interleaved_hits = 0
    for req in requests:
        ad = req["adapter"]
        pm.set_adapter(ad)
        if active_cache_adapter != ad:
            active_pkv = pm(**p_ids, use_cache=True).past_key_values
            active_cache_adapter = ad
        else:
            interleaved_hits += 1
        s_ids = tokenizer(req["suffix"], add_special_tokens=False, return_tensors="pt").to(device)
        cache = DynamicCache()
        for li, lobj in enumerate(active_pkv.layers):
            cache.update(lobj.keys.clone(), lobj.values.clone(), li)
        attn_mask = torch.ones((1, prefix_len + s_ids["input_ids"].shape[1]), device=device, dtype=torch.long)
        _ = pm(input_ids=s_ids["input_ids"], attention_mask=attn_mask, past_key_values=cache, use_cache=True)
    torch.cuda.synchronize()
    dt_interleaved = time.perf_counter() - t2

    # 4. Adapter-Grouped Micro-Batching (sort by routed adapter -> only 6 prefix prefills for 24 reqs, 75% hit rate!)
    grouped_reqs = sorted(requests, key=lambda r: r["adapter"])
    torch.cuda.synchronize()
    t3 = time.perf_counter()
    active_cache_adapter = None
    active_pkv = None
    grouped_hits = 0
    for req in grouped_reqs:
        ad = req["adapter"]
        if active_cache_adapter != ad:
            pm.set_adapter(ad)
            active_pkv = pm(**p_ids, use_cache=True).past_key_values
            active_cache_adapter = ad
        else:
            grouped_hits += 1
        s_ids = tokenizer(req["suffix"], add_special_tokens=False, return_tensors="pt").to(device)
        cache = DynamicCache()
        for li, lobj in enumerate(active_pkv.layers):
            cache.update(lobj.keys.clone(), lobj.values.clone(), li)
        attn_mask = torch.ones((1, prefix_len + s_ids["input_ids"].shape[1]), device=device, dtype=torch.long)
        _ = pm(input_ids=s_ids["input_ids"], attention_mask=attn_mask, past_key_values=cache, use_cache=True)
    torch.cuda.synchronize()
    dt_grouped = time.perf_counter() - t3

    # Unload cleanly so caller keeps pristine base_model
    base_model = pm.unload()
    del pm, pkv_base, active_pkv
    torch.cuda.empty_cache()

    return {
        "n_requests": n_requests,
        "n_adapters": len(domains),
        "prefix_tokens": prefix_len,
        "uncached_base_ttft_ms": round(1000.0 * dt_uncached / n_requests, 2),
        "cached_base_ttft_ms": round(1000.0 * dt_cached_base / n_requests, 2),
        "naive_interleaved_6lora_ttft_ms": round(1000.0 * dt_interleaved / n_requests, 2),
        "naive_interleaved_hit_rate": round(interleaved_hits / n_requests, 4),
        "adapter_grouped_6lora_ttft_ms": round(1000.0 * dt_grouped / n_requests, 2),
        "adapter_grouped_hit_rate": round(grouped_hits / n_requests, 4),
        "grouped_vs_interleaved_speedup_x": round(dt_interleaved / max(dt_grouped, 1e-6), 2),
        "grouped_vs_uncached_speedup_x": round(dt_uncached / max(dt_grouped, 1e-6), 2),
    }
