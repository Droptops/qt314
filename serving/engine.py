"""Live GPU Serving Engine for QT 3.14: Multi-LoRA PEFT Execution + Adapter-Keyed KV Prefix Cache + PIE Telemetry."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
import threading
import time
import uuid
from collections import Counter, OrderedDict, deque
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

from .schemas import ChatCompletionRequest, ChatMessage, QT314Telemetry

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "pillar3_pie_routing") not in sys.path:
    sys.path.insert(0, str(ROOT / "pillar3_pie_routing"))


class TelemetryStore:
    """Thread-safe live serving metrics & recent request trace ring buffer."""

    def __init__(self, max_traces: int = 50) -> None:
        self._lock = threading.Lock()
        self.started_at = time.time()
        self.total_requests = 0
        self.mode_counts: Counter[str] = Counter()
        self.tier_counts: Counter[str] = Counter()
        self.adapter_hits: Counter[str] = Counter()
        self.kv_eligible = 0
        self.kv_hits = 0
        self.t2l_syntheses = 0
        self.route_ms_window: deque[float] = deque(maxlen=200)
        self.ttft_ms_window: deque[float] = deque(maxlen=200)
        self.tps_window: deque[float] = deque(maxlen=200)
        self.recent_traces: deque[dict[str, Any]] = deque(maxlen=max_traces)

    def record(self, prompt_preview: str, tel: QT314Telemetry, kv_eligible: bool) -> None:
        with self._lock:
            self.total_requests += 1
            self.mode_counts[tel.route_mode] += 1
            self.tier_counts[tel.authority_tier] += 1
            if not tel.adapters:
                self.adapter_hits["BASE"] += 1
            else:
                for a in tel.adapters:
                    self.adapter_hits[a] += 1
            if kv_eligible:
                self.kv_eligible += 1
                if tel.kv_cache_hit:
                    self.kv_hits += 1
            if tel.route_mode == "T2L_SYNTHESIZED_HOT_INSERT":
                self.t2l_syntheses += 1
            self.route_ms_window.append(tel.route_latency_ms)
            if tel.ttft_ms > 0:
                self.ttft_ms_window.append(tel.ttft_ms)
            if tel.decode_tok_per_s > 0:
                self.tps_window.append(tel.decode_tok_per_s)
            self.recent_traces.appendleft(
                {
                    "ts": round(time.time(), 2),
                    "prompt_preview": prompt_preview[:140],
                    "route_mode": tel.route_mode,
                    "route_signature": tel.route_signature,
                    "authority_tier": tel.authority_tier,
                    "p_correct": tel.p_correct,
                    "kv_cache_hit": tel.kv_cache_hit,
                    "cached_prefix_tokens": tel.cached_prefix_tokens,
                    "route_latency_ms": tel.route_latency_ms,
                    "ttft_ms": tel.ttft_ms,
                    "decode_tok_per_s": tel.decode_tok_per_s,
                    "t2l_synthesis_s": tel.t2l_synthesis_s,
                }
            )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            hit_rate = (self.kv_hits / self.kv_eligible) if self.kv_eligible > 0 else 0.0
            return {
                "uptime_s": round(time.time() - self.started_at, 1),
                "total_requests": self.total_requests,
                "mode_counts": dict(self.mode_counts),
                "tier_counts": dict(self.tier_counts),
                "adapter_hits": dict(self.adapter_hits),
                "kv_prefix_cache": {
                    "eligible_requests": self.kv_eligible,
                    "hits": self.kv_hits,
                    "hit_rate": round(hit_rate, 4),
                },
                "t2l_syntheses": self.t2l_syntheses,
                "median_route_ms": round(statistics.median(self.route_ms_window), 3) if self.route_ms_window else 0.0,
                "median_ttft_ms": round(statistics.median(self.ttft_ms_window), 2) if self.ttft_ms_window else 0.0,
                "median_decode_tok_per_s": round(statistics.median(self.tps_window), 2) if self.tps_window else 0.0,
                "recent_traces": list(self.recent_traces),
            }


def _clone_dynamic_cache(pkv: Any) -> Any:
    """Deep-clone a transformers DynamicCache so cached prefix KV tensors stay pristine across requests."""
    from transformers import DynamicCache

    cloned = DynamicCache()
    for li, layer_obj in enumerate(pkv.layers):
        cloned.update(layer_obj.keys.clone(), layer_obj.values.clone(), li)
    return cloned


def _split_system_and_turn_text(messages: list[ChatMessage], tokenizer: Any) -> tuple[str, str, str]:
    """Build Mistral-compatible chat text split into (system_prefix, suffix, routing_query)."""
    sys_parts = [m.content.strip() for m in messages if m.role == "system" and m.content.strip()]
    conv = [m for m in messages if m.role != "system"]
    last_user = ""
    for m in reversed(conv):
        if m.role == "user":
            last_user = m.content.strip()
            break
    if not last_user and messages:
        last_user = messages[-1].content.strip()

    sys_prefix = ""
    if sys_parts:
        sys_prefix = "<s>[INST] " + "\n\n".join(sys_parts) + "\n\n"
    else:
        sys_prefix = "<s>[INST] "

    # Format multi-turn user/assistant conversation after the shared system prefix
    turn_chunks: list[str] = []
    for idx, m in enumerate(conv):
        if m.role == "user":
            if idx == 0:
                turn_chunks.append(f"{m.content.strip()} [/INST]")
            else:
                turn_chunks.append(f"<s>[INST] {m.content.strip()} [/INST]")
        else:
            turn_chunks.append(f" {m.content.strip()}</s>")
    if not turn_chunks:
        turn_chunks.append("Hello [/INST]")
    suffix = "".join(turn_chunks)
    return sys_prefix, suffix, last_user


class _DevFittedPIEVerifier:
    """Lightweight deterministic inference-only wrapper around the dev-fitted Track 2 PIE logistic verifier."""

    def __init__(self, weights: dict[str, float], intercept: float, tau_high: float, tau_abstain: float) -> None:
        self.w = np.array(
            [
                weights["centroid_cos"],
                weights["knn_cos"],
                weights["contrastive_margin"],
                weights["grassmann_compat"],
                weights["base_entropy"],
            ],
            dtype=np.float64,
        )
        self.b = float(intercept)
        self.tau_high = float(tau_high)
        self.tau_abstain = float(tau_abstain)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = np.asarray(X, dtype=np.float64) @ self.w + self.b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        return np.stack([1.0 - p, p], axis=-1)


class QT314ServingEngine:
    """Live GPU multi-LoRA serving engine with Grassmann indexing, T2L hot-insert, PIE tiers & KV prefix cache."""

    def __init__(
        self,
        base_model_name: str = "mistralai/Mistral-7B-Instruct-v0.2",
        routing_dir: str | Path = "/home/droptops/qt314/results/pillar3_routing",
        dynamic_t2l_dir: str | Path = "/home/droptops/qt314/results/serving_dynamic_adapters",
        unified_report_path: str | Path | None = "/home/droptops/qt314/results/unified_router/unified_router_report.json",
        device: str = "cuda",
        max_kv_cache_entries: int = 12,
        max_merged_adapters: int = 16,
    ) -> None:
        self.base_model_name = base_model_name
        self.routing_dir = Path(routing_dir)
        self.dynamic_t2l_dir = Path(dynamic_t2l_dir)
        self.dynamic_t2l_dir.mkdir(parents=True, exist_ok=True)
        self.unified_report_path = Path(unified_report_path) if unified_report_path else None
        self.device = device
        self.max_kv_cache_entries = max_kv_cache_entries
        self.max_merged_adapters = max_merged_adapters

        self.gpu_lock = threading.Lock()
        self.telemetry = TelemetryStore()
        self._kv_cache: OrderedDict[tuple[str, str], tuple[Any, int]] = OrderedDict()
        self._loaded_adapters: set[str] = set()
        self._merged_adapters: OrderedDict[str, str] = OrderedDict()

        self.embedder: Any = None
        self.router: Any = None
        self.tokenizer: Any = None
        self.peft_model: Any = None
        self._t2l_synth_fn: Any = None
        self.ready = False

    def load(self) -> None:
        from peft import PeftModel
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from unified_router.evaluate_unified_router import locate_t2l_hypermod
        from unified_router.serving_router import QT314UnifiedRouter

        try:
            from cone_routing import generate_t2l_mistral_lora

            self._t2l_synth_fn = generate_t2l_mistral_lora
        except Exception:
            self._t2l_synth_fn = None

        print(f"[QT314-Server] Loading BGE-large embedder on {self.device}...", flush=True)
        self.embedder = SentenceTransformer("BAAI/bge-large-en-v1.5", device=self.device)
        hyper_dir = locate_t2l_hypermod()

        self.router = QT314UnifiedRouter(
            embedder=self.embedder,
            cones_dir=self.routing_dir / "cones",
            adapters_dir=self.routing_dir / "adapters",
            t2l_hypermod_dir=hyper_dir,
            dynamic_t2l_dir=self.dynamic_t2l_dir,
        )

        # Load dev-fitted Track 2 PIE logistic verifier weights (zero test leakage)
        self._install_dev_pie_verifier()

        print(f"[QT314-Server] Loading base model {self.base_model_name} (bf16)...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_name, dtype=torch.bfloat16
        ).to(self.device).eval()

        # Pre-load all static LoRAs into a single PeftModel for sub-ms adapter switching
        static_names = list(self.router.adapter_paths.keys())
        if not static_names:
            raise RuntimeError(f"No static adapters found in {self.routing_dir / 'adapters'}")
        first = static_names[0]
        print(f"[QT314-Server] Pre-loading {len(static_names)} LoRAs into persistent PeftModel...", flush=True)
        self.peft_model = PeftModel.from_pretrained(
            base_model, str(self.router.adapter_paths[first]), adapter_name=first
        )
        self._loaded_adapters.add(first)
        for name in static_names[1:]:
            self.peft_model.load_adapter(str(self.router.adapter_paths[name]), adapter_name=name)
            self._loaded_adapters.add(name)
        self.peft_model.eval()
        self.ready = True
        print(
            f"[QT314-Server] READY! Loaded {len(self._loaded_adapters)} adapters, "
            f"T2L hypernetwork={'ON' if hyper_dir else 'OFF'}",
            flush=True,
        )

    def _install_dev_pie_verifier(self) -> None:
        # Exact dev-fitted weights from Track 2 (unified_router_report.json)
        default_w = {
            "centroid_cos": 0.4136,
            "knn_cos": 0.2599,
            "contrastive_margin": 6.0963,
            "grassmann_compat": -0.0022,
            "base_entropy": -0.9565,
        }
        tau_high, tau_abstain = 0.6907, 0.5042
        if self.unified_report_path and self.unified_report_path.is_file():
            try:
                rep = json.loads(self.unified_report_path.read_text(encoding="utf-8"))
                vf = rep.get("pie_verifier_fit", {})
                if "weights" in vf:
                    default_w = vf["weights"]
                    tau_high = float(vf.get("tau_high_conf", tau_high))
                    tau_abstain = float(vf.get("tau_abstain", tau_abstain))
            except Exception:
                pass
        # Calibrated intercept matching the dev-split mean outcome probability (~0.60 at typical features)
        self.router.verifier = _DevFittedPIEVerifier(default_w, intercept=0.25, tau_high=tau_high, tau_abstain=tau_abstain)
        self.router.tau_high_conf = tau_high
        self.router.tau_abstain = tau_abstain

    def _ensure_route_adapter_active(self, adapters: list[str], weights: list[float]) -> tuple[str | None, str]:
        """Activate single, merged, or hot-inserted adapter on persistent PeftModel.

        Returns (active_peft_adapter_name_or_None_for_BASE, canonical_route_signature).
        """
        if not adapters:
            return None, "BASE"

        # Ensure every referenced adapter is loaded in VRAM (e.g., freshly hot-inserted T2L adapter)
        for a in adapters:
            if a not in self._loaded_adapters:
                adir = self.router.adapter_paths[a]
                self.peft_model.load_adapter(str(adir), adapter_name=a)
                self._loaded_adapters.add(a)

        if len(adapters) == 1:
            self.peft_model.set_adapter(adapters[0])
            return adapters[0], f"{adapters[0]}:1.00"

        # Bucket weights to 0.05 increments so repeated merges reuse cached linear merged adapter
        rw = [round(round(w * 20.0) / 20.0, 2) for w in weights]
        rw[1] = round(1.0 - rw[0], 2)
        sig = f"{adapters[0]}:{rw[0]:.2f}+{adapters[1]}:{rw[1]:.2f}"
        merge_name = f"merge__{adapters[0]}_{int(round(rw[0]*100))}__{adapters[1]}_{int(round(rw[1]*100))}"

        if merge_name in self._merged_adapters:
            self._merged_adapters.move_to_end(merge_name)
        else:
            if len(self._merged_adapters) >= self.max_merged_adapters:
                old_name, _ = self._merged_adapters.popitem(last=False)
                try:
                    self.peft_model.delete_adapter(old_name)
                except Exception:
                    pass
            self.peft_model.add_weighted_adapter(
                adapters, rw, adapter_name=merge_name, combination_type="linear"
            )
            self._merged_adapters[merge_name] = sig

        self.peft_model.set_adapter(merge_name)
        return merge_name, sig

    def _get_or_prefill_prefix_kv(
        self,
        sys_prefix: str,
        route_sig: str,
        use_base: bool,
        enable_cache: bool,
    ) -> tuple[Any | None, int, bool, bool]:
        """Returns (cloned_past_key_values, prefix_token_len, kv_hit, kv_eligible)."""
        if not enable_cache or len(sys_prefix.strip()) < 32:
            return None, 0, False, False

        p_ids = self.tokenizer(sys_prefix, return_tensors="pt").to(self.device)
        prefix_len = int(p_ids["input_ids"].shape[1])
        if prefix_len < 16:
            return None, 0, False, False

        cache_key = (route_sig, hashlib.sha256(sys_prefix.encode("utf-8")).hexdigest()[:16])
        if cache_key in self._kv_cache:
            self._kv_cache.move_to_end(cache_key)
            pkv, plen = self._kv_cache[cache_key]
            return _clone_dynamic_cache(pkv), plen, True, True

        # Prefill prefix once under the active adapter (or disabled adapter for BASE)
        with torch.inference_mode():
            if use_base:
                with self.peft_model.disable_adapter():
                    pkv = self.peft_model(**p_ids, use_cache=True).past_key_values
            else:
                pkv = self.peft_model(**p_ids, use_cache=True).past_key_values

        self._kv_cache[cache_key] = (pkv, prefix_len)
        while len(self._kv_cache) > self.max_kv_cache_entries:
            self._kv_cache.popitem(last=False)
        return _clone_dynamic_cache(pkv), prefix_len, False, True

    def _route_request(self, req: ChatCompletionRequest, query_text: str) -> Any:
        from unified_router.serving_router import RouteDecision

        opts = req.qt314
        if opts.force_adapter is not None:
            t0 = time.perf_counter()
            if opts.force_adapter.upper() == "BASE":
                return RouteDecision(
                    mode="FORCED_BASE",
                    adapters=[],
                    weights=[],
                    primary_cos=0.0,
                    primary_knn=0.0,
                    contrastive_margin=0.0,
                    grassmann_pair_sim=0.0,
                    p_correct=0.60,
                    authority_tier="STANDARD_SERVE",
                    route_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                )
            if opts.force_adapter not in self.router.adapter_paths:
                raise ValueError(f"Unknown adapter '{opts.force_adapter}'. Available: {sorted(self.router.adapter_paths)}")
            return RouteDecision(
                mode="FORCED_ADAPTER",
                adapters=[opts.force_adapter],
                weights=[1.0],
                primary_cos=1.0,
                primary_knn=1.0,
                contrastive_margin=0.0,
                grassmann_pair_sim=1.0,
                p_correct=0.75,
                authority_tier="HIGH_CONF_SERVE",
                route_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                weight_space_neighbors=self.router.weight_index.nearest_adapters(opts.force_adapter, top_k=2),
            )

        emb = self.embedder.encode([query_text], normalize_embeddings=True, show_progress_bar=False)[0]
        return self.router.route_embedding(
            emb,
            base_entropy=0.45,
            synthesize_fn=self._t2l_synth_fn if opts.allow_t2l else None,
            allow_merge=opts.allow_merge,
            allow_t2l=opts.allow_t2l,
            freeform_chat_fallback=True,
        )

    def _compute_first_token_entropy(self, logits_1d: torch.Tensor) -> float:
        probs = torch.softmax(logits_1d.float(), dim=-1)
        ent = -torch.sum(probs * torch.log(probs.clamp_min(1e-12))).item()
        return round(float(ent), 4)

    def _update_pie_with_real_entropy(self, dec: Any, query_text: str, first_tok_entropy: float) -> tuple[float, str]:
        if dec.adapters and dec.adapters[0] in self.router.cones and self.router.verifier is not None:
            emb = self.embedder.encode([query_text], normalize_embeddings=True, show_progress_bar=False)[0]
            feats = self.router.extract_verifier_features(emb, dec.adapters[0], dec.grassmann_pair_sim, first_tok_entropy)
            p_ok = float(self.router.verifier.predict_proba(np.array([feats]))[0, 1])
            tier = (
                "HIGH_CONF_SERVE"
                if p_ok >= self.router.tau_high_conf
                else ("ABSTAIN_OR_ESCALATE" if p_ok < self.router.tau_abstain else "STANDARD_SERVE")
            )
            return round(p_ok, 4), tier
        p_ok = max(0.05, min(0.95, 1.0 - 0.30 * first_tok_entropy))
        tier = "HIGH_CONF_SERVE" if p_ok >= 0.72 else ("ABSTAIN_OR_ESCALATE" if p_ok < 0.45 else "STANDARD_SERVE")
        return round(p_ok, 4), tier

    def generate(self, req: ChatCompletionRequest) -> tuple[str, int, int, str, QT314Telemetry]:
        sys_prefix, suffix, routing_query = _split_system_and_turn_text(req.messages, self.tokenizer)

        with self.gpu_lock:
            dec = self._route_request(req, routing_query)
            active_adapter, route_sig = self._ensure_route_adapter_active(dec.adapters, dec.weights)
            use_base = active_adapter is None

            t_start = time.perf_counter()
            pkv, prefix_len, kv_hit, kv_eligible = self._get_or_prefill_prefix_kv(
                sys_prefix, route_sig, use_base=use_base, enable_cache=req.qt314.enable_prefix_cache
            )

            if pkv is not None:
                s_ids = self.tokenizer(suffix, add_special_tokens=False, return_tensors="pt").to(self.device)
                input_ids = s_ids["input_ids"]
                prompt_tokens = prefix_len + int(input_ids.shape[1])
            else:
                full_ids = self.tokenizer(sys_prefix + suffix, return_tensors="pt").to(self.device)
                input_ids = full_ids["input_ids"]
                prompt_tokens = int(input_ids.shape[1])

            # Step 1 forward pass to capture exact TTFT + first-token entropy for PIE!
            do_sample = req.temperature > 1e-4
            generated_ids: list[int] = []
            eos_id = self.tokenizer.eos_token_id

            with torch.inference_mode():
                ctx = self.peft_model.disable_adapter() if use_base else _nullcontext()
                with ctx:
                    if pkv is not None:
                        attn_mask = torch.ones((1, prompt_tokens), device=self.device, dtype=torch.long)
                        out = self.peft_model(
                            input_ids=input_ids,
                            attention_mask=attn_mask,
                            past_key_values=pkv,
                            use_cache=True,
                        )
                    else:
                        out = self.peft_model(input_ids=input_ids, use_cache=True)

                    next_logits = out.logits[0, -1, :]
                    first_ent = self._compute_first_token_entropy(next_logits)
                    past = out.past_key_values
                    next_tok = _sample_next_token(next_logits, req.temperature, req.top_p, do_sample)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t_first = time.perf_counter()
                    ttft_ms = (t_first - t_start) * 1000.0

                    if next_tok != eos_id:
                        generated_ids.append(next_tok)
                        cur_len = prompt_tokens
                        for _ in range(req.max_tokens - 1):
                            cur_len += 1
                            tok_t = torch.tensor([[next_tok]], device=self.device, dtype=torch.long)
                            attn_mask = torch.ones((1, cur_len), device=self.device, dtype=torch.long)
                            out = self.peft_model(
                                input_ids=tok_t,
                                attention_mask=attn_mask,
                                past_key_values=past,
                                use_cache=True,
                            )
                            past = out.past_key_values
                            next_tok = _sample_next_token(out.logits[0, -1, :], req.temperature, req.top_p, do_sample)
                            if next_tok == eos_id:
                                break
                            generated_ids.append(next_tok)

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t_end = time.perf_counter()

            total_ms = (t_end - t_start) * 1000.0
            decode_s = max(t_end - t_first, 1e-6)
            decode_tps = max(0, len(generated_ids) - 1) / decode_s if len(generated_ids) > 1 else 0.0
            text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            finish_reason = "length" if len(generated_ids) >= req.max_tokens else "stop"

            p_ok, tier = self._update_pie_with_real_entropy(dec, routing_query, first_ent)
            tel = QT314Telemetry(
                route_mode=dec.mode,
                route_signature=route_sig,
                adapters=dec.adapters,
                weights=dec.weights,
                primary_cos=dec.primary_cos,
                primary_knn=dec.primary_knn,
                contrastive_margin=dec.contrastive_margin,
                grassmann_pair_sim=dec.grassmann_pair_sim,
                p_correct=p_ok,
                authority_tier=tier,
                gate_kind=dec.gate_kind,
                route_latency_ms=dec.route_latency_ms,
                t2l_synthesis_s=dec.t2l_synthesis_s,
                kv_cache_hit=kv_hit,
                cached_prefix_tokens=prefix_len if kv_hit else 0,
                ttft_ms=round(ttft_ms, 2),
                total_ms=round(total_ms, 2),
                decode_tok_per_s=round(decode_tps, 2),
                first_token_entropy=first_ent,
                weight_space_neighbors=dec.weight_space_neighbors,
            )
            self.telemetry.record(routing_query, tel, kv_eligible=kv_eligible)
            return text, prompt_tokens, len(generated_ids), finish_reason, tel

    def stream_generate(self, req: ChatCompletionRequest) -> Iterator[dict[str, Any]]:
        """Yield OpenAI SSE chunks token-by-token plus a final qt314_telemetry event."""
        req_id = f"chatcmpl-qt314-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        sys_prefix, suffix, routing_query = _split_system_and_turn_text(req.messages, self.tokenizer)

        with self.gpu_lock:
            dec = self._route_request(req, routing_query)
            active_adapter, route_sig = self._ensure_route_adapter_active(dec.adapters, dec.weights)
            use_base = active_adapter is None

            t_start = time.perf_counter()
            pkv, prefix_len, kv_hit, kv_eligible = self._get_or_prefill_prefix_kv(
                sys_prefix, route_sig, use_base=use_base, enable_cache=req.qt314.enable_prefix_cache
            )
            if pkv is not None:
                s_ids = self.tokenizer(suffix, add_special_tokens=False, return_tensors="pt").to(self.device)
                input_ids = s_ids["input_ids"]
                prompt_tokens = prefix_len + int(input_ids.shape[1])
            else:
                full_ids = self.tokenizer(sys_prefix + suffix, return_tensors="pt").to(self.device)
                input_ids = full_ids["input_ids"]
                prompt_tokens = int(input_ids.shape[1])

            do_sample = req.temperature > 1e-4
            eos_id = self.tokenizer.eos_token_id
            generated_ids: list[int] = []
            prev_text = ""

            with torch.inference_mode():
                ctx = self.peft_model.disable_adapter() if use_base else _nullcontext()
                with ctx:
                    if pkv is not None:
                        attn_mask = torch.ones((1, prompt_tokens), device=self.device, dtype=torch.long)
                        out = self.peft_model(
                            input_ids=input_ids,
                            attention_mask=attn_mask,
                            past_key_values=pkv,
                            use_cache=True,
                        )
                    else:
                        out = self.peft_model(input_ids=input_ids, use_cache=True)

                    next_logits = out.logits[0, -1, :]
                    first_ent = self._compute_first_token_entropy(next_logits)
                    past = out.past_key_values
                    next_tok = _sample_next_token(next_logits, req.temperature, req.top_p, do_sample)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t_first = time.perf_counter()
                    ttft_ms = (t_first - t_start) * 1000.0

                    # Yield initial role chunk
                    yield {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                    }

                    cur_len = prompt_tokens
                    for step in range(req.max_tokens):
                        if next_tok == eos_id:
                            break
                        generated_ids.append(next_tok)
                        full_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                        delta_text = full_text[len(prev_text) :]
                        prev_text = full_text
                        if delta_text:
                            yield {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req.model,
                                "choices": [{"index": 0, "delta": {"content": delta_text}, "finish_reason": None}],
                            }
                        if step + 1 >= req.max_tokens:
                            break
                        cur_len += 1
                        tok_t = torch.tensor([[next_tok]], device=self.device, dtype=torch.long)
                        attn_mask = torch.ones((1, cur_len), device=self.device, dtype=torch.long)
                        out = self.peft_model(
                            input_ids=tok_t,
                            attention_mask=attn_mask,
                            past_key_values=past,
                            use_cache=True,
                        )
                        past = out.past_key_values
                        next_tok = _sample_next_token(out.logits[0, -1, :], req.temperature, req.top_p, do_sample)

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t_end = time.perf_counter()

            total_ms = (t_end - t_start) * 1000.0
            decode_s = max(t_end - t_first, 1e-6)
            decode_tps = max(0, len(generated_ids) - 1) / decode_s if len(generated_ids) > 1 else 0.0
            finish_reason = "length" if len(generated_ids) >= req.max_tokens else "stop"
            p_ok, tier = self._update_pie_with_real_entropy(dec, routing_query, first_ent)
            tel = QT314Telemetry(
                route_mode=dec.mode,
                route_signature=route_sig,
                adapters=dec.adapters,
                weights=dec.weights,
                primary_cos=dec.primary_cos,
                primary_knn=dec.primary_knn,
                contrastive_margin=dec.contrastive_margin,
                grassmann_pair_sim=dec.grassmann_pair_sim,
                p_correct=p_ok,
                authority_tier=tier,
                gate_kind=dec.gate_kind,
                route_latency_ms=dec.route_latency_ms,
                t2l_synthesis_s=dec.t2l_synthesis_s,
                kv_cache_hit=kv_hit,
                cached_prefix_tokens=prefix_len if kv_hit else 0,
                ttft_ms=round(ttft_ms, 2),
                total_ms=round(total_ms, 2),
                decode_tok_per_s=round(decode_tps, 2),
                first_token_entropy=first_ent,
                weight_space_neighbors=dec.weight_space_neighbors,
            )
            self.telemetry.record(routing_query, tel, kv_eligible=kv_eligible)
            yield {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": req.model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": len(generated_ids),
                    "total_tokens": prompt_tokens + len(generated_ids),
                },
                "qt314_telemetry": tel.model_dump(),
            }

    def synthesize_adapter(self, task_description: str, adapter_name: str | None = None) -> dict[str, Any]:
        if self._t2l_synth_fn is None or self.router.t2l_hypermod_dir is None:
            raise RuntimeError("SakanaAI/text-to-lora hypernetwork is not available on this host.")
        with self.gpu_lock:
            emb = self.embedder.encode([task_description], normalize_embeddings=True, show_progress_bar=False)[0]
            name = adapter_name or f"t2l_custom_{len(self.router.dynamic_adapters) + 1}"
            save_dir = self.dynamic_t2l_dir / name
            t0 = time.perf_counter()
            self._t2l_synth_fn(task_description, save_dir, self.router.t2l_hypermod_dir, device=self.device)
            synth_s = round(time.perf_counter() - t0, 2)

            cent = emb / max(float(np.linalg.norm(emb)), 1e-12)
            self.router.cones[name] = {
                "centroid": cent.astype(np.float32),
                "train_embs": cent[None, :].astype(np.float32),
                "c_pos": cent[None, :].astype(np.float32),
                "c_neg": np.zeros((1, len(cent)), dtype=np.float32),
                "radius_90": 0.68,
                "radius_75": 0.74,
                "is_dynamic": True,
            }
            self.router.adapter_paths[name] = save_dir
            self.router.dynamic_adapters.add(name)
            entry = self.router.weight_index.register_adapter(
                name, save_dir, metadata={"origin": "api_text_to_lora", "desc": task_description}
            )
            self.peft_model.load_adapter(str(save_dir), adapter_name=name)
            self._loaded_adapters.add(name)
            ws_nb = self.router.weight_index.nearest_adapters(name, top_k=3, metric="grassmann")
            self.telemetry.t2l_syntheses += 1
            return {
                "adapter_name": name,
                "synthesis_time_s": synth_s,
                "rank": entry.rank,
                "weight_space_neighbors": ws_nb,
                "total_adapters": len(self.router.adapter_paths),
            }

    def list_adapters_payload(self) -> dict[str, Any]:
        summary = self.router.weight_index.export_summary()
        summary["dynamic_adapters"] = sorted(self.router.dynamic_adapters)
        summary["static_adapters"] = sorted(set(self.router.adapter_paths.keys()) - self.router.dynamic_adapters)
        summary["cached_merged_adapters"] = list(self._merged_adapters.values())
        summary["kv_cache_entries"] = len(self._kv_cache)
        return summary

    def health_payload(self) -> dict[str, Any]:
        gpu_info: dict[str, Any] = {"cuda": torch.cuda.is_available()}
        if torch.cuda.is_available():
            gpu_info["device_name"] = torch.cuda.get_device_name(0)
            gpu_info["allocated_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
            gpu_info["reserved_gb"] = round(torch.cuda.memory_reserved() / 1e9, 2)
        return {
            "status": "ok" if self.ready else "loading",
            "base_model": self.base_model_name,
            "loaded_adapters": sorted(self._loaded_adapters),
            "dynamic_adapters": sorted(self.router.dynamic_adapters) if self.router else [],
            "t2l_enabled": bool(self._t2l_synth_fn and self.router and self.router.t2l_hypermod_dir),
            "kv_cache_entries": len(self._kv_cache),
            "gpu": gpu_info,
        }


class MockQT314ServingEngine:
    """Zero-GPU deterministic mock engine for CI / API contract unit testing."""

    def __init__(self) -> None:
        self.base_model_name = "mock/Mistral-7B-Instruct-v0.2"
        self.telemetry = TelemetryStore()
        self.ready = True
        self._kv_seen: set[tuple[str, str]] = set()
        self._adapters = ["gsm8k", "arc_c", "boolq", "hellaswag", "csqa", "mmlu"]
        self._dynamic: list[str] = []

    def load(self) -> None:
        self.ready = True

    def _mock_route(self, text: str, force_adapter: str | None) -> tuple[str, list[str], list[float], str]:
        low = text.lower()
        if force_adapter:
            if force_adapter.upper() == "BASE":
                return "FORCED_BASE", [], [], "BASE"
            return "FORCED_ADAPTER", [force_adapter], [1.0], f"{force_adapter}:1.00"
        if any(k in low for k in ("def ", "python", "algorithm", "function")):
            if "t2l_proc_1" not in self._dynamic:
                self._dynamic.append("t2l_proc_1")
                return "T2L_SYNTHESIZED_HOT_INSERT", ["t2l_proc_1"], [1.0], "t2l_proc_1:1.00"
            return "T2L_CACHE_HIT", ["t2l_proc_1"], [1.0], "t2l_proc_1:1.00"
        if any(k in low for k in ("who won", "capital of", "born in", "year did")):
            return "BASE_FACTUAL_FALLBACK", [], [], "BASE"
        if any(k in low for k in ("science", "planet", "gravity", "photosynthesis")):
            return "CONE_TOP2_MERGE", ["arc_c", "csqa"], [0.55, 0.45], "arc_c:0.55+csqa:0.45"
        return "CONE_SINGLE", ["gsm8k"], [1.0], "gsm8k:1.00"

    def generate(self, req: ChatCompletionRequest) -> tuple[str, int, int, str, QT314Telemetry]:
        sys_text = " ".join(m.content for m in req.messages if m.role == "system")
        user_text = next((m.content for m in reversed(req.messages) if m.role == "user"), "")
        mode, adapters, weights, sig = self._mock_route(user_text, req.qt314.force_adapter)
        kv_eligible = req.qt314.enable_prefix_cache and len(sys_text) >= 32
        kv_key = (sig, hashlib.sha256(sys_text.encode()).hexdigest()[:12])
        kv_hit = kv_eligible and (kv_key in self._kv_seen)
        if kv_eligible:
            self._kv_seen.add(kv_key)
        tel = QT314Telemetry(
            route_mode=mode,
            route_signature=sig,
            adapters=adapters,
            weights=weights,
            primary_cos=0.81 if adapters else 0.54,
            primary_knn=0.83 if adapters else 0.52,
            contrastive_margin=0.09 if adapters else 0.0,
            grassmann_pair_sim=0.0461 if len(adapters) == 2 else 0.019,
            p_correct=0.78 if mode == "CONE_SINGLE" else 0.64,
            authority_tier="HIGH_CONF_SERVE" if mode == "CONE_SINGLE" else "STANDARD_SERVE",
            gate_kind="procedural" if "T2L" in mode else ("factual" if "FACTUAL" in mode else None),
            route_latency_ms=0.25,
            t2l_synthesis_s=7.88 if mode == "T2L_SYNTHESIZED_HOT_INSERT" else 0.0,
            kv_cache_hit=kv_hit,
            cached_prefix_tokens=64 if kv_hit else 0,
            ttft_ms=12.4 if kv_hit else 41.2,
            total_ms=35.0,
            decode_tok_per_s=48.0,
            first_token_entropy=0.31,
        )
        self.telemetry.record(user_text, tel, kv_eligible=kv_eligible)
        reply = f"[mock:{sig}] Answer to: {user_text[:80]}"
        return reply, 32, 12, "stop", tel

    def stream_generate(self, req: ChatCompletionRequest) -> Iterator[dict[str, Any]]:
        text, pt, ct, fr, tel = self.generate(req)
        req_id = f"chatcmpl-mock-{uuid.uuid4().hex[:8]}"
        created = int(time.time())
        yield {
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": req.model,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
        }
        for tok in text.split(" "):
            yield {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": req.model,
                "choices": [{"index": 0, "delta": {"content": tok + " "}, "finish_reason": None}],
            }
        yield {
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": req.model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": fr}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
            "qt314_telemetry": tel.model_dump(),
        }

    def synthesize_adapter(self, task_description: str, adapter_name: str | None = None) -> dict[str, Any]:
        name = adapter_name or f"t2l_custom_{len(self._dynamic) + 1}"
        if name not in self._dynamic:
            self._dynamic.append(name)
        return {
            "adapter_name": name,
            "synthesis_time_s": 0.05,
            "rank": 8,
            "weight_space_neighbors": [{"adapter": "arc_c", "grassmann": 0.00785, "deltaW_cos": 0.00001}],
            "total_adapters": len(self._adapters) + len(self._dynamic),
        }

    def list_adapters_payload(self) -> dict[str, Any]:
        names = self._adapters + self._dynamic
        n = len(names)
        mat = [[1.0 if i == j else 0.032 for j in range(n)] for i in range(n)]
        return {
            "adapters": names,
            "ranks": {a: (8 if a in self._dynamic else 16) for a in names},
            "grassmann_matrix": mat,
            "deltaW_cos_matrix": mat,
            "dynamic_adapters": self._dynamic,
            "static_adapters": self._adapters,
            "cached_merged_adapters": [],
            "kv_cache_entries": len(self._kv_seen),
        }

    def health_payload(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "base_model": self.base_model_name,
            "loaded_adapters": self._adapters + self._dynamic,
            "dynamic_adapters": self._dynamic,
            "t2l_enabled": True,
            "kv_cache_entries": len(self._kv_seen),
            "gpu": {"cuda": False, "mode": "mock"},
        }


class _nullcontext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: Any) -> bool:
        return False


def _sample_next_token(logits_1d: torch.Tensor, temperature: float, top_p: float, do_sample: bool) -> int:
    if not do_sample:
        return int(torch.argmax(logits_1d).item())
    scaled = logits_1d.float() / max(temperature, 1e-5)
    sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)
    cum = torch.cumsum(probs, dim=-1)
    remove = cum > top_p
    remove[..., 0] = False
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    final_probs = torch.softmax(sorted_logits, dim=-1)
    chosen = torch.multinomial(final_probs, num_samples=1)
    return int(sorted_idx[chosen].item())
