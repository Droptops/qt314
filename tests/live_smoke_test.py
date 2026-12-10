#!/usr/bin/env python3
"""Live end-to-end GPU integration test against the deployed QT 3.14 OpenAI server."""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def _get(url: str, timeout: float = 30.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _post(url: str, payload: dict, timeout: float = 120.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8314")
    ap.add_argument("--wait-s", type=int, default=120)
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    deadline = time.time() + args.wait_s
    health = None
    while time.time() < deadline:
        try:
            h = _get(f"{base}/health", timeout=5.0)
            if h.get("status") == "ok":
                health = h
                break
        except Exception:
            pass
        time.sleep(2.0)

    if health is None:
        print(f"ERROR: Server at {base} did not become ready within {args.wait_s}s", file=sys.stderr)
        sys.exit(1)

    print("[1/7] HEALTH OK:", json.dumps(health))

    models = _get(f"{base}/v1/models")
    model_ids = [m["id"] for m in models["data"]]
    print(f"[2/7] MODELS ({len(model_ids)}):", model_ids)
    assert "qt314-router" in model_ids

    with urllib.request.urlopen(f"{base}/", timeout=10.0) as r:
        html = r.read().decode("utf-8")
        assert r.status == 200 and "QT 3.14" in html
    print("[3/7] DASHBOARD HTML: 200 OK")

    sys_prefix = (
        "You are QT 3.14, a precision multi-LoRA reasoning assistant. Follow strict logical verification, "
        "provide exact answers concisely, and verify boundary conditions before answering."
    )

    test_cases = [
        (
            "math_1_kv_miss",
            "Janet's ducks lay 16 eggs per day. She eats 3 for breakfast and bakes muffins with 4. "
            "She sells the remainder at $2 per egg. How much does she make every day?",
        ),
        (
            "math_2_kv_hit",
            "A store sells apples for $3 each and oranges for $2 each. If Sam buys 4 apples and 5 oranges, "
            "how much does he spend in total?",
        ),
        (
            "science_merge",
            "Which process allows green plants to convert sunlight, carbon dioxide, and water into glucose "
            "and oxygen? (A) Cellular respiration (B) Photosynthesis (C) Fermentation (D) Osmosis",
        ),
        (
            "factual_fallback",
            "Who won the Nobel Prize in Physics in 1921 for explaining the photoelectric effect?",
        ),
        (
            "code_t2l_synth",
            "Write a clean Python function `is_balanced(s: str) -> bool` that checks if parentheses and brackets "
            "in a string are properly balanced, passing unit tests.",
        ),
        (
            "code_t2l_cache_hit",
            "Write a clean Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` "
            "that merges all overlapping intervals and passes unit tests.",
        ),
    ]

    print("[4/7] RUNNING 6 LIVE GPU CHAT COMPLETION CASES:")
    results = {}
    for label, prompt in test_cases:
        resp = _post(
            f"{base}/v1/chat/completions",
            {
                "model": "qt314-router",
                "messages": [
                    {"role": "system", "content": sys_prefix},
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": 96,
                "temperature": 0.0,
                "stream": False,
            },
        )
        tel = resp["qt314_telemetry"]
        ans = resp["choices"][0]["message"]["content"].replace("\n", " ")[:100]
        results[label] = tel
        print(
            f"  [{label:20s}] mode={tel['route_mode']:25s} sig={tel['route_signature']:24s} "
            f"PIE={tel['p_correct']:.3f}({tel['authority_tier']}) KV_HIT={str(tel['kv_cache_hit']):5s} "
            f"route={tel['route_latency_ms']:.2f}ms ttft={tel['ttft_ms']:.1f}ms tps={tel['decode_tok_per_s']:.1f} | {ans}"
        )

    # Strict end-to-end semantic routing & KV prefix cache assertions!
    assert results["math_1_kv_miss"]["route_mode"] in ("CONE_SINGLE", "CONE_TOP2_MERGE"), results["math_1_kv_miss"]
    assert "gsm8k" in results["math_1_kv_miss"]["adapters"], results["math_1_kv_miss"]
    assert results["math_2_kv_hit"]["route_mode"] in ("CONE_SINGLE", "CONE_TOP2_MERGE"), results["math_2_kv_hit"]
    assert "gsm8k" in results["math_2_kv_hit"]["adapters"], results["math_2_kv_hit"]
    assert results["math_2_kv_hit"]["kv_cache_hit"] is True, f"Expected KV cache hit on math_2: {results['math_2_kv_hit']}"
    assert results["science_merge"]["route_mode"] in ("CONE_SINGLE", "CONE_TOP2_MERGE"), results["science_merge"]
    assert "arc_c" in results["science_merge"]["adapters"], results["science_merge"]
    assert results["factual_fallback"]["route_mode"] == "BASE_FACTUAL_FALLBACK", results["factual_fallback"]
    assert results["code_t2l_synth"]["route_mode"] in ("T2L_SYNTHESIZED_HOT_INSERT", "T2L_CACHE_HIT"), results["code_t2l_synth"]
    assert results["code_t2l_cache_hit"]["route_mode"] == "T2L_CACHE_HIT", results["code_t2l_cache_hit"]
    assert results["code_t2l_cache_hit"]["kv_cache_hit"] is True, f"Expected KV hit on T2L cache reuse: {results['code_t2l_cache_hit']}"

    # Verify streaming SSE works end-to-end on real GPU!
    print("[5/7] VERIFYING LIVE SSE STREAMING:")
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(
            {
                "model": "qt314-router",
                "messages": [{"role": "user", "content": "What is 12 * 12?"}],
                "max_tokens": 32,
                "temperature": 0.0,
                "stream": True,
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    chunks = 0
    got_tel = False
    streamed = []
    with urllib.request.urlopen(req, timeout=60.0) as r:
        for raw_line in r:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            ev = json.loads(body)
            chunks += 1
            tok = ev.get("choices", [{}])[0].get("delta", {}).get("content", "")
            if tok:
                streamed.append(tok)
            if "qt314_telemetry" in ev:
                got_tel = True
    print(f"  SSE OK: chunks={chunks}, got_telemetry={got_tel}, text={''.join(streamed).strip()[:80]}")
    assert chunks >= 2 and got_tel

    metrics = _get(f"{base}/v1/qt314/metrics")
    adapters = _get(f"{base}/v1/qt314/adapters")
    print("[6/7] LIVE METRICS:", json.dumps({k: v for k, v in metrics.items() if k != "recent_traces"}))
    print("[7/7] LIVE ADAPTERS:", adapters["adapters"], "| dynamic:", adapters["dynamic_adapters"])
    print("\nALL LIVE GPU SERVING TESTS PASSED!")


if __name__ == "__main__":
    main()
