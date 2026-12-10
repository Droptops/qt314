"""API contract & behavioral unit tests for the QT 3.14 OpenAI-compatible serving engine."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serving.engine import MockQT314ServingEngine  # noqa: E402
from serving.server import create_app  # noqa: E402


def _make_client() -> TestClient:
    return TestClient(create_app(engine=MockQT314ServingEngine()))


def test_health_models_and_dashboard() -> None:
    client = _make_client()
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    m = client.get("/v1/models")
    assert m.status_code == 200
    ids = [row["id"] for row in m.json()["data"]]
    assert "qt314-router" in ids
    assert "qt314-adapter/gsm8k" in ids

    dash = client.get("/")
    assert dash.status_code == 200
    assert "QT 3.14" in dash.text


def test_routing_modes_kv_prefix_cache_and_t2l_cache_hit() -> None:
    client = _make_client()
    sys_msg = {
        "role": "system",
        "content": "You are a precise reasoning assistant. Verify all steps carefully before answering.",
    }

    # 1. Math -> CONE_SINGLE (KV miss first time)
    r1 = client.post(
        "/v1/chat/completions",
        json={"model": "qt314-router", "messages": [sys_msg, {"role": "user", "content": "What is 14 * 7 + 3?"}]},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["qt314_telemetry"]["route_mode"] == "CONE_SINGLE"
    assert d1["qt314_telemetry"]["kv_cache_hit"] is False

    # 2. Second math prompt with same system prefix -> KV HIT!
    r2 = client.post(
        "/v1/chat/completions",
        json={"model": "qt314-router", "messages": [sys_msg, {"role": "user", "content": "Compute 25 + 17."}]},
    )
    assert r2.status_code == 200
    assert r2.json()["qt314_telemetry"]["kv_cache_hit"] is True

    # 3. Science -> CONE_TOP2_MERGE
    r3 = client.post(
        "/v1/chat/completions",
        json={"model": "qt314-router", "messages": [{"role": "user", "content": "Explain photosynthesis in plants."}]},
    )
    assert r3.status_code == 200
    assert r3.json()["qt314_telemetry"]["route_mode"] == "CONE_TOP2_MERGE"
    assert len(r3.json()["qt314_telemetry"]["adapters"]) == 2

    # 4. World trivia -> BASE_FACTUAL_FALLBACK
    r4 = client.post(
        "/v1/chat/completions",
        json={"model": "qt314-router", "messages": [{"role": "user", "content": "What is the capital of France?"}]},
    )
    assert r4.status_code == 200
    assert r4.json()["qt314_telemetry"]["route_mode"] == "BASE_FACTUAL_FALLBACK"
    assert r4.json()["qt314_telemetry"]["adapters"] == []

    # 5. Procedural Python -> T2L_SYNTHESIZED_HOT_INSERT, then T2L_CACHE_HIT
    r5 = client.post(
        "/v1/chat/completions",
        json={"model": "qt314-router", "messages": [{"role": "user", "content": "Write a python function to sort a list."}]},
    )
    assert r5.status_code == 200
    assert r5.json()["qt314_telemetry"]["route_mode"] == "T2L_SYNTHESIZED_HOT_INSERT"

    r6 = client.post(
        "/v1/chat/completions",
        json={"model": "qt314-router", "messages": [{"role": "user", "content": "Write a python algorithm for binary search."}]},
    )
    assert r6.status_code == 200
    assert r6.json()["qt314_telemetry"]["route_mode"] == "T2L_CACHE_HIT"

    # Metrics reflect KV hit + syntheses
    metrics = client.get("/v1/qt314/metrics").json()
    assert metrics["total_requests"] == 6
    assert metrics["kv_prefix_cache"]["hits"] == 1
    assert metrics["t2l_syntheses"] == 1


def test_sse_streaming_and_manual_synthesis() -> None:
    client = _make_client()
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "qt314-router",
            "stream": True,
            "messages": [{"role": "user", "content": "Explain gravity on planets in science."}],
        },
    ) as resp:
        assert resp.status_code == 200
        events = [line[6:] for line in resp.iter_lines() if line.startswith("data: ")]
        assert events[-1] == "[DONE]"
        parsed = [json.loads(e) for e in events[:-1]]
        assert any("qt314_telemetry" in ev for ev in parsed)

    synth = client.post(
        "/v1/qt314/synthesize",
        json={"task_description": "Write exact SQL window function queries.", "adapter_name": "sql_demo"},
    )
    assert synth.status_code == 200
    assert synth.json()["adapter_name"] == "sql_demo"

    adapters = client.get("/v1/qt314/adapters").json()
    assert "sql_demo" in adapters["dynamic_adapters"]
