#!/usr/bin/env python3
"""QT 3.14 OpenAI-Compatible Serving API & Live Telemetry Dashboard (FastAPI + Uvicorn)."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse

from .engine import MockQT314ServingEngine, QT314ServingEngine
from .schemas import (
    ChatChoice,
    ChatChoiceMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    SynthesizeRequest,
    SynthesizeResponse,
    UsageInfo,
)

DASHBOARD_PATH = Path(__file__).resolve().parent / "dashboard.html"


def create_app(engine: QT314ServingEngine | MockQT314ServingEngine | None = None) -> FastAPI:
    active_engine = engine or MockQT314ServingEngine()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if not active_engine.ready:
            await asyncio.to_thread(active_engine.load)
        yield

    app = FastAPI(
        title="QT 3.14 Unified Multi-LoRA Serving Engine",
        description=(
            "OpenAI-compatible serving router combining O(r^2 d) Grassmann Weight-Space Indexing, "
            "Cone-of-Competence Top-2 LoRA Merging, live SakanaAI/text-to-lora hot-insert, "
            "PIE calibrated selective abstention, and adapter-keyed KV prefix caching."
        ),
        version="2.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.engine = active_engine

    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        if DASHBOARD_PATH.is_file():
            return HTMLResponse(DASHBOARD_PATH.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>QT 3.14 Server Running</h1><p>Visit <a href='/docs'>/docs</a></p>")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return app.state.engine.health_payload()

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        eng = app.state.engine
        now = int(time.time())
        models = [
            {
                "id": "qt314-router",
                "object": "model",
                "created": now,
                "owned_by": "qt314",
                "meta": {"role": "unified-router", "base_model": eng.base_model_name},
            }
        ]
        adapters_info = eng.list_adapters_payload()
        for name in adapters_info["adapters"]:
            models.append(
                {
                    "id": f"qt314-adapter/{name}",
                    "object": "model",
                    "created": now,
                    "owned_by": "qt314",
                    "meta": {
                        "rank": adapters_info["ranks"].get(name),
                        "dynamic_t2l": name in adapters_info["dynamic_adapters"],
                    },
                }
            )
        return {"object": "list", "data": models}

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest):
        eng = app.state.engine
        if not eng.ready:
            raise HTTPException(status_code=503, detail="QT 3.14 engine is still initializing.")

        # Support routing directly to a forced adapter via model="qt314-adapter/<name>"
        if req.qt314.force_adapter is None and req.model.startswith("qt314-adapter/"):
            req.qt314.force_adapter = req.model.split("/", 1)[1]

        if req.stream:
            def sse_iter():
                try:
                    for chunk in eng.stream_generate(req):
                        yield f"data: {json.dumps(chunk)}\n\n"
                    yield "data: [DONE]\n\n"
                except Exception as exc:
                    yield f"data: {json.dumps({'error': str(exc)})}\n\n"
                    yield "data: [DONE]\n\n"

            return StreamingResponse(sse_iter(), media_type="text/event-stream")

        try:
            text, prompt_tok, comp_tok, finish_reason, tel = await asyncio.to_thread(eng.generate, req)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

        return ChatCompletionResponse(
            id=f"chatcmpl-qt314-{uuid.uuid4().hex[:12]}",
            created=int(time.time()),
            model=req.model,
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatChoiceMessage(content=text),
                    finish_reason=finish_reason,  # type: ignore[arg-type]
                )
            ],
            usage=UsageInfo(
                prompt_tokens=prompt_tok,
                completion_tokens=comp_tok,
                total_tokens=prompt_tok + comp_tok,
            ),
            qt314_telemetry=tel,
        )

    @app.get("/v1/qt314/adapters")
    async def qt314_adapters() -> dict[str, Any]:
        return app.state.engine.list_adapters_payload()

    @app.get("/v1/qt314/metrics")
    async def qt314_metrics() -> dict[str, Any]:
        return app.state.engine.telemetry.snapshot()

    @app.post("/v1/qt314/synthesize", response_model=SynthesizeResponse)
    async def qt314_synthesize(req: SynthesizeRequest) -> SynthesizeResponse:
        eng = app.state.engine
        try:
            res = await asyncio.to_thread(eng.synthesize_adapter, req.task_description, req.adapter_name)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return SynthesizeResponse(**res)

    return app


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the QT 3.14 OpenAI-Compatible Serving Server")
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--port", type=int, default=8314)
    p.add_argument("--base-model", type=str, default="mistralai/Mistral-7B-Instruct-v0.2")
    p.add_argument("--routing-dir", type=str, default="/home/droptops/qt314/results/pillar3_routing")
    p.add_argument("--dynamic-t2l-dir", type=str, default="/home/droptops/qt314/results/serving_dynamic_adapters")
    p.add_argument("--unified-report", type=str, default="/home/droptops/qt314/results/unified_router/unified_router_report.json")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--mock", action="store_true", help="Run zero-GPU mock engine for UI/API testing")
    return p.parse_args()


def main() -> None:
    import uvicorn

    args = parse_args()
    if args.mock:
        eng: QT314ServingEngine | MockQT314ServingEngine = MockQT314ServingEngine()
    else:
        eng = QT314ServingEngine(
            base_model_name=args.base_model,
            routing_dir=args.routing_dir,
            dynamic_t2l_dir=args.dynamic_t2l_dir,
            unified_report_path=args.unified_report,
            device=args.device,
        )
    app = create_app(engine=eng)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
