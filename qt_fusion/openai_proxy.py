"""OpenAI-compatible `/v1` QT-Fusion Proxy Server for drop-in `gBench --remote-endpoint` runs.

Exposes:
  - GET  /v1/models
  - POST /v1/chat/completions
  - GET  /health
  - GET  /metrics

Automatically routes incoming gBench agent turns (Terminus-2, mini-swe-agent, LongBench-v2-Code)
through QT-Fusion's Architect/Executor router and optional cross-family PIE audit gate on final
patch/completion turns.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any, Dict, List, Optional

from qt_fusion.config import FusionConfig, auto_select_config
from qt_fusion.pie_verifier import CrossFamilyPIEVerifier
from qt_fusion.providers import UnifiedLLMClient, UsageTracker


_ERROR_PATTERNS = re.compile(
    r"(traceback \(most recent call last\)|error:|failed|command not found|exit code [1-9]|assertionerror|syntaxerror)",
    re.IGNORECASE,
)

_SUBMISSION_PATTERNS = re.compile(
    r"(task_complete|is_task_complete|COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT|FINAL_ANSWER|```diff|diff --git)",
    re.IGNORECASE,
)


class QTFusionProxyEngine:
    """Routes OpenAI chat completion requests across QT-Fusion Architect/Executor + PIE gate."""

    def __init__(
        self,
        config: FusionConfig,
        *,
        served_model_id: str = "qt-fusion-v1",
        enable_submission_pie_gate: bool = True,
        client: Optional[UnifiedLLMClient] = None,
    ) -> None:
        self.config = config
        self.served_model_id = served_model_id
        self.enable_submission_pie_gate = enable_submission_pie_gate
        self.tracker = UsageTracker()
        self.client = client or UnifiedLLMClient(tracker=self.tracker)
        self.verifier = CrossFamilyPIEVerifier(self.client, config)
        self.requests_served = 0
        self.architect_routes = 0
        self.executor_routes = 0
        self.pie_catches = 0

    def _select_role(self, messages: List[Dict[str, Any]]) -> str:
        """Route Turn 1 (planning), error-recovery turns, and deep context turns to Architect."""
        user_turns = [m for m in messages if m.get("role") == "user"]
        if len(user_turns) <= 1:
            return "architect"
        last_user = str(user_turns[-1].get("content") or "")
        # Escalate if recent tool/terminal output shows failure or repeated errors
        if _ERROR_PATTERNS.search(last_user[-2500:]):
            if len(user_turns) >= 2 and _ERROR_PATTERNS.search(str(user_turns[-2].get("content") or "")[-1500:]):
                return "architect"
        # Escalate late-stage turns near final synthesis
        if len(messages) >= 16 and len(messages) % 6 == 0:
            return "architect"
        return "executor"

    def handle_chat_completions(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        messages = list(payload.get("messages") or [])
        if not messages:
            raise ValueError("Request must include non-empty 'messages'.")

        tools = payload.get("tools")
        role = self._select_role(messages)
        if role == "architect":
            self.architect_routes += 1
            spec = self.config.architect
        else:
            self.executor_routes += 1
            spec = self.config.executor

        resp = self.client.chat(spec, messages, tools=tools, role=f"proxy_{role}")
        self.requests_served += 1

        # Optional PIE sanity gate when a Terminus-2 / mini-swe-agent turn declares completion
        if (
            self.enable_submission_pie_gate
            and self.config.enable_pie_gating
            and resp.text
            and not resp.tool_calls
            and _SUBMISSION_PATTERNS.search(resp.text)
            and len(messages) >= 3
        ):
            task_text = "\n".join(
                str(m.get("content") or "") for m in messages[:2]
            )[:10000]
            recent_ctx = "\n\n".join(
                f"[{m.get('role')}]: {str(m.get('content') or '')[:2500]}"
                for m in messages[-6:]
            )
            verdict = self.verifier.audit_terminal_state(
                task_instruction=task_text,
                trajectory_summary=recent_ctx,
                verification_output=resp.text[:6000],
                is_final_check=True,
            )
            if not verdict.approved and verdict.blocking_defects:
                self.pie_catches += 1
                retry_msgs = list(messages) + [
                    {"role": "assistant", "content": resp.text},
                    {
                        "role": "user",
                        "content": (
                            "[INTERNAL PIE QUALITY AUDIT - DO NOT SUBMIT YET]:\n"
                            f"Calibrated pass probability: {verdict.calibrated_prob:.2f}\n"
                            f"Missing or unverified requirements: {verdict.blocking_defects}\n"
                            f"Next verification/fix step: {verdict.suggested_next_step}\n"
                            "Instead of declaring completion prematurely, emit the exact next "
                            "verification or fix step in the required output format."
                        ),
                    },
                ]
                resp = self.client.chat(
                    self.config.architect,
                    retry_msgs,
                    tools=tools,
                    role="proxy_pie_rescue",
                )

        msg_out: Dict[str, Any] = {"role": "assistant", "content": resp.text}
        if resp.reasoning:
            msg_out["reasoning_content"] = resp.reasoning
        if resp.tool_calls:
            msg_out["tool_calls"] = [
                {
                    "id": tc.call_id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in resp.tool_calls
            ]

        finish_reason = "tool_calls" if resp.tool_calls else "stop"
        return {
            "id": f"chatcmpl-qtfusion-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": payload.get("model") or self.served_model_id,
            "choices": [
                {
                    "index": 0,
                    "message": msg_out,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": resp.input_tokens,
                "completion_tokens": resp.output_tokens,
                "total_tokens": resp.input_tokens + resp.output_tokens,
            },
            "qt_fusion_meta": {
                "routed_role": role,
                "routed_model": resp.model,
                "routed_provider": resp.provider,
                "is_cross_family": self.config.is_cross_family,
            },
        }

    def metrics(self) -> Dict[str, Any]:
        return {
            "served_model_id": self.served_model_id,
            "profile_name": self.config.profile_name,
            "is_cross_family": self.config.is_cross_family,
            "architect": self.config.architect.label,
            "executor": self.config.executor.label,
            "auditor": self.config.auditor.label,
            "decision_model": self.config.decision_model.label if self.config.decision_model else None,
            "requests_served": self.requests_served,
            "architect_routes": self.architect_routes,
            "executor_routes": self.executor_routes,
            "pie_catches": self.pie_catches,
            "usage": self.tracker.summary(),
        }


def create_app(
    config: Optional[FusionConfig] = None,
    *,
    served_model_id: str = "qt-fusion-v1",
    enable_submission_pie_gate: bool = True,
) -> Any:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse

    cfg = config or auto_select_config()
    engine = QTFusionProxyEngine(
        cfg,
        served_model_id=served_model_id,
        enable_submission_pie_gate=enable_submission_pie_gate,
    )
    app = FastAPI(title="QT-Fusion OpenAI-Compatible Proxy", version="1.0.0")
    app.state.engine = engine

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "profile": cfg.profile_name, "cross_family": cfg.is_cross_family}

    @app.get("/metrics")
    def metrics() -> Dict[str, Any]:
        return engine.metrics()

    @app.get("/v1/models")
    def list_models() -> Dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": served_model_id,
                    "object": "model",
                    "created": 1765300000,
                    "owned_by": "qt-fusion",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
        if body.get("stream"):
            # Return clean non-streaming fallback or SSE if requested
            result = engine.handle_chat_completions(body)
            return JSONResponse(content=result)
        try:
            result = engine.handle_chat_completions(body)
            return JSONResponse(content=result)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    return app
