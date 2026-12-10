"""Unified frontier model providers for QT-Fusion.

Strictly uses current 2026 SDK interfaces:
  - Google Gemini: `google-genai >= 3.5.0` Interactions API (`client.interactions.create` on v1)
    and Decisions API (`client.decisions.create` on v1beta for `models/gemini-decision-1`).
  - OpenAI: `openai >= 3.x` Chat Completions API (works cleanly with `gpt-6-luna`, `gpt-6.2-sol`,
    `gpt-6.2-astra`, `o3`, and any OpenAI-compatible local/remote `/v1` server).
  - Anthropic: `anthropic >= 2.x` Messages API (optional 3rd frontier family).
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from qt_fusion.config import ModelSpec, estimate_cost_usd


@dataclass
class ToolCall:
    """Normalized tool call across Gemini Interactions, OpenAI, and Anthropic."""

    call_id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class LLMResponse:
    """Normalized model turn output with usage and cost accounting."""

    text: str
    tool_calls: List[ToolCall] = field(default_factory=list)
    reasoning: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    model: str = ""
    provider: str = ""
    interaction_id: Optional[str] = None
    raw: Any = None


@dataclass
class DecisionResult:
    """Normalized calibrated decision result from `gemini-decision-1` or fallback verifier."""

    question_id: str
    kind: str  # "noul", "score", "choice"
    confidence: float
    noul: Optional[float] = None
    score: Optional[float] = None
    probabilities: Dict[str, float] = field(default_factory=dict)
    choice: Optional[str] = None
    legend: Dict[str, str] = field(default_factory=dict)


class UsageTracker:
    """Thread-safe-ish cumulative token & USD tracker across all roles in an agent episode."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def record(
        self,
        role: str,
        model: str,
        provider: str,
        input_tokens: int,
        output_tokens: int,
        latency_s: float,
    ) -> float:
        cost = estimate_cost_usd(model, input_tokens, output_tokens)
        self.calls.append(
            {
                "role": role,
                "model": model,
                "provider": provider,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd": cost,
                "latency_s": round(latency_s, 3),
            }
        )
        return cost

    def summary(self) -> Dict[str, Any]:
        total_in = sum(c["input_tokens"] for c in self.calls)
        total_out = sum(c["output_tokens"] for c in self.calls)
        total_cost = sum(c["cost_usd"] for c in self.calls)
        by_role: Dict[str, Dict[str, Any]] = {}
        for c in self.calls:
            r = by_role.setdefault(
                c["role"],
                {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
            )
            r["calls"] += 1
            r["input_tokens"] += c["input_tokens"]
            r["output_tokens"] += c["output_tokens"]
            r["cost_usd"] = round(r["cost_usd"] + c["cost_usd"], 6)
        return {
            "total_calls": len(self.calls),
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_cost_usd": round(total_cost, 6),
            "by_role": by_role,
        }


def _safe_json_loads(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {"raw": raw}


def _extract_attr(obj: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            val = getattr(obj, name)
            if val is not None:
                return val
    return default


class UnifiedLLMClient:
    """Multi-provider client supporting Gemini 4 Interactions + Decisions, OpenAI, and Anthropic."""

    def __init__(self, tracker: Optional[UsageTracker] = None) -> None:
        self.tracker = tracker or UsageTracker()
        self._gemini_v1: Any = None
        self._gemini_v1beta: Any = None
        self._openai_clients: Dict[str, Any] = {}
        self._anthropic_client: Any = None

    def _get_gemini_client(self, api_version: str = "v1") -> Any:
        from google import genai  # type: ignore[import-untyped]

        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set in environment.")
        if api_version == "v1beta":
            if self._gemini_v1beta is None:
                self._gemini_v1beta = genai.Client(
                    api_key=api_key,
                    http_options={"api_version": "v1beta"},
                )
            return self._gemini_v1beta
        if self._gemini_v1 is None:
            self._gemini_v1 = genai.Client(api_key=api_key)
        return self._gemini_v1

    def _get_openai_client(self, base_url: Optional[str] = None) -> Any:
        from openai import OpenAI  # type: ignore[import-untyped]

        key = base_url or "__default__"
        if key not in self._openai_clients:
            if base_url:
                api_key = os.environ.get("OPENAI_API_KEY") or "EMPTY"
                self._openai_clients[key] = OpenAI(api_key=api_key, base_url=base_url)
            else:
                api_key = os.environ.get("OPENAI_API_KEY")
                if not api_key:
                    raise RuntimeError("OPENAI_API_KEY is not set in environment.")
                self._openai_clients[key] = OpenAI(api_key=api_key)
        return self._openai_clients[key]

    def _get_anthropic_client(self) -> Any:
        from anthropic import Anthropic  # type: ignore[import-untyped]

        if self._anthropic_client is None:
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise RuntimeError("ANTHROPIC_API_KEY is not set in environment.")
            self._anthropic_client = Anthropic(api_key=api_key)
        return self._anthropic_client

    def chat(
        self,
        spec: ModelSpec,
        messages: Sequence[Dict[str, Any]],
        *,
        system: Optional[str] = None,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        json_schema: Optional[Dict[str, Any]] = None,
        role: str = "executor",
        max_retries: int = 3,
    ) -> LLMResponse:
        """Dispatch a chat/tool turn to Gemini Interactions, OpenAI, or Anthropic with retry."""
        last_err: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                if spec.provider == "gemini":
                    return self._chat_gemini_interactions(
                        spec, messages, system=system, tools=tools, json_schema=json_schema, role=role
                    )
                if spec.provider in ("openai", "openai_compat"):
                    return self._chat_openai(
                        spec, messages, system=system, tools=tools, json_schema=json_schema, role=role
                    )
                if spec.provider == "anthropic":
                    return self._chat_anthropic(
                        spec, messages, system=system, tools=tools, role=role
                    )
                raise ValueError(f"Unsupported provider: {spec.provider}")
            except Exception as exc:
                last_err = exc
                msg = str(exc).lower()
                retryable = any(k in msg for k in ("429", "rate", "timeout", "500", "502", "503", "504", "overloaded"))
                if not retryable or attempt == max_retries - 1:
                    raise
                time.sleep(min(2.0 * (2**attempt), 15.0))
        raise RuntimeError(f"LLM chat failed after {max_retries} attempts: {last_err}")

    def _chat_gemini_interactions(
        self,
        spec: ModelSpec,
        messages: Sequence[Dict[str, Any]],
        *,
        system: Optional[str] = None,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        json_schema: Optional[Dict[str, Any]] = None,
        role: str = "executor",
    ) -> LLMResponse:
        """Call Gemini 4 via the current GA Interactions API (`client.interactions.create`)."""
        client = self._get_gemini_client("v1")
        t0 = time.perf_counter()

        # Convert normalized chat messages into Interactions API v1 StepParam objects.
        steps_in: List[Dict[str, Any]] = []
        for m in messages:
            m_role = m.get("role", "user")
            content = m.get("content", "")
            if m_role == "system":
                system = f"{system}\n\n{content}".strip() if system else str(content)
                continue
            if m_role == "tool":
                steps_in.append(
                    {
                        "type": "function_result",
                        "call_id": m.get("tool_call_id", "call_0"),
                        "name": m.get("name", "tool"),
                        "result": str(content),
                    }
                )
            elif m_role == "assistant":
                for sig in m.get("_gemini_thought_signatures", []) or []:
                    steps_in.append({"type": "thought", "signature": sig})
                if content:
                    steps_in.append(
                        {
                            "type": "model_output",
                            "content": [{"type": "text", "text": str(content)}],
                        }
                    )
                for tc in m.get("tool_calls", []) or []:
                    fn = tc.get("function", tc)
                    steps_in.append(
                        {
                            "type": "function_call",
                            "id": tc.get("id", "call_0"),
                            "name": fn.get("name", ""),
                            "arguments": _safe_json_loads(fn.get("arguments", {})),
                        }
                    )
            else:
                steps_in.append(
                    {
                        "type": "user_input",
                        "content": [{"type": "text", "text": str(content)}],
                    }
                )

        gen_cfg: Dict[str, Any] = {"max_output_tokens": spec.max_output_tokens}
        if spec.thinking_level:
            gen_cfg["thinking_level"] = spec.thinking_level
            gen_cfg["thinking_summaries"] = "auto"

        gemini_tools: Optional[List[Dict[str, Any]]] = None
        if tools:
            gemini_tools = []
            for t in tools:
                fn = t.get("function", t)
                gemini_tools.append(
                    {
                        "type": "function",
                        "name": fn["name"],
                        "description": fn.get("description", ""),
                        "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
                    }
                )

        kwargs: Dict[str, Any] = {
            "model": spec.model,
            "input": steps_in,
            "generation_config": gen_cfg,
            "store": False,
        }
        if system:
            kwargs["system_instruction"] = system
        if gemini_tools:
            kwargs["tools"] = gemini_tools
        if json_schema:
            kwargs["response_format"] = json_schema

        interaction = client.interactions.create(**kwargs)
        latency = time.perf_counter() - t0

        text_parts: List[str] = []
        thought_parts: List[str] = []
        thought_sigs: List[str] = []
        tool_calls: List[ToolCall] = []

        steps = _extract_attr(interaction, "steps", "outputs", default=[]) or []
        for out in steps:
            otype = _extract_attr(out, "type", default="")
            if otype in ("text", "model_output"):
                tval = _extract_attr(out, "text", "content", default="")
                if isinstance(tval, list):
                    for sub in tval:
                        st = _extract_attr(sub, "text", default="")
                        if st:
                            text_parts.append(str(st))
                elif tval:
                    text_parts.append(str(tval))
            elif otype == "thought":
                sig = _extract_attr(out, "signature", default="")
                if sig:
                    thought_sigs.append(str(sig))
                sval = _extract_attr(out, "summary", "text", default="")
                if isinstance(sval, list):
                    sval = " ".join(str(_extract_attr(x, "text", default=x)) for x in sval)
                if sval:
                    thought_parts.append(str(sval))
            elif otype == "function_call":
                tool_calls.append(
                    ToolCall(
                        call_id=str(_extract_attr(out, "id", default=f"gcall_{len(tool_calls)}")),
                        name=str(_extract_attr(out, "name", default="")),
                        arguments=_safe_json_loads(_extract_attr(out, "arguments", default={})),
                    )
                )

        if not text_parts:
            fallback_txt = _extract_attr(interaction, "output_text", default="")
            if fallback_txt:
                text_parts.append(str(fallback_txt))

        usage = _extract_attr(interaction, "usage", default=None)
        in_tok = int(_extract_attr(usage, "total_input_tokens", "input_tokens", default=0) or 0)
        out_tok = int(_extract_attr(usage, "total_output_tokens", "output_tokens", default=0) or 0)
        cost = self.tracker.record(role, spec.model, "gemini", in_tok, out_tok, latency)

        resp = LLMResponse(
            text="\n".join(text_parts).strip(),
            tool_calls=tool_calls,
            reasoning="\n".join(thought_parts).strip(),
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            latency_s=latency,
            model=spec.model,
            provider="gemini",
            interaction_id=_extract_attr(interaction, "id"),
            raw=interaction,
        )
        resp.thought_signatures = thought_sigs  # type: ignore[attr-defined]
        return resp

    def decide_gemini(
        self,
        *,
        shared_input: str,
        questions: Dict[str, Dict[str, Any]],
        model: str = "models/gemini-decision-1",
        role: str = "pie_decision",
    ) -> Dict[str, DecisionResult]:
        """Evaluate structured calibrated decisions in one zero-output-token Gemini Decisions API call."""
        client = self._get_gemini_client("v1beta")
        t0 = time.perf_counter()
        resp = client.decisions.create(
            model=model if model.startswith("models/") else f"models/{model}",
            input=shared_input,
            questions=questions,
        )
        latency = time.perf_counter() - t0

        usage = _extract_attr(resp, "usage", "usage_metadata", default=None)
        in_tok = int(
            _extract_attr(usage, "total_input_tokens", "prompt_token_count", "input_tokens", default=0)
            or max(1, len(shared_input) // 4)
        )
        self.tracker.record(role, model, "gemini", in_tok, 0, latency)

        raw_answers = _extract_attr(resp, "answers", "decisions", default={}) or {}
        parsed: Dict[str, DecisionResult] = {}
        for qid, ans in raw_answers.items():
            kind = str(_extract_attr(ans, "type", default="noul"))
            conf = float(_extract_attr(ans, "confidence", default=0.5))
            if kind == "noul":
                parsed[qid] = DecisionResult(
                    question_id=qid,
                    kind="noul",
                    confidence=conf,
                    noul=float(_extract_attr(ans, "noul", default=0.5)),
                )
            elif kind == "score":
                probs = dict(_extract_attr(ans, "probabilities", default={}) or {})
                parsed[qid] = DecisionResult(
                    question_id=qid,
                    kind="score",
                    confidence=conf,
                    score=float(_extract_attr(ans, "score", default=0.0)),
                    probabilities={str(k): float(v) for k, v in probs.items()},
                    legend=dict(_extract_attr(ans, "legend", default={}) or {}),
                )
            elif kind == "choice":
                probs = dict(_extract_attr(ans, "probabilities", default={}) or {})
                parsed[qid] = DecisionResult(
                    question_id=qid,
                    kind="choice",
                    confidence=conf,
                    choice=str(_extract_attr(ans, "choice", default="")),
                    probabilities={str(k): float(v) for k, v in probs.items()},
                )
        return parsed

    def _chat_openai_responses(
        self,
        spec: ModelSpec,
        messages: Sequence[Dict[str, Any]],
        *,
        system: Optional[str] = None,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        json_schema: Optional[Dict[str, Any]] = None,
        role: str = "executor",
    ) -> LLMResponse:
        """Call OpenAI GPT-5/GPT-6/o-series models via /v1/responses (supports reasoning + function tools)."""
        client = self._get_openai_client(spec.base_url)
        t0 = time.perf_counter()

        instructions = system or ""
        input_items: List[Dict[str, Any]] = []
        for m in messages:
            m_role = m.get("role", "user")
            content = m.get("content", "")
            if m_role == "system":
                instructions = f"{instructions}\n\n{content}".strip() if instructions else str(content)
                continue
            if m_role == "tool":
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": str(m.get("tool_call_id") or "call_0"),
                        "output": str(content),
                    }
                )
            elif m_role == "assistant":
                if content:
                    input_items.append({"role": "assistant", "content": str(content)})
                for tc in m.get("tool_calls", []) or []:
                    fn = tc.get("function", tc)
                    raw_args = fn.get("arguments", "{}")
                    args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args)
                    input_items.append(
                        {
                            "type": "function_call",
                            "call_id": str(tc.get("id") or "call_0"),
                            "name": str(fn.get("name") or ""),
                            "arguments": args_str,
                        }
                    )
            else:
                input_items.append({"role": "user", "content": str(content)})

        kwargs: Dict[str, Any] = {
            "model": spec.model,
            "input": input_items,
            "max_output_tokens": spec.max_output_tokens,
            "store": False,
        }
        if instructions:
            kwargs["instructions"] = instructions
        if spec.reasoning_effort and spec.reasoning_effort != "none":
            kwargs["reasoning"] = {"effort": spec.reasoning_effort}
        if tools:
            resp_tools: List[Dict[str, Any]] = []
            for t in tools:
                fn = t.get("function", t)
                resp_tools.append(
                    {
                        "type": "function",
                        "name": fn["name"],
                        "description": fn.get("description", ""),
                        "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
                    }
                )
            kwargs["tools"] = resp_tools
            kwargs["tool_choice"] = "auto"
        if json_schema:
            kwargs["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "qt_fusion_structured_output",
                    "schema": json_schema,
                    "strict": False,
                }
            }

        resp = client.responses.create(**kwargs)
        latency = time.perf_counter() - t0

        text_parts: List[str] = []
        reasoning_parts: List[str] = []
        tool_calls: List[ToolCall] = []
        for item in _extract_attr(resp, "output", default=[]) or []:
            otype = _extract_attr(item, "type", default="")
            if otype == "function_call":
                tool_calls.append(
                    ToolCall(
                        call_id=str(_extract_attr(item, "call_id", "id", default=f"ocall_{len(tool_calls)}")),
                        name=str(_extract_attr(item, "name", default="")),
                        arguments=_safe_json_loads(_extract_attr(item, "arguments", default={})),
                    )
                )
            elif otype == "message":
                for part in _extract_attr(item, "content", default=[]) or []:
                    ptxt = _extract_attr(part, "text", default="")
                    if ptxt:
                        text_parts.append(str(ptxt))
            elif otype == "reasoning":
                for part in _extract_attr(item, "summary", default=[]) or []:
                    ptxt = _extract_attr(part, "text", default="")
                    if ptxt:
                        reasoning_parts.append(str(ptxt))

        if not text_parts:
            fallback_txt = _extract_attr(resp, "output_text", default="")
            if fallback_txt:
                text_parts.append(str(fallback_txt))

        usage = _extract_attr(resp, "usage", default=None)
        in_tok = int(_extract_attr(usage, "input_tokens", "prompt_tokens", default=0) or 0)
        out_tok = int(_extract_attr(usage, "output_tokens", "completion_tokens", default=0) or 0)
        cost = self.tracker.record(role, spec.model, spec.provider, in_tok, out_tok, latency)

        return LLMResponse(
            text="\n".join(text_parts).strip(),
            tool_calls=tool_calls,
            reasoning="\n".join(reasoning_parts).strip(),
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            latency_s=latency,
            model=spec.model,
            provider=spec.provider,
            raw=resp,
        )

    def _chat_openai(
        self,
        spec: ModelSpec,
        messages: Sequence[Dict[str, Any]],
        *,
        system: Optional[str] = None,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        json_schema: Optional[Dict[str, Any]] = None,
        role: str = "executor",
    ) -> LLMResponse:
        client = self._get_openai_client(spec.base_url)
        is_reasoning_model = any(spec.model.startswith(p) for p in ("gpt-5", "gpt-6", "o1", "o3", "o4"))
        # OpenAI GPT-5/GPT-6/o-series models require /v1/responses to combine reasoning with function tools
        # (and models like gpt-6.2-sol do not support reasoning_effort='none' on /v1/chat/completions).
        if spec.provider == "openai" and tools and is_reasoning_model and hasattr(client, "responses"):
            return self._chat_openai_responses(
                spec,
                messages,
                system=system,
                tools=tools,
                json_schema=json_schema,
                role=role,
            )

        t0 = time.perf_counter()

        oai_messages: List[Dict[str, Any]] = []
        if system:
            oai_messages.append({"role": "system", "content": system})
        for m in messages:
            oai_messages.append({k: v for k, v in m.items() if not k.startswith("_")})

        kwargs: Dict[str, Any] = {
            "model": spec.model,
            "messages": oai_messages,
        }
        # Newer OpenAI GPT-5/GPT-6/o3 models prefer max_completion_tokens over max_tokens.
        if is_reasoning_model:
            kwargs["max_completion_tokens"] = spec.max_output_tokens
            if tools and "luna" in spec.model:
                # gpt-6-luna on /v1/chat/completions requires reasoning_effort='none' when function tools are provided.
                kwargs["reasoning_effort"] = "none"
            elif spec.reasoning_effort:
                kwargs["reasoning_effort"] = spec.reasoning_effort
        else:
            kwargs["max_tokens"] = spec.max_output_tokens
            kwargs["temperature"] = spec.temperature

        if tools:
            kwargs["tools"] = list(tools)
            kwargs["tool_choice"] = "auto"

        if json_schema:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "qt_fusion_structured_output",
                    "schema": json_schema,
                    "strict": False,
                },
            }

        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception as exc:
            # Automatic compatibility fallback if a model rejects reasoning_effort or response_format
            msg = str(exc).lower()
            if "/v1/responses" in msg and spec.provider == "openai" and hasattr(client, "responses"):
                return self._chat_openai_responses(
                    spec,
                    messages,
                    system=system,
                    tools=tools,
                    json_schema=json_schema,
                    role=role,
                )
            retried = False
            if (
                "reasoning_effort" in msg
                and "does not support 'none'" not in msg
                and 'does not support "none"' not in msg
                and ("set reasoning_effort to 'none'" in msg or "to 'none'" in msg)
            ):
                kwargs["reasoning_effort"] = "none"
                retried = True
            elif "reasoning_effort" in msg and "reasoning_effort" in kwargs:
                kwargs.pop("reasoning_effort", None)
                retried = True
            if "max_completion_tokens" in msg and "max_completion_tokens" in kwargs:
                kwargs["max_tokens"] = kwargs.pop("max_completion_tokens")
                retried = True
            if "response_format" in msg and "response_format" in kwargs:
                kwargs["response_format"] = {"type": "json_object"}
                retried = True
            if retried:
                resp = client.chat.completions.create(**kwargs)
            else:
                raise

        latency = time.perf_counter() - t0
        choice = resp.choices[0]
        msg_obj = choice.message
        text = (msg_obj.content or "").strip()
        reasoning = str(getattr(msg_obj, "reasoning_content", "") or getattr(msg_obj, "reasoning", "") or "")

        tool_calls: List[ToolCall] = []
        for tc in msg_obj.tool_calls or []:
            tool_calls.append(
                ToolCall(
                    call_id=tc.id,
                    name=tc.function.name,
                    arguments=_safe_json_loads(tc.function.arguments),
                )
            )

        usage = resp.usage
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        cost = self.tracker.record(role, spec.model, spec.provider, in_tok, out_tok, latency)

        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            reasoning=reasoning,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            latency_s=latency,
            model=spec.model,
            provider=spec.provider,
            raw=resp,
        )

    def _chat_anthropic(
        self,
        spec: ModelSpec,
        messages: Sequence[Dict[str, Any]],
        *,
        system: Optional[str] = None,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        role: str = "executor",
    ) -> LLMResponse:
        client = self._get_anthropic_client()
        t0 = time.perf_counter()

        def _safe_tid(raw_id: Any) -> str:
            cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", str(raw_id or "call_0"))
            return cleaned[:64] or "call_0"

        def _append_merged(role_name: str, blocks: List[Dict[str, Any]]) -> None:
            if not blocks:
                return
            if ant_messages and ant_messages[-1]["role"] == role_name:
                prev = ant_messages[-1]["content"]
                if isinstance(prev, str):
                    prev = [{"type": "text", "text": prev}] if prev else []
                ant_messages[-1]["content"] = list(prev) + blocks
            else:
                ant_messages.append({"role": role_name, "content": blocks})

        ant_messages: List[Dict[str, Any]] = []
        for m in messages:
            m_role = m.get("role", "user")
            if m_role == "system":
                system = f"{system}\n\n{m.get('content', '')}".strip() if system else str(m.get("content", ""))
                continue
            if m_role == "tool":
                _append_merged(
                    "user",
                    [
                        {
                            "type": "tool_result",
                            "tool_use_id": _safe_tid(m.get("tool_call_id", "call_0")),
                            "content": str(m.get("content", "")),
                        }
                    ],
                )
            elif m_role == "assistant":
                blocks: List[Dict[str, Any]] = []
                if m.get("content") and str(m["content"]).strip():
                    blocks.append({"type": "text", "text": str(m["content"])})
                for tc in m.get("tool_calls", []) or []:
                    fn = tc.get("function", tc)
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": _safe_tid(tc.get("id", "call_0")),
                            "name": fn.get("name", ""),
                            "input": _safe_json_loads(fn.get("arguments", {})),
                        }
                    )
                _append_merged("assistant", blocks or [{"type": "text", "text": "(continuing)"}])
            else:
                txt = str(m.get("content", "")).strip() or "(empty)"
                _append_merged("user", [{"type": "text", "text": txt}])

        kwargs: Dict[str, Any] = {
            "model": spec.model,
            "max_tokens": spec.max_output_tokens,
            "messages": ant_messages,
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = [
                {
                    "name": t.get("function", t)["name"],
                    "description": t.get("function", t).get("description", ""),
                    "input_schema": t.get("function", t).get("parameters", {"type": "object", "properties": {}}),
                }
                for t in tools
            ]

        resp = client.messages.create(**kwargs)
        latency = time.perf_counter() - t0
        text_parts: List[str] = []
        tool_calls: List[ToolCall] = []
        for block in resp.content:
            btype = getattr(block, "type", "")
            if btype == "text":
                text_parts.append(block.text)
            elif btype == "tool_use":
                tool_calls.append(
                    ToolCall(
                        call_id=block.id,
                        name=block.name,
                        arguments=dict(block.input) if isinstance(block.input, dict) else {},
                    )
                )
        in_tok = int(getattr(resp.usage, "input_tokens", 0) or 0)
        out_tok = int(getattr(resp.usage, "output_tokens", 0) or 0)
        cost = self.tracker.record(role, spec.model, "anthropic", in_tok, out_tok, latency)

        return LLMResponse(
            text="\n".join(text_parts).strip(),
            tool_calls=tool_calls,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            latency_s=latency,
            model=spec.model,
            provider="anthropic",
            raw=resp,
        )
