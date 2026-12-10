"""Pydantic v2 OpenAI-compatible request/response schemas with QT 3.14 telemetry extensions."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class QT314Options(BaseModel):
    allow_merge: bool = Field(default=True, description="Allow Grassmann-modulated Top-2 LoRA merging.")
    allow_t2l: bool = Field(default=True, description="Allow live SakanaAI/text-to-lora synthesis on unseen procedural prompts.")
    enable_prefix_cache: bool = Field(default=True, description="Reuse adapter-keyed KV prefix cache for repeated system prompts.")
    force_adapter: str | None = Field(
        default=None,
        description="Optional override: 'BASE' or exact adapter name (bypasses automatic routing).",
    )


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="qt314-router")
    messages: list[ChatMessage]
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    max_tokens: int = Field(default=256, ge=1, le=2048)
    stream: bool = Field(default=False)
    qt314: QT314Options = Field(default_factory=QT314Options)


class QT314Telemetry(BaseModel):
    route_mode: str
    route_signature: str
    adapters: list[str]
    weights: list[float]
    primary_cos: float
    primary_knn: float
    contrastive_margin: float
    grassmann_pair_sim: float
    p_correct: float
    authority_tier: str
    gate_kind: str | None = None
    route_latency_ms: float
    t2l_synthesis_s: float = 0.0
    kv_cache_hit: bool = False
    cached_prefix_tokens: int = 0
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    decode_tok_per_s: float = 0.0
    first_token_entropy: float = 0.0
    weight_space_neighbors: list[dict[str, Any]] | None = None


class ChatChoiceMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatChoiceMessage
    finish_reason: Literal["stop", "length"] = "stop"


class UsageInfo(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatChoice]
    usage: UsageInfo
    qt314_telemetry: QT314Telemetry


class SynthesizeRequest(BaseModel):
    task_description: str = Field(..., min_length=8, max_length=1000)
    adapter_name: str | None = Field(default=None, description="Optional custom adapter name (auto-named if omitted).")


class SynthesizeResponse(BaseModel):
    adapter_name: str
    synthesis_time_s: float
    rank: int
    weight_space_neighbors: list[dict[str, Any]]
    total_adapters: int
