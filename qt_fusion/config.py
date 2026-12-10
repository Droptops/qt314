"""Configuration, model routing profiles, pricing tables, and PIE thresholds for QT-Fusion."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Literal, Optional


ProviderName = Literal["gemini", "openai", "anthropic", "openai_compat"]


class TaskMode(str, Enum):
    """Execution mode aligned with the 3 AA Coding Agent Index v2.1 pillars."""

    TERMINAL = "terminal"  # Terminal-Bench 2.1 / 4.1
    SWE_PR = "swe_pr"      # FrontierCode-AA 2.0 / SWE-bench Pro V2 / SWE-bench Live
    REPO_QNA = "repo_qna"  # SWE-Atlas-QnA-AA / LongBench-v2-Code


@dataclass(frozen=True)
class ModelSpec:
    """Identifies a frontier model + provider family for routing and cross-family PIE checks."""

    provider: ProviderName
    model: str
    family: str  # e.g. "gemini", "openai", "anthropic" — enforced != across coder/verifier
    thinking_level: Optional[str] = None  # Gemini Interactions: minimal/low/medium/high/max
    reasoning_effort: Optional[str] = None  # OpenAI reasoning models: low/medium/high
    max_output_tokens: int = 8192
    temperature: float = 0.0
    base_url: Optional[str] = None

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"


@dataclass(frozen=True)
class PIEThresholds:
    """Calibrated PIE pruning & verification thresholds carried forward from QT 3.14 Pillar 3A v2."""

    # Minimum surviving candidate branches per state (prevents f_fatal=1.0 total collapse)
    k_floor: int = 2
    # Branch probability below which PIE triggers rollback/replan
    tau_fatal: float = 0.30
    # Confidence / rubric acceptance gate above which patch/answer is accepted without branching
    tau_high: float = 0.78
    # Minimum maintainer rubric normalized score (0.0-1.0) required to pass without revision (3.0/4.0)
    rubric_accept_threshold: float = 0.75
    # Maximum orthogonal patch/execution branches per task
    max_branches: int = 2
    # Maximum revision rounds on the active branch after PIE audit feedback
    max_audit_revisions: int = 2
    # Maximum QnA abstain-and-dig extra retrieval cycles
    max_qna_dig_rounds: int = 2
    # Consecutive identical/failing command errors before escalating to Architect + PIE check
    stuck_loop_threshold: int = 2
    # Sustained Architect/strong-model turns on stuck loop or PIE rejection
    escalation_turns: int = 2
    # Cooldown turns before retrying a provider that emitted an empty/truncated turn
    empty_provider_cooldown_turns: int = 2
    # Hard cap on consecutive all-provider empty turns before terminating branch cleanly
    max_consecutive_empty_turns: int = 3


# Approximate per-1M-token USD pricing estimates for budget telemetry (conservative upper bounds).
MODEL_PRICING_PER_1M: Dict[str, tuple[float, float]] = {
    # Google Gemini 4 family + Decisions API
    "gemini-4-carbon": (3.00, 15.00),
    "gemini-4-neon": (1.25, 6.00),
    "gemini-4-argon": (0.60, 2.50),
    "gemini-4-hydrogen": (0.25, 1.00),
    "gemini-decision-1": (0.15, 0.00),
    "models/gemini-decision-1": (0.15, 0.00),
    # OpenAI GPT-6 / GPT-5 / o3 family
    "gpt-6-luna": (3.00, 15.00),
    "gpt-6.2-sol": (2.50, 12.00),
    "gpt-6.2-astra": (1.00, 5.00),
    "gpt-6.1-sol": (2.00, 10.00),
    "gpt-6-sol": (2.00, 10.00),
    "gpt-6-astra": (0.80, 4.00),
    "gpt-5.4": (2.00, 8.00),
    "gpt-5.4-mini": (0.40, 1.60),
    "gpt-5.3-codex": (1.50, 6.00),
    "o3": (2.00, 8.00),
    # Anthropic Claude family
    "claude-opus-5-5": (5.00, 25.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-sonnet-5-5": (3.00, 15.00),
    "claude-sonnet-5": (3.00, 15.00),
    "claude-haiku-5-5": (0.80, 4.00),
    "claude-opus-4-6": (5.00, 25.00),
    "claude-sonnet-4-6": (3.00, 15.00),
}


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a single API call from token counts."""
    key = model.removeprefix("models/")
    in_price, out_price = MODEL_PRICING_PER_1M.get(key, MODEL_PRICING_PER_1M.get(model, (2.0, 10.0)))
    return (input_tokens * in_price + output_tokens * out_price) / 1_000_000.0


@dataclass
class FusionConfig:
    """Full configuration for a QT-Fusion agent run."""

    architect: ModelSpec
    executor: ModelSpec
    auditor: ModelSpec
    decision_model: Optional[ModelSpec] = None  # gemini-decision-1 when Gemini API is enabled
    fallback_executor: Optional[ModelSpec] = None  # 3rd-family tool-capable fallback executor
    thresholds: PIEThresholds = field(default_factory=PIEThresholds)
    max_turns: int = 32
    command_timeout_s: int = 120
    task_timeout_s: int = 900
    enable_git_snapshots: bool = True
    enable_pie_gating: bool = True
    enable_branching: bool = True
    enable_ast_indexer: bool = True
    profile_name: str = "custom"

    @property
    def is_cross_family(self) -> bool:
        """True when primary coder/executor family differs from PIE verifier/auditor family."""
        verifier_family = self.decision_model.family if self.decision_model else self.auditor.family
        return self.executor.family != verifier_family or self.architect.family != verifier_family


def available_providers() -> Dict[str, bool]:
    """Boolean presence check of configured frontier API credentials (never exposes key values)."""
    return {
        "gemini": bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
        "openai": bool(os.environ.get("OPENAI_API_KEY")),
        "anthropic": bool(os.environ.get("ANTHROPIC_API_KEY")),
    }


def make_trifamily_fusion() -> FusionConfig:
    """Flagship 3-family QT-Fusion v3: Claude Opus 5.5 + Gemini 4 Neon + GPT-6.2 Sol + gemini-decision-1 + GPT-6 Luna."""
    return FusionConfig(
        profile_name="qt-fusion-v3-trifamily-opus55-neon-sol-luna-pie",
        architect=ModelSpec(
            provider="anthropic",
            model="claude-opus-5-5",
            family="anthropic",
            max_output_tokens=12288,
        ),
        executor=ModelSpec(
            provider="gemini",
            model="gemini-4-neon",
            family="gemini",
            thinking_level="medium",
            max_output_tokens=16384,
        ),
        auditor=ModelSpec(
            provider="openai",
            model="gpt-6-luna",
            family="openai",
            reasoning_effort="medium",
            max_output_tokens=8192,
        ),
        decision_model=ModelSpec(
            provider="gemini",
            model="models/gemini-decision-1",
            family="gemini",
            max_output_tokens=0,
        ),
        fallback_executor=ModelSpec(
            provider="openai",
            model="gpt-6.2-sol",
            family="openai",
            reasoning_effort="medium",
            max_output_tokens=16384,
        ),
    )


def make_gemini_openai_fusion() -> FusionConfig:
    """Flagship cross-family QT-Fusion profile: Gemini 4 + gemini-decision-1 x OpenAI GPT-6 Luna/Sol."""
    return FusionConfig(
        profile_name="qt-fusion-gemini4-gpt6-crossfamily",
        architect=ModelSpec(
            provider="gemini",
            model="gemini-4-carbon",
            family="gemini",
            thinking_level="high",
            max_output_tokens=12288,
        ),
        executor=ModelSpec(
            provider="openai",
            model="gpt-6.2-sol",
            family="openai",
            reasoning_effort="medium",
            max_output_tokens=8192,
        ),
        auditor=ModelSpec(
            provider="openai",
            model="gpt-6-luna",
            family="openai",
            reasoning_effort="medium",
            max_output_tokens=8192,
        ),
        decision_model=ModelSpec(
            provider="gemini",
            model="models/gemini-decision-1",
            family="gemini",
            max_output_tokens=0,
        ),
    )


def make_gemini_only_fusion() -> FusionConfig:
    """Pure Google Gemini 4 + gemini-decision-1 Fusion profile."""
    return FusionConfig(
        profile_name="qt-fusion-gemini4",
        architect=ModelSpec(
            provider="gemini",
            model="gemini-4-carbon",
            family="gemini",
            thinking_level="high",
            max_output_tokens=12288,
        ),
        executor=ModelSpec(
            provider="gemini",
            model="gemini-4-neon",
            family="gemini",
            thinking_level="medium",
            max_output_tokens=8192,
        ),
        auditor=ModelSpec(
            provider="gemini",
            model="gemini-4-carbon",
            family="gemini",
            thinking_level="high",
            max_output_tokens=4096,
        ),
        decision_model=ModelSpec(
            provider="gemini",
            model="models/gemini-decision-1",
            family="gemini",
            max_output_tokens=0,
        ),
    )


def make_openai_dual_tier_fusion(
    architect_model: str = "gpt-6-luna",
    executor_model: str = "gpt-6.2-sol",
    auditor_model: str = "gpt-6-luna",
) -> FusionConfig:
    """Dual-tier OpenAI GPT-6 Fusion profile (separates executor lineage from Luna auditor)."""
    return FusionConfig(
        profile_name=f"qt-fusion-openai-{executor_model}-{auditor_model}",
        architect=ModelSpec(
            provider="openai",
            model=architect_model,
            family="openai-luna",
            reasoning_effort="high",
            max_output_tokens=12288,
        ),
        executor=ModelSpec(
            provider="openai",
            model=executor_model,
            family="openai-sol",
            reasoning_effort="medium",
            max_output_tokens=8192,
        ),
        auditor=ModelSpec(
            provider="openai",
            model=auditor_model,
            family="openai-luna",
            reasoning_effort="high",
            max_output_tokens=4096,
        ),
        decision_model=None,
    )


def auto_select_config(prefer_profile: Optional[str] = None) -> FusionConfig:
    """Select the strongest available FusionConfig from active environment credentials."""
    if prefer_profile == "trifamily":
        return make_trifamily_fusion()
    if prefer_profile == "gemini-openai":
        return make_gemini_openai_fusion()
    if prefer_profile == "gemini":
        return make_gemini_only_fusion()
    if prefer_profile == "openai":
        return make_openai_dual_tier_fusion()
    if prefer_profile == "openai-fast":
        return make_openai_dual_tier_fusion(
            architect_model="gpt-6.2-sol",
            executor_model="gpt-6.2-astra",
            auditor_model="gpt-6-luna",
        )

    avail = available_providers()
    if avail["anthropic"] and avail["gemini"] and avail["openai"]:
        return make_trifamily_fusion()
    if avail["gemini"] and avail["openai"]:
        return make_gemini_openai_fusion()
    if avail["gemini"]:
        return make_gemini_only_fusion()
    if avail["openai"]:
        return make_openai_dual_tier_fusion()
    # Default blueprint even before credentials are injected (for offline tests / dry-run)
    return make_gemini_openai_fusion()
