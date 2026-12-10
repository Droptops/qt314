"""Native Harbor `BaseAgent` adapter for Official Terminal-Bench 2.1 and SWE-bench Pro V2.

Usage inside Harbor 0.20.0 / 0.22.0:
    harbor run ... --agent-import-path qt_fusion.harbor_agent:QTFusionHarborAgent
    harbor run ... --agent-import-path qt_fusion.harbor_agent:BaselineHarborAgent

Bridges Harbor's async `BaseEnvironment.exec(...)` directly into QT-Fusion's synchronous
`BaseSandbox` interface so the full QT-Fusion harness (Architect/Executor Fusion + Cross-Family
PIE Verifier + git snapshot/rollback + loop guard) runs natively inside official Harbor task
containers and is scored by official Harbor verifiers.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

from qt_fusion.agent import AgentRunResult, BaselineReactAgent, QTFusionAgent
from qt_fusion.config import FusionConfig, ModelSpec, TaskMode, auto_select_config
from qt_fusion.sandbox import BaseSandbox, ExecResult


class HarborEnvSandbox(BaseSandbox):
    """Adapts Harbor's async `BaseEnvironment.exec()` to QT-Fusion's `BaseSandbox`."""

    def __init__(
        self,
        environment: Any,
        loop: asyncio.AbstractEventLoop,
        workdir: str = "/",
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        self._env = environment
        self._loop = loop
        self.workdir = workdir
        self._cancel_event = cancel_event

    def run(self, command: str, timeout_s: int = 120) -> ExecResult:
        t0 = time.perf_counter()
        if self._cancel_event is not None and self._cancel_event.is_set():
            return ExecResult(
                command=command,
                exit_code=124,
                stdout="",
                stderr="Harbor execution cancelled by wall-clock timeout.",
                duration_s=0.0,
                timed_out=True,
            )
        if self._loop.is_closed():
            return ExecResult(
                command=command,
                exit_code=124,
                stdout="",
                stderr="Harbor event loop closed.",
                duration_s=0.0,
                timed_out=True,
            )
        fut = asyncio.run_coroutine_threadsafe(
            self._env.exec(command=command, timeout_sec=timeout_s),
            self._loop,
        )
        try:
            deadline = t0 + timeout_s + 15
            while True:
                if self._cancel_event is not None and self._cancel_event.is_set():
                    fut.cancel()
                    return ExecResult(
                        command=command,
                        exit_code=124,
                        stdout="",
                        stderr="Harbor environment exec aborted due to cooperative cancellation.",
                        duration_s=time.perf_counter() - t0,
                        timed_out=True,
                    )
                rem = deadline - time.perf_counter()
                if rem <= 0:
                    fut.cancel()
                    raise TimeoutError(f"Harbor exec exceeded {timeout_s + 15}s")
                try:
                    res = fut.result(timeout=min(1.0, rem))
                    break
                except TimeoutError:
                    continue
            return ExecResult(
                command=command,
                exit_code=int(getattr(res, "return_code", 0)),
                stdout=str(getattr(res, "stdout", "") or ""),
                stderr=str(getattr(res, "stderr", "") or ""),
                duration_s=time.perf_counter() - t0,
                timed_out=False,
            )
        except Exception as exc:
            fut.cancel()
            timed_out = "timed out" in str(exc).lower() or isinstance(exc, TimeoutError)
            return ExecResult(
                command=command,
                exit_code=124 if timed_out else 1,
                stdout="",
                stderr=f"Harbor environment exec error ({type(exc).__name__}): {exc}",
                duration_s=time.perf_counter() - t0,
                timed_out=timed_out,
            )


def _populate_harbor_context(context: Any, result: AgentRunResult, logs_dir: Path) -> None:
    """Write QT-Fusion trajectory + PIE telemetry to Harbor logs_dir and AgentContext."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    traj_path = logs_dir / "qt_fusion_trajectory.json"
    payload = {
        "agent_name": result.agent_name,
        "profile_name": result.profile_name,
        "is_cross_family": result.is_cross_family,
        "mode": result.mode.value,
        "turns_used": result.turns_used,
        "branches_explored": result.branches_explored,
        "pie_audits": result.pie_audits,
        "pie_interventions": result.pie_interventions,
        "rollbacks": result.rollbacks,
        "wall_time_s": result.wall_time_s,
        "usage": result.usage,
        "pie_verdicts": result.pie_verdicts,
        "final_answer": result.final_answer,
        "trajectory": result.trajectory,
    }
    traj_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Populate Harbor's AgentContext fields defensively across Harbor 0.20 / 0.22 schemas
    if hasattr(context, "n_input_tokens"):
        context.n_input_tokens = int(result.usage.get("total_input_tokens", 0))
    if hasattr(context, "n_output_tokens"):
        context.n_output_tokens = int(result.usage.get("total_output_tokens", 0))
    if hasattr(context, "cost_usd"):
        context.cost_usd = float(result.usage.get("total_cost_usd", 0.0))
    if hasattr(context, "metadata") and isinstance(context.metadata, dict):
        context.metadata["qt_fusion"] = {
            "profile": result.profile_name,
            "is_cross_family": result.is_cross_family,
            "turns_used": result.turns_used,
            "pie_audits": result.pie_audits,
            "pie_interventions": result.pie_interventions,
            "rollbacks": result.rollbacks,
        }


try:
    from harbor.agents.base import BaseAgent as _HarborBaseAgent  # type: ignore[import-not-found]
except ImportError:
    class _HarborBaseAgent:  # type: ignore[no-redef]
        """Fallback stub when imported outside the Harbor container (for local unit tests)."""

        def __init__(self, logs_dir: Path, model_name: Optional[str] = None, **kwargs: Any) -> None:
            self.logs_dir = Path(logs_dir)
            self.model_name = model_name


class QTFusionHarborAgent(_HarborBaseAgent):
    """Harbor BaseAgent running the full QT-Fusion Cross-Family PIE Coding Agent."""

    @staticmethod
    def name() -> str:
        return "qt-fusion"

    def version(self) -> Optional[str]:
        return "3.0.0"

    async def setup(self, environment: Any) -> None:
        return None

    def _resolve_config(self) -> FusionConfig:
        profile = os.environ.get("QT_FUSION_PROFILE")
        cfg = auto_select_config(prefer_profile=profile)
        if os.environ.get("QT_FUSION_MAX_TURNS"):
            cfg.max_turns = int(os.environ["QT_FUSION_MAX_TURNS"])
        # Default cooperative wall-clock deadline (780s) leaves 120s margin before Harbor's 900s hard kill
        cfg.task_timeout_s = int(os.environ.get("QT_FUSION_TASK_TIMEOUT_S", "780"))
        return cfg

    async def run(self, instruction: str, environment: Any, context: Any) -> None:
        loop = asyncio.get_running_loop()
        cancel_event = threading.Event()
        sandbox = HarborEnvSandbox(environment, loop, cancel_event=cancel_event)
        cfg = self._resolve_config()
        mode_env = os.environ.get("QT_FUSION_MODE", TaskMode.TERMINAL.value)
        mode = TaskMode(mode_env)
        agent = QTFusionAgent(cfg)
        result: Optional[AgentRunResult] = None
        try:
            result = await asyncio.to_thread(
                agent.run, instruction, sandbox, mode, cancel_event=cancel_event
            )
        except BaseException:
            cancel_event.set()
            raise
        finally:
            final_res = result or agent.last_partial_result
            if final_res is not None:
                _populate_harbor_context(context, final_res, self.logs_dir)


class BaselineHarborAgent(_HarborBaseAgent):
    """Harbor BaseAgent running single-model BaselineReAct control on the exact same tools."""

    @staticmethod
    def name() -> str:
        return "qt-baseline-react"

    def version(self) -> Optional[str]:
        return "1.0.0"

    async def setup(self, environment: Any) -> None:
        return None

    async def run(self, instruction: str, environment: Any, context: Any) -> None:
        loop = asyncio.get_running_loop()
        sandbox = HarborEnvSandbox(environment, loop)
        cfg = auto_select_config(prefer_profile=os.environ.get("QT_FUSION_PROFILE"))
        model_override = os.environ.get("QT_BASELINE_MODEL")
        provider_override = os.environ.get("QT_BASELINE_PROVIDER")
        if model_override and provider_override:
            spec = ModelSpec(
                provider=provider_override,  # type: ignore[arg-type]
                model=model_override,
                family=provider_override,
            )
        else:
            spec = cfg.executor
        max_turns = int(os.environ.get("QT_FUSION_MAX_TURNS", str(cfg.max_turns)))
        mode = TaskMode(os.environ.get("QT_FUSION_MODE", TaskMode.TERMINAL.value))
        agent = BaselineReactAgent(spec, max_turns=max_turns)
        result = await asyncio.to_thread(agent.run, instruction, sandbox, mode)
        _populate_harbor_context(context, result, self.logs_dir)
