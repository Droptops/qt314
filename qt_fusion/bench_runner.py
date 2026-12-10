"""Controlled Head-to-Head 3-Pillar Benchmark Runner (AA Coding Agent Index v2.1 Mirror).

Evaluates `BaselineReactAgent` (single-model ReAct control) vs `QTFusionAgent` (Architect/Executor
Fusion + Cross-Family PIE Verifier + Git Snapshot/Rollback + k_floor=2 Branching + AST Indexer)
across all 3 Artificial Analysis Coding Agent Index v2.1 pillars:
  1. Terminal-Bench Docker CLI tasks (programmatic verifier scripts inside isolated Docker containers)
  2. FrontierCode / SWE-PR bug-fix tasks (isolated git repos + hidden regression + rubric check)
  3. SWE-Atlas Repo QnA tasks (real multi-file codebase questions with exact symbol/line verification)

Computes the exact AA v2.1 equal-weighted 3-pillar composite score:
    Composite = (Terminal_Pass_Pct + SWE_PR_Pass_Pct + Repo_QnA_Pass_Pct) / 3.0
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from qt_fusion.agent import AgentRunResult, BaselineReactAgent, QTFusionAgent
from qt_fusion.config import FusionConfig, ModelSpec, TaskMode
from qt_fusion.sandbox import DockerExecSandbox, LocalSandbox


@dataclass
class BenchTask:
    task_id: str
    pillar: TaskMode
    prompt: str
    setup_fn: Callable[[Path], Any]
    verify_fn: Callable[[Path, AgentRunResult, Any], tuple[bool, str]]
    cleanup_fn: Optional[Callable[[Any], None]] = None


@dataclass
class TaskOutcome:
    task_id: str
    pillar: str
    agent_name: str
    passed: bool
    verify_detail: str
    turns_used: int
    branches_explored: int
    pie_audits: int
    pie_interventions: int
    rollbacks: int
    wall_time_s: float
    cost_usd: float
    input_tokens: int
    output_tokens: int
    pie_verdicts: List[Dict[str, Any]] = field(default_factory=list)
    final_answer_preview: str = ""


def compute_aa_v21_scorecard(outcomes: List[TaskOutcome]) -> Dict[str, Any]:
    """Compute AA Coding Agent Index v2.1 equal-weighted 3-pillar composite scorecard."""
    by_pillar: Dict[str, List[TaskOutcome]] = {
        TaskMode.TERMINAL.value: [],
        TaskMode.SWE_PR.value: [],
        TaskMode.REPO_QNA.value: [],
    }
    for o in outcomes:
        by_pillar.setdefault(o.pillar, []).append(o)

    pillar_scores: Dict[str, Dict[str, Any]] = {}
    present_pcts: List[float] = []
    for p, rows in by_pillar.items():
        if not rows:
            pillar_scores[p] = {"n": 0, "passed": 0, "score_pct": None}
            continue
        passed = sum(1 for r in rows if r.passed)
        pct = round(100.0 * passed / len(rows), 2)
        present_pcts.append(pct)
        pillar_scores[p] = {
            "n": len(rows),
            "passed": passed,
            "score_pct": pct,
            "avg_cost_usd": round(sum(r.cost_usd for r in rows) / len(rows), 5),
            "avg_wall_s": round(sum(r.wall_time_s for r in rows) / len(rows), 2),
            "pie_interventions": sum(r.pie_interventions for r in rows),
            "rollbacks": sum(r.rollbacks for r in rows),
        }

    composite = round(sum(present_pcts) / len(present_pcts), 2) if present_pcts else 0.0
    total_cost = round(sum(o.cost_usd for o in outcomes), 5)
    total_wall = round(sum(o.wall_time_s for o in outcomes), 2)
    return {
        "aa_v21_composite_score": composite,
        "pillars": pillar_scores,
        "total_tasks": len(outcomes),
        "total_passed": sum(1 for o in outcomes if o.passed),
        "total_cost_usd": total_cost,
        "total_wall_time_s": total_wall,
        "total_pie_audits": sum(o.pie_audits for o in outcomes),
        "total_pie_interventions": sum(o.pie_interventions for o in outcomes),
        "total_rollbacks": sum(o.rollbacks for o in outcomes),
    }


def _run_docker_container(image: str, workdir: str = "/workspace") -> str:
    res = subprocess.run(
        ["docker", "run", "-d", "--rm", "-w", workdir, image, "sleep", "1800"],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _stop_docker_container(container_id: str) -> None:
    if container_id:
        subprocess.run(["docker", "rm", "-f", container_id], capture_output=True, text=True)


def run_head_to_head(
    tasks: List[BenchTask],
    *,
    fusion_config: FusionConfig,
    baseline_model: Optional[ModelSpec] = None,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run apples-to-apples Control (BaselineReactAgent) vs Treatment (QTFusionAgent)."""
    base_spec = baseline_model or fusion_config.executor
    results: Dict[str, List[TaskOutcome]] = {"baseline": [], "qt_fusion": []}

    for label in ("baseline", "qt_fusion"):
        for task in tasks:
            with tempfile.TemporaryDirectory(prefix=f"qtf_{label}_{task.task_id}_") as tmp:
                workdir = Path(tmp)
                ctx = task.setup_fn(workdir)
                try:
                    if isinstance(ctx, dict) and ctx.get("container_id"):
                        sandbox = DockerExecSandbox(
                            container_id=ctx["container_id"],
                            workdir=ctx.get("container_workdir", "/workspace"),
                        )
                    elif isinstance(ctx, dict) and ctx.get("repo_root"):
                        sandbox = LocalSandbox(ctx["repo_root"])
                    else:
                        sandbox = LocalSandbox(workdir)

                    if label == "baseline":
                        agent: Any = BaselineReactAgent(
                            base_spec,
                            max_turns=fusion_config.max_turns,
                            command_timeout_s=fusion_config.command_timeout_s,
                        )
                    else:
                        agent = QTFusionAgent(fusion_config)

                    run_res: AgentRunResult = agent.run(task.prompt, sandbox, mode=task.pillar)
                    passed, detail = task.verify_fn(workdir, run_res, ctx)
                    outcome = TaskOutcome(
                        task_id=task.task_id,
                        pillar=task.pillar.value,
                        agent_name=run_res.agent_name,
                        passed=passed,
                        verify_detail=detail,
                        turns_used=run_res.turns_used,
                        branches_explored=run_res.branches_explored,
                        pie_audits=run_res.pie_audits,
                        pie_interventions=run_res.pie_interventions,
                        rollbacks=run_res.rollbacks,
                        wall_time_s=run_res.wall_time_s,
                        cost_usd=float(run_res.usage.get("total_cost_usd", 0.0)),
                        input_tokens=int(run_res.usage.get("total_input_tokens", 0)),
                        output_tokens=int(run_res.usage.get("total_output_tokens", 0)),
                        pie_verdicts=run_res.pie_verdicts,
                        final_answer_preview=run_res.final_answer[:600],
                    )
                    results[label].append(outcome)
                    status_s = "PASS" if passed else "FAIL"
                    print(
                        f"[{label}] {task.pillar.value}/{task.task_id}: {status_s} "
                        f"(turns={outcome.turns_used}, pie={outcome.pie_audits}/{outcome.pie_interventions}, "
                        f"rb={outcome.rollbacks}, ${outcome.cost_usd:.4f}, {outcome.wall_time_s:.1f}s) :: {detail[:120]}",
                        flush=True,
                    )
                    if output_path:
                        output_path.parent.mkdir(parents=True, exist_ok=True)
                        partial = {
                            "status": "in_progress",
                            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "fusion_profile": fusion_config.profile_name,
                            "baseline_model": base_spec.label,
                            "outcomes": {k: [vars(o) for o in v] for k, v in results.items()},
                        }
                        output_path.write_text(json.dumps(partial, indent=2), encoding="utf-8")
                finally:
                    if task.cleanup_fn is not None:
                        try:
                            task.cleanup_fn(ctx)
                        except Exception:
                            pass

    base_card = compute_aa_v21_scorecard(results["baseline"])
    fusion_card = compute_aa_v21_scorecard(results["qt_fusion"])
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fusion_profile": fusion_config.profile_name,
        "is_cross_family": fusion_config.is_cross_family,
        "baseline_model": base_spec.label,
        "delta_composite_pts": round(
            fusion_card["aa_v21_composite_score"] - base_card["aa_v21_composite_score"], 2
        ),
        "baseline_scorecard": base_card,
        "qt_fusion_scorecard": fusion_card,
        "outcomes": {
            k: [vars(o) for o in v]
            for k, v in results.items()
        },
    }
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
