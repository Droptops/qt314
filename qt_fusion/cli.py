"""CLI entry point for QT-Fusion coding agent, OpenAI-compatible proxy, and AA v2.1 benchmark runner."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from qt_fusion.agent import QTFusionAgent
from qt_fusion.aa_suite import (
    build_repo_qna_tasks,
    build_swe_pr_tasks,
    build_terminal_docker_tasks,
)
from qt_fusion.bench_runner import run_head_to_head
from qt_fusion.config import TaskMode, auto_select_config, available_providers
from qt_fusion.sandbox import LocalSandbox


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="qt-fusion",
        description="QT-Fusion: Cross-Family PIE-Verified Multi-Model Coding Agent Harness",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="Check configured providers and active Fusion profile")

    p_proxy = sub.add_parser("proxy", help="Start OpenAI-compatible /v1 Fusion proxy for gBench")
    p_proxy.add_argument("--host", default="127.0.0.1")
    p_proxy.add_argument("--port", type=int, default=8315)
    p_proxy.add_argument("--profile", default=None)
    p_proxy.add_argument("--served-model-id", default="qt-fusion-v1")
    p_proxy.add_argument("--no-pie-gate", action="store_true")

    p_run = sub.add_parser("run", help="Run QT-Fusion on a single local workspace task")
    p_run.add_argument("--workdir", default=".")
    p_run.add_argument("--mode", choices=[m.value for m in TaskMode], default=TaskMode.SWE_PR.value)
    p_run.add_argument("--profile", default=None)
    p_run.add_argument("--prompt", required=True)

    p_bench = sub.add_parser("bench", help="Run controlled head-to-head Baseline vs QT-Fusion 3-pillar eval")
    p_bench.add_argument("--profile", default=None)
    p_bench.add_argument("--repo-root", default="/home/droptops/Gbench")
    p_bench.add_argument("--docker-image", default="python:3.12-slim")
    p_bench.add_argument("--pillars", nargs="+", choices=["terminal", "swe_pr", "repo_qna"], default=["terminal", "swe_pr", "repo_qna"])
    p_bench.add_argument("--max-turns", type=int, default=24)
    p_bench.add_argument("--output", default="results/qt_fusion_aa_v21_bench.json")

    args = parser.parse_args(argv)

    if args.command == "check":
        avail = available_providers()
        cfg = auto_select_config()
        print(
            json.dumps(
                {
                    "providers_configured": avail,
                    "selected_profile": cfg.profile_name,
                    "is_cross_family": cfg.is_cross_family,
                    "architect": cfg.architect.label,
                    "executor": cfg.executor.label,
                    "auditor": cfg.auditor.label,
                    "decision_model": cfg.decision_model.label if cfg.decision_model else None,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "proxy":
        import uvicorn
        from qt_fusion.openai_proxy import create_app

        cfg = auto_select_config(prefer_profile=args.profile)
        app = create_app(
            cfg,
            served_model_id=args.served_model_id,
            enable_submission_pie_gate=not args.no_pie_gate,
        )
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    if args.command == "run":
        cfg = auto_select_config(prefer_profile=args.profile)
        sandbox = LocalSandbox(args.workdir)
        agent = QTFusionAgent(cfg)
        res = agent.run(args.prompt, sandbox, mode=TaskMode(args.mode))
        print(
            json.dumps(
                {
                    "agent": res.agent_name,
                    "turns_used": res.turns_used,
                    "branches_explored": res.branches_explored,
                    "pie_audits": res.pie_audits,
                    "pie_interventions": res.pie_interventions,
                    "rollbacks": res.rollbacks,
                    "wall_time_s": res.wall_time_s,
                    "usage": res.usage,
                    "final_answer": res.final_answer,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "bench":
        cfg = auto_select_config(prefer_profile=args.profile)
        cfg.max_turns = args.max_turns
        tasks = []
        if "terminal" in args.pillars:
            tasks.extend(build_terminal_docker_tasks(image=args.docker_image))
        if "swe_pr" in args.pillars:
            tasks.extend(build_swe_pr_tasks())
        if "repo_qna" in args.pillars:
            tasks.extend(build_repo_qna_tasks(Path(args.repo_root)))

        report = run_head_to_head(
            tasks,
            fusion_config=cfg,
            output_path=Path(args.output),
        )
        print(json.dumps(
            {
                "fusion_profile": report["fusion_profile"],
                "is_cross_family": report["is_cross_family"],
                "baseline_model": report["baseline_model"],
                "baseline_composite": report["baseline_scorecard"]["aa_v21_composite_score"],
                "qt_fusion_composite": report["qt_fusion_scorecard"]["aa_v21_composite_score"],
                "delta_composite_pts": report["delta_composite_pts"],
                "output_path": args.output,
            },
            indent=2,
        ))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
