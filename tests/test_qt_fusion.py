"""Unit and mocked end-to-end tests for the QT-Fusion Coding Agent Harness."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pytest

from qt_fusion.agent import BaselineReactAgent, QTFusionAgent
from qt_fusion.bench_runner import TaskOutcome, compute_aa_v21_scorecard
from qt_fusion.config import (
    FusionConfig,
    ModelSpec,
    PIEThresholds,
    TaskMode,
    make_gemini_openai_fusion,
    make_openai_dual_tier_fusion,
)
from qt_fusion.openai_proxy import QTFusionProxyEngine
from qt_fusion.pie_verifier import (
    BranchCandidate,
    CrossFamilyPIEVerifier,
    platt_shrink,
    select_surviving_branches,
)
from qt_fusion.providers import DecisionResult, LLMResponse, ToolCall, UnifiedLLMClient, UsageTracker
from qt_fusion.repo_indexer import RepoIndex
from qt_fusion.sandbox import LocalSandbox


class MockLLMClient(UnifiedLLMClient):
    """Deterministic mock client for testing multi-model Fusion & Gemini Decisions PIE loops."""

    def __init__(
        self,
        chat_responses: List[LLMResponse],
        decision_responses: Optional[List[Dict[str, DecisionResult]]] = None,
    ) -> None:
        super().__init__(tracker=UsageTracker())
        self._chat_queue = list(chat_responses)
        self._dec_queue = list(decision_responses or [])
        self.chat_calls: List[Dict[str, Any]] = []
        self.decision_calls: List[Dict[str, Any]] = []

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
        self.chat_calls.append({"spec": spec, "role": role, "n_messages": len(messages)})
        if not self._chat_queue:
            raise AssertionError(f"Unexpected chat call for role={role}")
        resp = self._chat_queue.pop(0)
        self.tracker.record(role, spec.model, spec.provider, resp.input_tokens or 100, resp.output_tokens or 50, 0.01)
        return resp

    def decide_gemini(
        self,
        *,
        shared_input: str,
        questions: Dict[str, Dict[str, Any]],
        model: str = "models/gemini-decision-1",
        role: str = "pie_decision",
    ) -> Dict[str, DecisionResult]:
        self.decision_calls.append({"model": model, "role": role, "qids": sorted(questions.keys())})
        if not self._dec_queue:
            raise AssertionError(f"Unexpected decide_gemini call for role={role}")
        self.tracker.record(role, model, "gemini", 500, 0, 0.01)
        return self._dec_queue.pop(0)


def test_cross_family_fusion_config() -> None:
    cfg = make_gemini_openai_fusion()
    assert cfg.is_cross_family is True
    assert cfg.architect.model == "gemini-4-carbon"
    assert cfg.executor.model == "gpt-6.2-sol"
    assert cfg.auditor.model == "gpt-6-luna"
    assert cfg.decision_model is not None and "gemini-decision-1" in cfg.decision_model.model

    cfg2 = make_openai_dual_tier_fusion()
    assert cfg2.is_cross_family is True  # openai-sol executor vs openai-luna auditor


def test_c2_state_floor_prevents_fatal_collapse() -> None:
    thresholds = PIEThresholds(k_floor=2, tau_fatal=0.40)
    # Even when ALL 3 branches score below tau_fatal=0.40, k_floor=2 preserves the top 2!
    cands = [
        BranchCandidate("b1", "s1", "d1", False, 0.15, False, 0.2),
        BranchCandidate("b2", "s2", "d2", False, 0.35, True, 0.5),
        BranchCandidate("b3", "s3", "d3", True, 0.25, True, 0.6),
    ]
    survivors = select_surviving_branches(cands, thresholds)
    assert len(survivors) == 2
    assert survivors[0].branch_id == "b3"  # test_passed=True ranks first
    assert survivors[1].branch_id == "b2"


def test_platt_shrink_moderates_overconfidence() -> None:
    assert 0.80 < platt_shrink(0.99, shrink=0.85) < 0.99
    assert abs(platt_shrink(0.50) - 0.50) < 1e-6


def test_repo_indexer_ast_and_callers(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "math_ops.py").write_text(
        "def helper(x):\n    return x + 1\n\nclass Engine:\n    def run(self, v):\n        return helper(v)\n",
        encoding="utf-8",
    )
    idx = RepoIndex(tmp_path)
    hits = idx.search_symbols("helper")
    assert hits and hits[0].qualified_name == "helper"
    callers = idx.find_callers("helper")
    assert any("Engine.run" in c for c in callers)
    span = idx.read_span("pkg/math_ops.py", 1, 3)
    assert "def helper(x):" in span


def test_local_sandbox_git_snapshot_and_rollback(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    sb = LocalSandbox(tmp_path)
    snap = sb.create_git_snapshot("init")
    assert snap is not None

    sb.write_file("app.py", "VALUE = 999\n")
    sb.write_file("stray_debug.txt", "junk\n")
    assert "VALUE = 999" in (tmp_path / "app.py").read_text(encoding="utf-8")

    assert sb.rollback_git_snapshot(snap) is True
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert not (tmp_path / "stray_debug.txt").exists()


def test_pie_verifier_catches_defect_and_forces_revision(tmp_path: Path) -> None:
    (tmp_path / "bug.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    cfg = make_gemini_openai_fusion()
    # Turn 1: Architect plan
    # Turn 2: Executor writes incomplete fix & calls submit_final
    # PIE Audit #1: gemini-decision-1 scores low + auditor flags defect -> revise!
    # Turn 3: Executor writes real fix & calls submit_final
    # PIE Audit #2: gemini-decision-1 scores high -> accept!
    mock_client = MockLLMClient(
        chat_responses=[
            LLMResponse(text="Plan: fix add() in bug.py", model="gemini-4-carbon", provider="gemini"),
            LLMResponse(
                text="Applying initial patch",
                tool_calls=[
                    ToolCall("c1", "write_file", {"path": "bug.py", "content": "def add(a, b):\n    return a + b + 1\n"}),
                    ToolCall("c2", "submit_final", {"summary": "Fixed add", "verification_evidence": "edited bug.py"}),
                ],
                model="gpt-6.2-sol",
                provider="openai",
            ),
            # Auditor detailed critique triggered by low PIE decision #1
            LLMResponse(
                text='{"solves_root_cause_prob": 0.2, "rubric_score_0_to_4": 1.0, "blocking_defects": ["Off-by-one +1 in add()"], "non_blocking_notes": [], "recommended_action": "revise", "fix_instructions": "Return a + b without +1"}',
                model="gpt-6-luna",
                provider="openai",
            ),
            LLMResponse(
                text="Fixing off-by-one",
                tool_calls=[
                    ToolCall("c3", "write_file", {"path": "bug.py", "content": "def add(a, b):\n    return a + b\n"}),
                    ToolCall("c4", "submit_final", {"summary": "Fixed add properly", "verification_evidence": "assert add(2,3)==5"}),
                ],
                model="gpt-6.2-sol",
                provider="openai",
            ),
        ],
        decision_responses=[
            {
                "solves_root_cause": DecisionResult("solves_root_cause", "noul", 0.65, noul=0.45),
                "zero_blocking_defects": DecisionResult("zero_blocking_defects", "noul", 0.62, noul=0.42),
                "clean_minimal_diff": DecisionResult("clean_minimal_diff", "noul", 0.80, noul=0.80),
                "maintainer_rubric": DecisionResult("maintainer_rubric", "score", 0.72, score=2.1),
                "branch_action": DecisionResult("branch_action", "choice", 0.82, choice="revise"),
            },
            {
                "solves_root_cause": DecisionResult("solves_root_cause", "noul", 0.96, noul=0.96),
                "zero_blocking_defects": DecisionResult("zero_blocking_defects", "noul", 0.95, noul=0.95),
                "clean_minimal_diff": DecisionResult("clean_minimal_diff", "noul", 0.94, noul=0.94),
                "maintainer_rubric": DecisionResult("maintainer_rubric", "score", 0.93, score=3.85),
                "branch_action": DecisionResult("branch_action", "choice", 0.95, choice="accept"),
            },
        ],
    )

    agent = QTFusionAgent(cfg, client=mock_client)
    res = agent.run("Fix add(a, b) in bug.py", LocalSandbox(tmp_path), mode=TaskMode.SWE_PR)
    assert res.pie_audits == 2
    assert res.pie_interventions == 1
    assert res.branches_explored == 1
    assert "return a + b\n" in (tmp_path / "bug.py").read_text(encoding="utf-8")
    assert len(mock_client.decision_calls) == 2


def test_pie_fatal_triggers_rollback_and_branch2(tmp_path: Path) -> None:
    (tmp_path / "bug.py").write_text("def mul(a, b):\n    return a + b\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    cfg = make_gemini_openai_fusion()
    mock_client = MockLLMClient(
        chat_responses=[
            LLMResponse(text="Branch 1 plan", model="gemini-4-carbon", provider="gemini"),
            LLMResponse(
                text="Bad patch",
                tool_calls=[
                    ToolCall("b1", "write_file", {"path": "bug.py", "content": "def mul(a, b):\n    return 0\n"}),
                    ToolCall("b2", "submit_final", {"summary": "bad", "verification_evidence": "none"}),
                ],
                model="gpt-6.2-sol",
                provider="openai",
            ),
            LLMResponse(
                text='{"solves_root_cause_prob": 0.05, "rubric_score_0_to_4": 0.2, "blocking_defects": ["Returns constant 0"], "non_blocking_notes": [], "recommended_action": "branch", "fix_instructions": "Rollback and multiply"}',
                model="gpt-6-luna",
                provider="openai",
            ),
            LLMResponse(text="Branch 2 orthogonal plan: return a * b", model="gemini-4-carbon", provider="gemini"),
            LLMResponse(
                text="Clean patch",
                tool_calls=[
                    ToolCall("b3", "write_file", {"path": "bug.py", "content": "def mul(a, b):\n    return a * b\n"}),
                    ToolCall("b4", "submit_final", {"summary": "Fixed mul", "verification_evidence": "assert mul(3,4)==12"}),
                ],
                model="gpt-6.2-sol",
                provider="openai",
            ),
        ],
        decision_responses=[
            {
                "solves_root_cause": DecisionResult("solves_root_cause", "noul", 0.92, noul=0.08),
                "zero_blocking_defects": DecisionResult("zero_blocking_defects", "noul", 0.94, noul=0.06),
                "clean_minimal_diff": DecisionResult("clean_minimal_diff", "noul", 0.70, noul=0.70),
                "maintainer_rubric": DecisionResult("maintainer_rubric", "score", 0.90, score=0.4),
                "branch_action": DecisionResult("branch_action", "choice", 0.91, choice="branch"),
            },
            {
                "solves_root_cause": DecisionResult("solves_root_cause", "noul", 0.98, noul=0.98),
                "zero_blocking_defects": DecisionResult("zero_blocking_defects", "noul", 0.97, noul=0.97),
                "clean_minimal_diff": DecisionResult("clean_minimal_diff", "noul", 0.96, noul=0.96),
                "maintainer_rubric": DecisionResult("maintainer_rubric", "score", 0.95, score=3.95),
                "branch_action": DecisionResult("branch_action", "choice", 0.97, choice="accept"),
            },
        ],
    )
    agent = QTFusionAgent(cfg, client=mock_client)
    res = agent.run("Fix mul(a, b)", LocalSandbox(tmp_path), mode=TaskMode.SWE_PR)
    assert res.branches_explored == 2
    assert res.rollbacks == 1
    assert res.pie_interventions == 1
    assert "return a * b\n" in (tmp_path / "bug.py").read_text(encoding="utf-8")


def test_repo_qna_abstain_and_dig(tmp_path: Path) -> None:
    (tmp_path / "core.py").write_text("MAGIC_LIMIT = 42\ndef check(): return MAGIC_LIMIT\n", encoding="utf-8")
    cfg = make_gemini_openai_fusion()
    mock_client = MockLLMClient(
        chat_responses=[
            LLMResponse(text="Plan: inspect core.py", model="gemini-4-carbon", provider="gemini"),
            LLMResponse(
                text="",
                tool_calls=[ToolCall("q1", "submit_final", {"summary": "Limit is probably 100", "verification_evidence": "guessed"})],
                model="gpt-6.2-sol",
                provider="openai",
            ),
            # Auditor flags ungrounded guess
            LLMResponse(
                text='{"grounded_prob": 0.1, "quality_score_0_to_4": 0.5, "ungrounded_or_missing": ["Guessed 100 without reading core.py"], "dig_query": "read core.py"}',
                model="gpt-6-luna",
                provider="openai",
            ),
            LLMResponse(
                text="",
                tool_calls=[
                    ToolCall("q2", "read_file", {"path": "core.py", "start_line": 1, "end_line": 10}),
                    ToolCall("q3", "submit_final", {"summary": "MAGIC_LIMIT is 42 (core.py:1)", "verification_evidence": "core.py:1"}),
                ],
                model="gpt-6.2-sol",
                provider="openai",
            ),
        ],
        decision_responses=[
            {
                "claims_grounded": DecisionResult("claims_grounded", "noul", 0.92, noul=0.08),
                "question_completely_answered": DecisionResult("question_completely_answered", "noul", 0.85, noul=0.15),
                "qna_quality": DecisionResult("qna_quality", "score", 0.90, score=0.5),
            },
            {
                "claims_grounded": DecisionResult("claims_grounded", "noul", 0.97, noul=0.97),
                "question_completely_answered": DecisionResult("question_completely_answered", "noul", 0.96, noul=0.96),
                "qna_quality": DecisionResult("qna_quality", "score", 0.95, score=3.9),
            },
        ],
    )
    agent = QTFusionAgent(cfg, client=mock_client)
    res = agent.run("What is MAGIC_LIMIT?", LocalSandbox(tmp_path), mode=TaskMode.REPO_QNA)
    assert res.pie_interventions == 1
    assert "42" in res.final_answer


def test_openai_proxy_routes_architect_and_executor() -> None:
    cfg = make_gemini_openai_fusion()
    mock_client = MockLLMClient(
        chat_responses=[
            LLMResponse(text="Turn 1 plan", model="gemini-4-carbon", provider="gemini"),
            LLMResponse(text="Turn 2 exec", model="gpt-6.2-sol", provider="openai"),
        ]
    )
    engine = QTFusionProxyEngine(cfg, enable_submission_pie_gate=False, client=mock_client)
    r1 = engine.handle_chat_completions({"messages": [{"role": "user", "content": "Solve task"}]})
    assert r1["qt_fusion_meta"]["routed_role"] == "architect"
    r2 = engine.handle_chat_completions(
        {
            "messages": [
                {"role": "user", "content": "Solve task"},
                {"role": "assistant", "content": "ls"},
                {"role": "user", "content": "ok"},
            ]
        }
    )
    assert r2["qt_fusion_meta"]["routed_role"] == "executor"
    assert engine.architect_routes == 1 and engine.executor_routes == 1


def test_aa_v21_scorecard_composite() -> None:
    outcomes = [
        TaskOutcome("t1", "terminal", "qt", True, "ok", 5, 1, 1, 0, 0, 10.0, 0.05, 1000, 300),
        TaskOutcome("t2", "terminal", "qt", False, "fail", 8, 1, 2, 1, 0, 15.0, 0.08, 1500, 400),
        TaskOutcome("s1", "swe_pr", "qt", True, "ok", 6, 1, 1, 0, 0, 12.0, 0.07, 1200, 350),
        TaskOutcome("q1", "repo_qna", "qt", True, "ok", 4, 1, 1, 0, 0, 6.0, 0.03, 900, 200),
    ]
    card = compute_aa_v21_scorecard(outcomes)
    # (50.0 + 100.0 + 100.0) / 3 = 83.33
    assert card["aa_v21_composite_score"] == 83.33
    assert card["pillars"]["terminal"]["score_pct"] == 50.0
    assert card["pillars"]["swe_pr"]["score_pct"] == 100.0
    assert card["pillars"]["repo_qna"]["score_pct"] == 100.0


def test_trifamily_failover_recovers_from_safety_block(tmp_path: Path) -> None:
    from qt_fusion.config import make_trifamily_fusion

    class FailoverMockClient(MockLLMClient):
        def chat(self, spec: ModelSpec, messages: Sequence[Dict[str, Any]], **kwargs: Any) -> LLMResponse:
            self.chat_calls.append({"spec": spec, "role": kwargs.get("role", ""), "n_messages": len(messages)})
            if spec.provider == "gemini":
                raise RuntimeError("Error code: 400 - Input blocked by safety filters")
            return self._chat_queue.pop(0)

    cfg = make_trifamily_fusion()
    cfg.enable_pie_gating = False
    mock = FailoverMockClient(
        chat_responses=[
            LLMResponse(text="Plan: run check", model="claude-opus-5-5", provider="anthropic"),
            LLMResponse(
                text="",
                tool_calls=[ToolCall("f1", "submit_final", {"summary": "Recovered via Anthropic", "verification_evidence": "ok"})],
                model="claude-opus-5-5",
                provider="anthropic",
            ),
        ]
    )
    agent = QTFusionAgent(cfg, client=mock)
    res = agent.run("Security XSS test task", LocalSandbox(tmp_path), mode=TaskMode.TERMINAL)
    assert "Recovered via Anthropic" in res.final_answer
    assert any(c["role"].endswith("_failover_anthropic") for c in mock.chat_calls)


def test_compaction_preserves_recent_tools_and_compacts_old() -> None:
    from qt_fusion.agent import _compact_messages_for_llm

    big = "X" * 3000
    msgs: List[Dict[str, Any]] = [{"role": "user", "content": "task"}]
    for i in range(8):
        msgs.append({"role": "assistant", "content": "", "_gemini_thought_signatures": [f"sig{i}"], "tool_calls": [{"id": f"c{i}"}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "name": "read_file", "content": f"TOOL_{i}_" + big})

    compacted = _compact_messages_for_llm(msgs, keep_recent_tools=4, max_old_tool_chars=900)
    assert len(compacted) == len(msgs)
    # First 4 tool outputs should be compacted, last 4 kept verbatim
    tool_msgs = [m for m in compacted if m["role"] == "tool"]
    assert "[compacted" in tool_msgs[0]["content"]
    assert "[compacted" in tool_msgs[3]["content"]
    assert "[compacted" not in tool_msgs[4]["content"]
    assert len(tool_msgs[7]["content"]) > 3000
    # Thought signatures untouched and original list unmutated
    assert compacted[1]["_gemini_thought_signatures"] == ["sig0"]
    assert "[compacted" not in msgs[2]["content"]


def test_forced_final_synthesis_prevents_empty_answer_on_budget_exhaustion(tmp_path: Path) -> None:
    (tmp_path / "settings.py").write_text("HARBOR_VERSION = '0.20.0'\nTRIAL_MAX_RETRIES = 3\n", encoding="utf-8")
    cfg = make_gemini_openai_fusion()
    cfg.max_turns = 2
    cfg.enable_pie_gating = False
    mock_client = MockLLMClient(
        chat_responses=[
            LLMResponse(text="Plan: inspect settings.py", model="gemini-4-carbon", provider="gemini"),
            LLMResponse(
                text="",
                tool_calls=[ToolCall("t1", "read_file", {"path": "settings.py", "start_line": 1, "end_line": 10})],
                model="gpt-6.2-sol",
                provider="openai",
            ),
            LLMResponse(
                text="",
                tool_calls=[ToolCall("t2", "read_file", {"path": "settings.py", "start_line": 1, "end_line": 10})],
                model="gpt-6.2-sol",
                provider="openai",
            ),
            # Forced final synthesis call (tools=[]) triggered when budget expires with empty branch_summary
            LLMResponse(
                text="HARBOR_VERSION is 0.20.0 (settings.py:1) and TRIAL_MAX_RETRIES is 3 (settings.py:2).",
                model="gemini-4-carbon",
                provider="gemini",
            ),
        ]
    )
    agent = QTFusionAgent(cfg, client=mock_client)
    res = agent.run("What are HARBOR_VERSION and TRIAL_MAX_RETRIES?", LocalSandbox(tmp_path), mode=TaskMode.REPO_QNA)
    assert "0.20.0" in res.final_answer
    assert "settings.py:1" in res.final_answer
    assert any(c["role"] == "forced_final_synthesis" for c in mock_client.chat_calls)


def test_adaptive_branching_does_not_starve_branch1(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("X = 1\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    cfg = make_gemini_openai_fusion()
    cfg.max_turns = 14
    cfg.enable_pie_gating = False
    # Branch 1 takes 10 turns (> max_turns // 2 = 7!) and succeeds without premature cutoff/rollback
    responses = [LLMResponse(text="Plan", model="gemini-4-carbon", provider="gemini")]
    for i in range(9):
        responses.append(
            LLMResponse(
                text="",
                tool_calls=[ToolCall(f"r{i}", "read_file", {"path": "app.py", "start_line": 1, "end_line": 5})],
                model="gpt-6.2-sol",
                provider="openai",
            )
        )
    responses.append(
        LLMResponse(
            text="Done",
            tool_calls=[
                ToolCall("w1", "write_file", {"path": "app.py", "content": "X = 2\n"}),
                ToolCall("s1", "submit_final", {"summary": "Updated X=2", "verification_evidence": "verified"}),
            ],
            model="gpt-6.2-sol",
            provider="openai",
        )
    )
    agent = QTFusionAgent(cfg, client=MockLLMClient(responses))
    res = agent.run("Set X = 2 in app.py", LocalSandbox(tmp_path), mode=TaskMode.SWE_PR)
    assert res.branches_explored == 1
    assert res.rollbacks == 0
    assert "X = 2" in (tmp_path / "app.py").read_text(encoding="utf-8")


def test_prompt_guided_repo_index_finds_constants_and_target_file(tmp_path: Path) -> None:
    # Create 40 alphabetical decoy files so target file would be cut off by naive repo_map(max_files=35)
    for i in range(40):
        (tmp_path / f"a_decoy_{i:02d}.py").write_text(f"def decoy_{i}():\n    return {i}\n", encoding="utf-8")
    (tmp_path / "z_eval").mkdir()
    (tmp_path / "z_eval" / "terminal_bench.py").write_text(
        "TERMINAL_BENCH_TRIALS = 5\nTRIAL_MAX_RETRIES = 3\ndef require_task_metadata_blocked():\n    return '169.254.169.254'\n",
        encoding="utf-8",
    )
    idx = RepoIndex(tmp_path)
    ctx = idx.relevant_context_for_prompt(
        "In `terminal_bench`, what are `TERMINAL_BENCH_TRIALS`, `TRIAL_MAX_RETRIES`, and `require_task_metadata_blocked`?"
    )
    assert "z_eval/terminal_bench.py" in ctx
    assert "TERMINAL_BENCH_TRIALS" in ctx
    assert "TRIAL_MAX_RETRIES" in ctx
    assert "require_task_metadata_blocked" in ctx


def test_pie_cross_family_confirmation_rescues_cautious_decision() -> None:
    cfg = make_gemini_openai_fusion()
    mock = MockLLMClient(
        chat_responses=[
            LLMResponse(
                text='{"solves_root_cause_prob": 0.92, "rubric_score_0_to_4": 3.6, "blocking_defects": [], "non_blocking_notes": ["Could add docstring"], "recommended_action": "accept", "fix_instructions": ""}',
                model="gpt-6-luna",
                provider="openai",
            )
        ],
        decision_responses=[
            {
                "solves_root_cause": DecisionResult("solves_root_cause", "noul", 0.78, noul=0.76),
                "zero_blocking_defects": DecisionResult("zero_blocking_defects", "noul", 0.76, noul=0.74),
                "clean_minimal_diff": DecisionResult("clean_minimal_diff", "noul", 0.85, noul=0.85),
                "maintainer_rubric": DecisionResult("maintainer_rubric", "score", 0.80, score=3.1),
                "branch_action": DecisionResult("branch_action", "choice", 0.70, choice="revise"),
            }
        ],
    )
    verifier = CrossFamilyPIEVerifier(mock, cfg)
    verdict = verifier.audit_swe_patch(issue_statement="Fix bug", git_diff="+fix", test_output="10 passed")
    assert verdict.approved is True
    assert verdict.action == "accept"
    assert verdict.non_blocking_notes == ["Could add docstring"]


def test_git_diff_with_untracked_includes_new_test_file(tmp_path: Path) -> None:
    (tmp_path / "mod.py").write_text("VAL = 1\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    sb = LocalSandbox(tmp_path)
    sb.write_file("mod.py", "VAL = 2\n")
    sb.write_file("tests/test_new.py", "def test_val():\n    assert True\n")
    full_diff = sb.git_diff_with_untracked()
    assert "+VAL = 2" in full_diff
    assert "UNTRACKED FILE: tests/test_new.py" in full_diff
    assert "def test_val():" in full_diff


def test_openai_luna_sets_reasoning_effort_none_with_tools() -> None:
    captured: Dict[str, Any] = {}

    class FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            captured.update(kwargs)

            class FakeMsg:
                content = "ok"
                tool_calls = []

            class FakeChoice:
                message = FakeMsg()

            class FakeUsage:
                prompt_tokens = 10
                completion_tokens = 5

            class FakeResp:
                choices = [FakeChoice()]
                usage = FakeUsage()

            return FakeResp()

    class FakeOAI:
        class chat:
            completions = FakeCompletions()

    client = UnifiedLLMClient()
    client._openai_clients["__default__"] = FakeOAI()
    spec = ModelSpec(provider="openai", model="gpt-6-luna", family="openai", reasoning_effort="high")
    client._chat_openai(
        spec,
        [{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "run_shell", "parameters": {"type": "object"}}}],
    )
    assert captured["reasoning_effort"] == "none"


def test_anthropic_merges_consecutive_tool_and_user_messages() -> None:
    captured: Dict[str, Any] = {}

    class FakeMessages:
        def create(self, **kwargs: Any) -> Any:
            captured.update(kwargs)

            class FakeBlock:
                type = "text"
                text = "done"

            class FakeUsage:
                input_tokens = 10
                output_tokens = 5

            class FakeResp:
                content = [FakeBlock()]
                usage = FakeUsage()

            return FakeResp()

    class FakeAnt:
        messages = FakeMessages()

    client = UnifiedLLMClient()
    client._anthropic_client = FakeAnt()
    spec = ModelSpec(provider="anthropic", model="claude-opus-5-5", family="anthropic")
    client._chat_anthropic(
        spec,
        [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "a.1/2", "function": {"name": "run_shell", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "a.1/2", "name": "run_shell", "content": "out1"},
            {"role": "tool", "tool_call_id": "a.1/3", "name": "run_shell", "content": "out2"},
            {"role": "user", "content": "budget notice"},
        ],
    )
    msgs = captured["messages"]
    # Must strictly alternate user -> assistant -> user (all 3 consecutive user/tool entries merged!)
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert len(msgs[2]["content"]) == 3
    assert msgs[1]["content"][0]["id"] == "a_1_2"
    assert msgs[2]["content"][0]["tool_use_id"] == "a_1_2"


# ======================================================================
# QT-Fusion v3 General Reliability & Escalation Unit Tests
# ======================================================================


def test_v3_base_sandbox_write_file_is_byte_exact(tmp_path: Path) -> None:
    """BaseSandbox.write_file() must never append a stray trailing newline (fixes FASTA/JSONL corruption)."""
    import base64 as _b64
    import re as _re
    from qt_fusion.sandbox import BaseSandbox, ExecResult

    class ShellCaptureSandbox(BaseSandbox):
        def __init__(self, root: Path) -> None:
            self.root = root
            self.commands: List[str] = []

        def run(self, command: str, timeout_s: int = 120) -> ExecResult:
            self.commands.append(command)
            # Execute the base64 heredoc or empty-truncate command deterministically in Python
            m_b64 = _re.search(r"base64 -d <<'([^']+)' > (\S+)\n(.*)\n\1$", command, _re.DOTALL)
            if m_b64:
                out_path = Path(m_b64.group(2).strip("'\""))
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(_b64.b64decode(m_b64.group(3)))
                return ExecResult(command, 0, "", "", 0.01)
            m_empty = _re.search(r": > (\S+)$", command)
            if m_empty:
                out_path = Path(m_empty.group(1).strip("'\""))
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(b"")
                return ExecResult(command, 0, "", "", 0.01)
            raise AssertionError(f"Unexpected write_file shell command: {command}")

    sb = ShellCaptureSandbox(tmp_path)

    # 1. FASTA with trailing newline -> exact 4 lines (no blank 5th line)
    fasta = ">p1_f\nACGT\n>p1_r\nTGCA\n"
    p_fasta = tmp_path / "primers.fasta"
    sb.write_file(str(p_fasta), fasta)
    assert p_fasta.read_text(encoding="utf-8") == fasta
    assert [line.rstrip() for line in p_fasta.read_text(encoding="utf-8").splitlines()] == [">p1_f", "ACGT", ">p1_r", "TGCA"]

    # 2. JSONL with trailing newline -> exact 1 line parseable by json.loads
    jsonl = '{"file_path": "/app/bottle.py", "cwe_id": ["cwe-93"]}\n'
    p_jsonl = tmp_path / "report.jsonl"
    sb.write_file(str(p_jsonl), jsonl)
    assert p_jsonl.read_bytes() == jsonl.encode("utf-8")
    assert len(p_jsonl.read_text(encoding="utf-8").splitlines()) == 1

    # 3. Content without trailing newline -> exact bytes preserved
    p_nonl = tmp_path / "no_nl.txt"
    sb.write_file(str(p_nonl), "exact_no_newline")
    assert p_nonl.read_bytes() == b"exact_no_newline"

    # 4. Empty file -> exact 0 bytes
    p_empty = tmp_path / "empty.txt"
    sb.write_file(str(p_empty), "")
    assert p_empty.read_bytes() == b""


def test_v3_empty_response_failover_reaches_openai_third_family(tmp_path: Path) -> None:
    """When Gemini safety-blocks and Claude returns silent empty '', immediately fail over to OpenAI gpt-6.2-sol."""
    from qt_fusion.config import make_trifamily_fusion

    class DualRefusalMockClient(MockLLMClient):
        def chat(self, spec: ModelSpec, messages: Sequence[Dict[str, Any]], **kwargs: Any) -> LLMResponse:
            self.chat_calls.append({"spec": spec, "role": kwargs.get("role", ""), "n_messages": len(messages)})
            if spec.provider == "gemini":
                raise RuntimeError("Error code: 400 - Input blocked by safety filters")
            if spec.provider == "anthropic":
                return LLMResponse(text="", tool_calls=[], model=spec.model, provider="anthropic")
            return self._chat_queue.pop(0)

    cfg = make_trifamily_fusion()
    assert cfg.fallback_executor is not None and cfg.fallback_executor.model == "gpt-6.2-sol"
    assert cfg.executor.max_output_tokens == 16384
    cfg.enable_pie_gating = False

    mock = DualRefusalMockClient(
        chat_responses=[
            # Turn 1 architect_plan: Claude returns empty -> fails over to OpenAI gpt-6.2-sol!
            LLMResponse(text="Plan: inspect and write output", model="gpt-6.2-sol", provider="openai"),
            # Turn 2 executor: Gemini throws safety block -> Claude returns empty -> OpenAI gpt-6.2-sol executes tool!
            LLMResponse(
                text="",
                tool_calls=[ToolCall("o1", "write_file", {"path": "out.txt", "content": "solved\n"})],
                model="gpt-6.2-sol",
                provider="openai",
            ),
            # Turn 3 executor: Gemini & Anthropic are now sticky-excluded -> routes directly to OpenAI!
            LLMResponse(
                text="",
                tool_calls=[ToolCall("o2", "submit_final", {"summary": "Solved via OpenAI 3rd family", "verification_evidence": "out.txt written"})],
                model="gpt-6.2-sol",
                provider="openai",
            ),
        ]
    )
    agent = QTFusionAgent(cfg, client=mock)
    res = agent.run("Security audit benchmark task", LocalSandbox(tmp_path), mode=TaskMode.TERMINAL)
    assert "Solved via OpenAI 3rd family" in res.final_answer
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "solved\n"
    # Turn 3 should NOT have retried Gemini or Anthropic (sticky-excluded after safety block + 2 empty turns)
    turn3_calls = mock.chat_calls[-1:]
    assert turn3_calls[0]["spec"].provider == "openai"
    assert sum(1 for c in mock.chat_calls if c["spec"].provider == "gemini") == 1


def test_v3_consecutive_empty_turns_cap_terminates_cleanly(tmp_path: Path) -> None:
    """If ALL providers return empty responses, stop after max_consecutive_empty_turns instead of burning 32 turns."""
    from qt_fusion.config import make_trifamily_fusion

    class AllEmptyMockClient(MockLLMClient):
        def chat(self, spec: ModelSpec, messages: Sequence[Dict[str, Any]], **kwargs: Any) -> LLMResponse:
            self.chat_calls.append({"spec": spec, "role": kwargs.get("role", ""), "n_messages": len(messages)})
            return LLMResponse(text="", tool_calls=[], model=spec.model, provider=spec.provider)

    cfg = make_trifamily_fusion()
    cfg.max_turns = 20
    cfg.thresholds = PIEThresholds(max_consecutive_empty_turns=3)
    cfg.enable_pie_gating = False

    mock = AllEmptyMockClient([])
    agent = QTFusionAgent(cfg, client=mock)
    res = agent.run("All empty test", LocalSandbox(tmp_path), mode=TaskMode.TERMINAL)
    # 1 architect_plan + 3 capped executor empty turns = 4 trajectory entries (NOT 21!)
    assert res.turns_used == 4


def test_v3_sustained_architect_escalation_on_stuck_loop_and_pie_reject(tmp_path: Path) -> None:
    """Stuck loops and PIE rejections must escalate to Architect for `escalation_turns` sustained turns."""
    from qt_fusion.config import make_trifamily_fusion

    cfg = make_trifamily_fusion()
    cfg.thresholds = PIEThresholds(stuck_loop_threshold=2, escalation_turns=2)
    cfg.enable_pie_gating = True

    mock = MockLLMClient(
        chat_responses=[
            # Turn 1: architect plan
            LLMResponse(text="Plan: run failing command then fix", model="claude-opus-5-5", provider="anthropic"),
            # Turn 2: executor fails cmd
            LLMResponse(text="", tool_calls=[ToolCall("e1", "run_shell", {"command": "exit 1"})], model="gemini-4-neon", provider="gemini"),
            # Turn 3: executor fails same cmd -> triggers stuck_loop_threshold=2!
            LLMResponse(text="", tool_calls=[ToolCall("e2", "run_shell", {"command": "exit 1"})], model="gemini-4-neon", provider="gemini"),
            # Turn 4: architect_rescue turn 1 of 2
            LLMResponse(text="", tool_calls=[ToolCall("a1", "write_file", {"path": "ans.txt", "content": "v1\n"})], model="claude-opus-5-5", provider="anthropic"),
            # Turn 5: architect_rescue turn 2 of 2 -> submits (rejected by PIE!)
            LLMResponse(
                text="",
                tool_calls=[ToolCall("a2", "submit_final", {"summary": "v1", "verification_evidence": "wrote ans.txt v1 and checked output ok"})],
                model="claude-opus-5-5",
                provider="anthropic",
            ),
            # PIE auditor #1 critique
            LLMResponse(
                text='{"all_requirements_prob": 0.3, "completion_score_0_to_4": 1.0, "missing_or_failed": ["Need v2"], "recommended_action": "revise", "next_verification_command": "write v2"}',
                model="gpt-6-luna",
                provider="openai",
            ),
            # Turn 6: PIE rejection must escalate revision back to architect_rescue!
            LLMResponse(
                text="",
                tool_calls=[
                    ToolCall("a3", "write_file", {"path": "ans.txt", "content": "v2\n"}),
                    ToolCall("a4", "submit_final", {"summary": "v2", "verification_evidence": "verified ans.txt equals v2 with exit=0"}),
                ],
                model="claude-opus-5-5",
                provider="anthropic",
            ),
        ],
        decision_responses=[
            {
                "all_requirements_verified": DecisionResult("all_requirements_verified", "noul", 0.85, noul=0.35),
                "trajectory_healthy": DecisionResult("trajectory_healthy", "choice", 0.85, choice="revise"),
                "completion_score": DecisionResult("completion_score", "score", 0.85, score=1.5),
            },
            {
                "all_requirements_verified": DecisionResult("all_requirements_verified", "noul", 0.98, noul=0.98),
                "trajectory_healthy": DecisionResult("trajectory_healthy", "choice", 0.98, choice="accept"),
                "completion_score": DecisionResult("completion_score", "score", 0.98, score=3.9),
            },
        ],
    )
    agent = QTFusionAgent(cfg, client=mock)
    res = agent.run("Write v2 to ans.txt", LocalSandbox(tmp_path), mode=TaskMode.TERMINAL)
    assert res.pie_audits == 2
    assert res.pie_interventions == 1
    roles = [c["role"] for c in mock.chat_calls]
    # 2 consecutive architect_rescue calls from stuck loop + 1 architect_rescue call after PIE rejection
    assert roles.count("architect_rescue") == 3
    assert (tmp_path / "ans.txt").read_text(encoding="utf-8") == "v2\n"


def test_v3_pie_terminal_escalates_on_thin_verification_and_low_rubric() -> None:
    """PIE terminal audit must escalate to cross-family auditor when verification_output is thin or rubric < threshold."""
    cfg = make_gemini_openai_fusion()
    mock = MockLLMClient(
        chat_responses=[
            LLMResponse(
                text='{"all_requirements_prob": 0.25, "completion_score_0_to_4": 1.0, "missing_or_failed": ["No actual command output verifying file schema"], "recommended_action": "revise", "next_verification_command": "cat /app/out.txt"}',
                model="gpt-6-luna",
                provider="openai",
            )
        ],
        decision_responses=[
            {
                "all_requirements_verified": DecisionResult("all_requirements_verified", "noul", 0.90, noul=0.92),
                "trajectory_healthy": DecisionResult("trajectory_healthy", "choice", 0.90, choice="accept"),
                "completion_score": DecisionResult("completion_score", "score", 0.90, score=3.8),
            }
        ],
    )
    verifier = CrossFamilyPIEVerifier(mock, cfg)
    # Even though gemini-decision-1 gave 0.92, thin verification_output ("ok") triggers cross-family auditor!
    verdict = verifier.audit_terminal_state(
        task_instruction="Produce /app/out.txt",
        trajectory_summary="ran write_file",
        verification_output="ok",
        is_final_check=True,
    )
    assert len(mock.chat_calls) == 1
    assert mock.chat_calls[0]["role"] == "pie_auditor_terminal"
    assert verdict.approved is False
    assert verdict.blocking_defects == ["No actual command output verifying file schema"]


def test_v3_cooperative_cancel_event_preserves_partial_telemetry(tmp_path: Path) -> None:
    """Cooperative cancel_event must cleanly abort the loop and preserve partial usage/trajectory."""
    import threading

    cfg = make_gemini_openai_fusion()
    cfg.enable_pie_gating = False
    cancel = threading.Event()

    class CancelAfterFirstTurnMock(MockLLMClient):
        def chat(self, spec: ModelSpec, messages: Sequence[Dict[str, Any]], **kwargs: Any) -> LLMResponse:
            resp = super().chat(spec, messages, **kwargs)
            if kwargs.get("role") == "executor":
                cancel.set()
            return resp

    mock = CancelAfterFirstTurnMock(
        chat_responses=[
            LLMResponse(text="Plan", model="gemini-4-carbon", provider="gemini", input_tokens=200, output_tokens=50),
            LLMResponse(
                text="",
                tool_calls=[ToolCall("t1", "run_shell", {"command": "echo hi"})],
                model="gpt-6.2-sol",
                provider="openai",
                input_tokens=400,
                output_tokens=80,
            ),
        ]
    )
    agent = QTFusionAgent(cfg, client=mock)
    res = agent.run("Long task", LocalSandbox(tmp_path), mode=TaskMode.TERMINAL, cancel_event=cancel)
    assert agent.last_partial_result is not None
    assert res.usage["total_input_tokens"] == 600
    assert res.usage["total_cost_usd"] > 0
    assert res.turns_used == 2


def test_v3_base_sandbox_write_file_live_bash_byte_exact(tmp_path: Path) -> None:
    """On Linux/POSIX, execute BaseSandbox.write_file() directly via bash to prove bit-exact output."""
    import os as _os
    from qt_fusion.sandbox import BaseSandbox

    if _os.name == "nt":
        pytest.skip("POSIX bash live test runs on Linux/Spark-FE")

    class PosixBaseSandbox(BaseSandbox):
        def __init__(self, workdir: Path) -> None:
            self._local = LocalSandbox(workdir)
            self.workdir = str(workdir)

        def run(self, command: str, timeout_s: int = 120):
            return self._local.run(command, timeout_s=timeout_s)

    sb = PosixBaseSandbox(tmp_path)
    cases = [
        ("primers.fasta", ">f\nACGT\n>r\nTGCA\n"),
        ("report.jsonl", '{"file_path": "/app/a.py", "cwe_id": ["cwe-93"]}\n'),
        ("no_nl.txt", "hello world"),
        ("empty.txt", ""),
        ("special.sh", "echo '$HOME' `uname` \"quoted\"\n"),
    ]
    for name, content in cases:
        p = tmp_path / "nested" / name
        res = sb.write_file(str(p), content)
        assert res.exit_code == 0, res.combined
        assert p.read_bytes() == content.encode("utf-8"), f"Mismatch for {name}: {p.read_bytes()!r}"


def test_v3_openai_reasoning_tools_use_responses_api() -> None:
    """GPT-6 reasoning models with tools must route through /v1/responses instead of /v1/chat/completions."""
    from types import SimpleNamespace
    from qt_fusion.providers import UnifiedLLMClient

    captured: Dict[str, Any] = {}

    class FakeResponses:
        def create(self, **kwargs: Any) -> Any:
            captured.update(kwargs)
            return SimpleNamespace(
                output=[
                    SimpleNamespace(
                        type="reasoning",
                        summary=[SimpleNamespace(text="check files first")],
                    ),
                    SimpleNamespace(
                        type="function_call",
                        call_id="call_sol_1",
                        name="run_shell",
                        arguments='{"command": "ls -la /app"}',
                    ),
                ],
                output_text="",
                usage=SimpleNamespace(input_tokens=150, output_tokens=35),
            )

    class FakeChatCompletions:
        def create(self, **kwargs: Any) -> Any:
            raise AssertionError("Should not use /v1/chat/completions for gpt-6.2-sol with tools")

    fake_oai = SimpleNamespace(
        responses=FakeResponses(),
        chat=SimpleNamespace(completions=FakeChatCompletions()),
    )
    client = UnifiedLLMClient()
    client._openai_clients["__default__"] = fake_oai

    spec = ModelSpec(
        provider="openai",
        model="gpt-6.2-sol",
        family="openai",
        reasoning_effort="medium",
        max_output_tokens=16384,
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "run_shell",
                "description": "Execute shell command",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
            },
        }
    ]
    messages = [
        {"role": "user", "content": "Inspect /app"},
        {
            "role": "assistant",
            "content": "Checking directory",
            "tool_calls": [
                {"id": "gcall_0", "type": "function", "function": {"name": "run_shell", "arguments": '{"command": "pwd"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "gcall_0", "name": "run_shell", "content": "/app\n"},
    ]
    resp = client.chat(spec, messages, system="Be exact.", tools=tools, role="executor_failover_openai")
    assert captured["model"] == "gpt-6.2-sol"
    assert captured["instructions"] == "Be exact."
    assert captured["reasoning"] == {"effort": "medium"}
    assert captured["store"] is False
    assert captured["tools"][0]["type"] == "function"
    assert captured["tools"][0]["name"] == "run_shell"
    assert any(item.get("type") == "function_call" and item.get("call_id") == "gcall_0" for item in captured["input"])
    assert any(item.get("type") == "function_call_output" and item.get("call_id") == "gcall_0" for item in captured["input"])
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "run_shell"
    assert resp.tool_calls[0].arguments == {"command": "ls -la /app"}
    assert resp.input_tokens == 150
    assert resp.output_tokens == 35
    assert resp.cost_usd > 0


def test_v3_openai_compat_does_not_force_unsupported_none_reasoning_effort() -> None:
    """Error recovery must NOT set reasoning_effort='none' when the error says the model does not support 'none'."""
    from types import SimpleNamespace
    from qt_fusion.providers import UnifiedLLMClient

    calls: List[Dict[str, Any]] = []

    class FakeChatCompletions:
        def create(self, **kwargs: Any) -> Any:
            calls.append(dict(kwargs))
            if len(calls) == 1:
                raise RuntimeError("Unsupported value: 'reasoning_effort' does not support 'none' with this model.")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="OK", tool_calls=[]))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2),
            )

    fake_oai = SimpleNamespace(chat=SimpleNamespace(completions=FakeChatCompletions()))
    client = UnifiedLLMClient()
    client._openai_clients["http://localhost:8000/v1"] = fake_oai
    spec = ModelSpec(
        provider="openai_compat",
        model="gpt-6.2-sol",
        family="openai",
        reasoning_effort="none",
        base_url="http://localhost:8000/v1",
    )
    resp = client.chat(spec, [{"role": "user", "content": "hi"}], role="test")
    assert resp.text == "OK"
    assert len(calls) == 2
    assert "reasoning_effort" not in calls[1]






