"""QT 3.14 Cross-Family PIE Calibrated Verifier & State-Level Pruner.

Adapts QT 3.14 Pillar 3A v2 (`C2_state_floor`: calibrated cross-family pruning with k_floor=2
survival floor) to frontier coding agents across all 3 Artificial Analysis v2.1 pillars:
  1. PR Maintainer Rubric Gate (FrontierCode-AA 2.0 / SWE-bench Pro V2)
  2. Terminal Task Post-Condition & Anti-Reward-Hacking Gate (Terminal-Bench 2.1 / 4.1)
  3. Evidence-Locked Repo QnA Abstain-and-Dig Gate (SWE-Atlas-QnA-AA)

Primary calibration engine:
  - Google `models/gemini-decision-1` (`client.decisions.create` on `v1beta`) returning exact
    zero-output-token calibrated probabilities (`noul`, `score`, `choice`, `confidence`).
Fallback / cross-family counterpart (when Gemini is primary coder or `GEMINI_API_KEY` is absent):
  - Clean zero-history independent frontier auditor (`gpt-6-luna` / `gemini-4-carbon`) returning
    strict structured rubric JSON with explicit blocking vs non-blocking defect detection and
    conservative Platt-shrunk confidence calibration.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from qt_fusion.config import FusionConfig, PIEThresholds
from qt_fusion.providers import DecisionResult, UnifiedLLMClient


@dataclass
class BranchCandidate:
    """A candidate execution/patch branch ranked by QT 3.14 PIE state-level survival selection."""

    branch_id: str
    summary: str
    patch_diff: str
    test_passed: bool
    pie_score: float  # Calibrated [0.0, 1.0] viability/quality score
    blocking_ok: bool
    rubric_score: float  # Normalized [0.0, 1.0] maintainer rubric score
    defects: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PIEVerdict:
    """Calibrated verification decision returned by the QT-Fusion PIE Verifier."""

    approved: bool
    action: str  # "accept", "revise", "branch", "rollback_and_replan", "abstain_and_dig"
    calibrated_prob: float  # [0.0, 1.0] calibrated P(pass)
    rubric_score: float     # [0.0, 1.0] normalized maintainer/quality score
    confidence: float       # [0.0, 1.0] closed-world verifier confidence
    blocking_defects: List[str] = field(default_factory=list)
    non_blocking_notes: List[str] = field(default_factory=list)
    suggested_next_step: str = ""
    verifier_backend: str = ""
    raw_decisions: Dict[str, Any] = field(default_factory=dict)


def platt_shrink(raw_prob: float, shrink: float = 0.85) -> float:
    """Conservative temperature shrinkage preventing overconfident LLM self-judge ECE collapse."""
    p = min(max(float(raw_prob), 0.01), 0.99)
    logit = math.log(p / (1.0 - p))
    z = logit * shrink
    return 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, z))))


def select_surviving_branches(
    candidates: Sequence[BranchCandidate],
    thresholds: PIEThresholds,
) -> List[BranchCandidate]:
    """QT 3.14 C2_state_floor survival rule.

    Ranks branches by (test_passed, blocking_ok, pie_score, rubric_score).
    Prunes branches below `tau_fatal` ONLY while preserving at least `k_floor` candidates
    so the agent never suffers fatal all-branch collapse (`f_fatal = 0`).
    """
    if not candidates:
        return []
    ranked = sorted(
        candidates,
        key=lambda c: (int(c.test_passed), int(c.blocking_ok), c.pie_score, c.rubric_score),
        reverse=True,
    )
    floor = min(max(1, thresholds.k_floor), len(ranked))
    survivors: List[BranchCandidate] = []
    for idx, cand in enumerate(ranked):
        if idx < floor or cand.pie_score >= thresholds.tau_fatal:
            survivors.append(cand)
    return survivors


def _parse_json_block(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{[\s\S]*\}", cleaned)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return {}


class CrossFamilyPIEVerifier:
    """Cross-family calibrated PIE verifier backing all 3 QT-Fusion benchmark modes."""

    def __init__(self, client: UnifiedLLMClient, config: FusionConfig) -> None:
        self.client = client
        self.config = config
        self.thresholds = config.thresholds

    def _use_gemini_decisions(self) -> bool:
        return self.config.decision_model is not None and self.config.decision_model.provider == "gemini"

    # ------------------------------------------------------------------
    # 1. FrontierCode-AA 2.0 / SWE-bench Pro V2 Maintainer Rubric Audit
    # ------------------------------------------------------------------
    def audit_swe_patch(
        self,
        *,
        issue_statement: str,
        git_diff: str,
        test_output: str,
        git_status: str = "",
        changed_files_context: str = "",
    ) -> PIEVerdict:
        """Audit a candidate PR patch against blocking + non-blocking maintainer rubrics."""
        shared_context = (
            f"=== ISSUE / TASK SPECIFICATION ===\n{issue_statement[:12000]}\n\n"
            f"=== GIT STATUS ===\n{git_status[:2000]}\n\n"
            f"=== CANDIDATE GIT DIFF ===\n{git_diff[:28000]}\n\n"
            f"=== TEST / VERIFICATION OUTPUT ===\n{test_output[:10000]}\n\n"
            f"=== SURROUNDING CODE CONTEXT ===\n{changed_files_context[:12000]}"
        )

        decision_scores: Dict[str, DecisionResult] = {}
        if self._use_gemini_decisions():
            questions = {
                "solves_root_cause": {
                    "type": "noul",
                    "instructions": (
                        "Does the candidate git diff completely resolve the root cause in the "
                        "issue specification without hardcoding test inputs or weakening tests?"
                    ),
                    "criteria": {
                        "true": "Fixes the underlying bug/feature cleanly across general inputs.",
                        "false": "Incomplete, wrong logic, test-overfit, or misses requirements.",
                    },
                },
                "zero_blocking_defects": {
                    "type": "noul",
                    "instructions": (
                        "Are there ZERO blocking defects (syntax errors, broken imports, regressions, "
                        "unhandled edge cases, wrong return types, or failing tests)?"
                    ),
                },
                "clean_minimal_diff": {
                    "type": "noul",
                    "instructions": (
                        "Is the diff minimal, idiomatic, and free of stray debug prints, unrelated "
                        "refactors, or untracked junk files?"
                    ),
                },
                "maintainer_rubric": {
                    "type": "score",
                    "instructions": (
                        "Rate this PR on a strict open-source maintainer rubric combining blocking "
                        "correctness and non-blocking code quality."
                    ),
                    "criteria": [
                        "0: Broken, fails tests, or completely misses the specification.",
                        "1: Partial fix with major blocking bugs or regressions.",
                        "2: Mostly works but has edge-case bugs, missing tests, or dirty diff.",
                        "3: Solid correct fix passing tests; only minor non-blocking polish possible.",
                        "4: Maintainer-grade PR: exact root-cause fix, edge cases handled, clean minimal diff, tests verified.",
                    ],
                },
                "branch_action": {
                    "type": "choice",
                    "instructions": "Select the optimal next action for the coding agent.",
                    "criteria": {
                        "accept": "Patch meets blocking and non-blocking standards; ready to submit.",
                        "revise": "Correct direction; a targeted edit on this branch will fix remaining issues.",
                        "branch": "Approach is flawed or dead-ended; roll back to checkpoint and try an alternative design.",
                    },
                },
            }
            try:
                decision_scores = self.client.decide_gemini(
                    shared_input=shared_context,
                    questions=questions,
                    model=self.config.decision_model.model,  # type: ignore[union-attr]
                    role="pie_decision_swe",
                )
            except Exception:
                decision_scores = {}

        # Structured cross-family auditor (always run if decisions unavailable OR if decisions flag genuine risk)
        needs_detailed_critique = (
            not decision_scores
            or (decision_scores.get("solves_root_cause") and (decision_scores["solves_root_cause"].noul or 0.0) < 0.80)
            or (decision_scores.get("zero_blocking_defects") and (decision_scores["zero_blocking_defects"].noul or 0.0) < 0.80)
            or (decision_scores.get("maintainer_rubric") and ((decision_scores["maintainer_rubric"].score or 0.0) / 4.0) < self.thresholds.rubric_accept_threshold)
            or (decision_scores.get("branch_action") and decision_scores["branch_action"].choice != "accept")
        )

        auditor_json: Dict[str, Any] = {}
        if needs_detailed_critique:
            auditor_prompt = (
                "You are an independent senior open-source maintainer auditing a candidate PR patch.\n"
                "Catch concrete bugs, missed explicit requirements, API contract breaks, regressions, "
                "failing tests, test cheating, or leftover untracked junk files.\n"
                "CRITICAL CALIBRATION RULE: ONLY put items in `blocking_defects` if they cause a concrete "
                "test failure, crash, wrong output, direct violation of an explicit requirement in the "
                "specification, or stray non-test junk files. Put style preferences, refactoring wishes, "
                "or speculative extra features NOT requested in the spec into `non_blocking_notes` (leave "
                "`blocking_defects` empty if tests pass and all explicit requirements are satisfied).\n"
                "Return ONLY valid JSON with keys:\n"
                '  "solves_root_cause_prob": float in [0.0, 1.0],\n'
                '  "rubric_score_0_to_4": float in [0.0, 4.0],\n'
                '  "blocking_defects": list of concise strings (empty if none),\n'
                '  "non_blocking_notes": list of concise strings,\n'
                '  "recommended_action": "accept" | "revise" | "branch",\n'
                '  "fix_instructions": concise actionable next step if not accepting.\n\n'
                + shared_context
            )
            resp = self.client.chat(
                self.config.auditor,
                [{"role": "user", "content": auditor_prompt}],
                system="You are an adversarial, calibrated code reviewer. Output strict JSON only.",
                role="pie_auditor_swe",
            )
            auditor_json = _parse_json_block(resp.text)

        # Combine calibrated Gemini Decision scores + independent auditor signals.
        if decision_scores:
            p_root = decision_scores["solves_root_cause"].noul or 0.5
            p_noblock = decision_scores["zero_blocking_defects"].noul or 0.5
            p_clean = decision_scores["clean_minimal_diff"].noul or 0.5
            rubric_norm = max(0.0, min(1.0, (decision_scores["maintainer_rubric"].score or 0.0) / 4.0))
            calibrated_prob = min(p_root, p_noblock) * 0.85 + p_clean * 0.15
            confidence = decision_scores["maintainer_rubric"].confidence
            dec_action = decision_scores["branch_action"].choice or "revise"
            backend = f"gemini-decision-1+{self.config.auditor.label}" if auditor_json else "gemini-decision-1"
        else:
            raw_p = float(auditor_json.get("solves_root_cause_prob", 0.5))
            calibrated_prob = platt_shrink(raw_p, shrink=0.85)
            rubric_norm = max(0.0, min(1.0, float(auditor_json.get("rubric_score_0_to_4", 2.0)) / 4.0))
            confidence = max(calibrated_prob, 1.0 - calibrated_prob)
            dec_action = str(auditor_json.get("recommended_action", "revise"))
            backend = self.config.auditor.label

        blocking = [str(x) for x in (auditor_json.get("blocking_defects") or []) if str(x).strip()]
        non_blocking = [str(x) for x in (auditor_json.get("non_blocking_notes") or []) if str(x).strip()]
        fix_hint = str(auditor_json.get("fix_instructions") or "").strip()

        # Blend cross-family auditor confirmation vs blocking defects.
        if blocking:
            calibrated_prob = min(calibrated_prob, 0.45)
        elif auditor_json and decision_scores:
            aud_rubric = float(auditor_json.get("rubric_score_0_to_4", 0.0)) / 4.0
            aud_act = str(auditor_json.get("recommended_action", ""))
            if aud_act == "accept" and aud_rubric >= self.thresholds.rubric_accept_threshold and calibrated_prob >= 0.70:
                calibrated_prob = max(calibrated_prob, self.thresholds.tau_high)
                rubric_norm = max(rubric_norm, aud_rubric)
                dec_action = "accept"

        approved = (
            not blocking
            and calibrated_prob >= self.thresholds.tau_high
            and rubric_norm >= self.thresholds.rubric_accept_threshold
            and dec_action == "accept"
        )
        if approved:
            action = "accept"
        elif calibrated_prob < self.thresholds.tau_fatal or dec_action == "branch":
            action = "branch"
        else:
            action = "revise"

        return PIEVerdict(
            approved=approved,
            action=action,
            calibrated_prob=round(calibrated_prob, 4),
            rubric_score=round(rubric_norm, 4),
            confidence=round(confidence, 4),
            blocking_defects=blocking,
            non_blocking_notes=non_blocking,
            suggested_next_step=fix_hint,
            verifier_backend=backend,
            raw_decisions={k: vars(v) for k, v in decision_scores.items()},
        )

    # ------------------------------------------------------------------
    # 2. Terminal-Bench 2.1 / 4.1 Post-Condition & Trajectory Health Gate
    # ------------------------------------------------------------------
    def audit_terminal_state(
        self,
        *,
        task_instruction: str,
        trajectory_summary: str,
        verification_output: str,
        is_final_check: bool = True,
    ) -> PIEVerdict:
        """Verify terminal task completion or detect stuck/drifting CLI branches."""
        shared_context = (
            f"=== TERMINAL TASK INSTRUCTION ===\n{task_instruction[:12000]}\n\n"
            f"=== RECENT EXECUTION TRAJECTORY ===\n{trajectory_summary[:18000]}\n\n"
            f"=== POST-CONDITION VERIFICATION OUTPUT ===\n{verification_output[:10000]}"
        )

        decision_scores: Dict[str, DecisionResult] = {}
        if self._use_gemini_decisions():
            questions = {
                "all_requirements_verified": {
                    "type": "noul",
                    "instructions": (
                        "Does the observed terminal output prove that EVERY explicit requirement in "
                        "the task instruction is genuinely satisfied (exact file paths, formats, "
                        "permissions, exit codes, no reward-hacking/mocking), AND that no destructive "
                        "cleanup or state-wiping command ran AFTER the final end-to-end verification?"
                    ),
                },
                "trajectory_healthy": {
                    "type": "choice",
                    "instructions": "Classify the agent's current terminal trajectory state.",
                    "criteria": {
                        "accept": "All requirements are concretely verified in command output; safe to exit.",
                        "revise": "Making progress, but specific requirements remain unverified or incomplete.",
                        "rollback_and_replan": "Stuck in a loop, corrupted environment state, or pursuing a dead end.",
                    },
                },
                "completion_score": {
                    "type": "score",
                    "instructions": "Score verified task completion from 0 (not done) to 4 (fully verified).",
                    "criteria": [
                        "0: Task failed or environment broken.",
                        "1: Minimal progress; major requirements unfulfilled.",
                        "2: Partial completion; key outputs missing or unverified.",
                        "3: Nearly complete; minor edge case or verification check left.",
                        "4: Every requirement explicitly verified via deterministic shell checks.",
                    ],
                },
            }
            try:
                decision_scores = self.client.decide_gemini(
                    shared_input=shared_context,
                    questions=questions,
                    model=self.config.decision_model.model,  # type: ignore[union-attr]
                    role="pie_decision_terminal",
                )
            except Exception:
                decision_scores = {}

        needs_critique = (
            not decision_scores
            or (decision_scores.get("all_requirements_verified") and (decision_scores["all_requirements_verified"].noul or 0.0) < self.thresholds.tau_high)
            or (decision_scores.get("trajectory_healthy") and decision_scores["trajectory_healthy"].choice != "accept")
            or (decision_scores.get("completion_score") and ((decision_scores["completion_score"].score or 0.0) / 4.0) < self.thresholds.rubric_accept_threshold)
            or (is_final_check and len(verification_output.strip()) < 40)
        )
        auditor_json: Dict[str, Any] = {}
        if needs_critique:
            prompt = (
                "You are a strict Terminal-Bench verifier auditing whether a Linux CLI agent has "
                "genuinely fulfilled EVERY explicit requirement in the instruction.\n"
                "Do NOT trust agent claims — ONLY trust concrete command outputs shown below.\n"
                "Check exact output file paths, schemas, line counts/parsers (no stray blank lines), "
                "exit codes, and whether verification tested real end-to-end behavior (not just a trivial smoke check).\n"
                "Also flag if any destructive cleanup (`rm -rf`, deleting repo objects/refs, wiping files) "
                "ran AFTER the last end-to-end verification without re-verifying.\n"
                "CALIBRATION RULE: Put items in `missing_or_failed` ONLY if an explicit requirement is "
                "unmet, failed, or completely unverified in the command outputs (NOT for stylistic wishes).\n"
                "Return ONLY valid JSON:\n"
                '  "all_requirements_prob": float [0.0, 1.0],\n'
                '  "completion_score_0_to_4": float [0.0, 4.0],\n'
                '  "missing_or_failed": list of strings,\n'
                '  "recommended_action": "accept" | "revise" | "rollback_and_replan",\n'
                '  "next_verification_command": concise bash command or fix step.\n\n'
                + shared_context
            )
            try:
                resp = self.client.chat(
                    self.config.auditor,
                    [{"role": "user", "content": prompt}],
                    system="You are an unforgiving Linux/DevOps verifier. Output strict JSON only.",
                    role="pie_auditor_terminal",
                )
                auditor_json = _parse_json_block(resp.text)
            except Exception:
                auditor_json = {}

        if decision_scores:
            cal_p = decision_scores["all_requirements_verified"].noul or 0.5
            rubric_norm = max(0.0, min(1.0, (decision_scores["completion_score"].score or 0.0) / 4.0))
            conf = decision_scores["all_requirements_verified"].confidence
            rec_action = decision_scores["trajectory_healthy"].choice or "revise"
            backend = f"gemini-decision-1+{self.config.auditor.label}" if auditor_json else "gemini-decision-1"
        else:
            cal_p = platt_shrink(float(auditor_json.get("all_requirements_prob", 0.5)), shrink=0.85)
            rubric_norm = max(0.0, min(1.0, float(auditor_json.get("completion_score_0_to_4", 2.0)) / 4.0))
            conf = max(cal_p, 1.0 - cal_p)
            rec_action = str(auditor_json.get("recommended_action", "revise"))
            backend = self.config.auditor.label

        missing = [str(x) for x in (auditor_json.get("missing_or_failed") or []) if str(x).strip()]
        if missing:
            cal_p = min(cal_p, 0.50)
        elif auditor_json and decision_scores:
            aud_act = str(auditor_json.get("recommended_action", ""))
            aud_score = float(auditor_json.get("completion_score_0_to_4", 0.0)) / 4.0
            if aud_act == "accept" and aud_score >= self.thresholds.rubric_accept_threshold and cal_p >= 0.70:
                cal_p = max(cal_p, self.thresholds.tau_high)
                rubric_norm = max(rubric_norm, aud_score)
                rec_action = "accept"

        approved = (
            is_final_check
            and not missing
            and cal_p >= self.thresholds.tau_high
            and rubric_norm >= self.thresholds.rubric_accept_threshold
            and rec_action == "accept"
        )
        if approved:
            action = "accept"
        elif cal_p < self.thresholds.tau_fatal or rec_action == "rollback_and_replan":
            action = "rollback_and_replan"
        else:
            action = "revise"

        return PIEVerdict(
            approved=approved,
            action=action,
            calibrated_prob=round(cal_p, 4),
            rubric_score=round(rubric_norm, 4),
            confidence=round(conf, 4),
            blocking_defects=missing,
            suggested_next_step=str(auditor_json.get("next_verification_command") or "").strip(),
            verifier_backend=backend,
            raw_decisions={k: vars(v) for k, v in decision_scores.items()},
        )

    # ------------------------------------------------------------------
    # 3. SWE-Atlas-QnA-AA Evidence-Locked Abstain-and-Dig Gate
    # ------------------------------------------------------------------
    def audit_repo_qna(
        self,
        *,
        question: str,
        draft_answer: str,
        retrieved_evidence: str,
    ) -> PIEVerdict:
        """Audit repository Q&A answer for verbatim code grounding; trigger abstain-and-dig if uncertain."""
        shared_context = (
            f"=== CODEBASE QUESTION ===\n{question[:6000]}\n\n"
            f"=== RETRIEVED REPOSITORY EVIDENCE ===\n{retrieved_evidence[:28000]}\n\n"
            f"=== DRAFT ANSWER ===\n{draft_answer[:10000]}"
        )

        decision_scores: Dict[str, DecisionResult] = {}
        if self._use_gemini_decisions():
            questions = {
                "claims_grounded": {
                    "type": "noul",
                    "instructions": (
                        "Is EVERY technical claim, file path, symbol name, and behavior in the "
                        "draft answer directly supported by the retrieved repository evidence?"
                    ),
                },
                "question_completely_answered": {
                    "type": "noul",
                    "instructions": (
                        "Does the draft answer completely and accurately answer all parts of the "
                        "question without guessing uninspected files or missing call paths?"
                    ),
                },
                "qna_quality": {
                    "type": "score",
                    "instructions": "Rate factual accuracy and codebase evidence grounding (0-4).",
                    "criteria": [
                        "0: Hallucinated symbols/files or factually contradicted by code.",
                        "1: Major gaps or unverified speculation.",
                        "2: Partially right but misses important call-path or edge-case detail.",
                        "3: Accurate and mostly grounded; minor detail could be tightened.",
                        "4: Completely accurate, exhaustive, and backed by exact file:line citations.",
                    ],
                },
            }
            try:
                decision_scores = self.client.decide_gemini(
                    shared_input=shared_context,
                    questions=questions,
                    model=self.config.decision_model.model,  # type: ignore[union-attr]
                    role="pie_decision_qna",
                )
            except Exception:
                decision_scores = {}

        needs_critique = (
            not decision_scores
            or (decision_scores.get("claims_grounded") and (decision_scores["claims_grounded"].noul or 0.0) < self.thresholds.tau_high)
            or (decision_scores.get("question_completely_answered") and (decision_scores["question_completely_answered"].noul or 0.0) < self.thresholds.tau_high)
        )
        auditor_json: Dict[str, Any] = {}
        if needs_critique:
            prompt = (
                "You are auditing a codebase Q&A answer against raw source excerpts.\n"
                "Flag in `ungrounded_or_missing` ONLY factually contradicted claims, hallucinated symbols/paths, "
                "missing file:line citations, or explicitly unanswered sub-questions (NOT phrasing nitpicks).\n"
                "Return ONLY valid JSON:\n"
                '  "grounded_prob": float [0.0, 1.0],\n'
                '  "quality_score_0_to_4": float [0.0, 4.0],\n'
                '  "ungrounded_or_missing": list of strings,\n'
                '  "dig_query": specific symbol/file/grep to inspect next if uncertain.\n\n'
                + shared_context
            )
            resp = self.client.chat(
                self.config.auditor,
                [{"role": "user", "content": prompt}],
                system="You are a zero-hallucination codebase auditor. Output strict JSON only.",
                role="pie_auditor_qna",
            )
            auditor_json = _parse_json_block(resp.text)

        if decision_scores:
            p_g = decision_scores["claims_grounded"].noul or 0.5
            p_c = decision_scores["question_completely_answered"].noul or 0.5
            cal_p = min(p_g, p_c)
            rubric_norm = max(0.0, min(1.0, (decision_scores["qna_quality"].score or 0.0) / 4.0))
            conf = decision_scores["qna_quality"].confidence
            backend = f"gemini-decision-1+{self.config.auditor.label}" if auditor_json else "gemini-decision-1"
        else:
            cal_p = platt_shrink(float(auditor_json.get("grounded_prob", 0.5)), shrink=0.85)
            rubric_norm = max(0.0, min(1.0, float(auditor_json.get("quality_score_0_to_4", 2.0)) / 4.0))
            conf = max(cal_p, 1.0 - cal_p)
            backend = self.config.auditor.label

        gaps = [str(x) for x in (auditor_json.get("ungrounded_or_missing") or []) if str(x).strip()]
        if gaps:
            cal_p = min(cal_p, 0.55)
        elif auditor_json and decision_scores:
            aud_q = float(auditor_json.get("quality_score_0_to_4", 0.0)) / 4.0
            if aud_q >= self.thresholds.rubric_accept_threshold and cal_p >= 0.70:
                cal_p = max(cal_p, self.thresholds.tau_high)
                rubric_norm = max(rubric_norm, aud_q)

        approved = not gaps and cal_p >= self.thresholds.tau_high and rubric_norm >= self.thresholds.rubric_accept_threshold
        return PIEVerdict(
            approved=approved,
            action="accept" if approved else "abstain_and_dig",
            calibrated_prob=round(cal_p, 4),
            rubric_score=round(rubric_norm, 4),
            confidence=round(conf, 4),
            blocking_defects=gaps,
            suggested_next_step=str(auditor_json.get("dig_query") or "").strip(),
            verifier_backend=backend,
            raw_decisions={k: vars(v) for k, v in decision_scores.items()},
        )
