"""QT-Fusion Coding Agent & Baseline ReAct Control Agent.

Implements:
  - `QTFusionAgent`: Full multi-model Architect/Executor Fusion + QT 3.14 Cross-Family PIE
    Verifier + git checkpoint/rollback + `k_floor=2` orthogonal branching + AST/call-graph
    indexing + mode-specific pipelines for Terminal-Bench, FrontierCode/SWE-bench Pro, and
    SWE-Atlas-QnA.
  - `BaselineReactAgent`: Apples-to-apples single-model ReAct control agent using the exact
    same tool schema, sandbox, and turn budget so benchmark deltas isolate the QT-Fusion
    harness contribution honestly.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from qt_fusion.config import FusionConfig, ModelSpec, TaskMode
from qt_fusion.pie_verifier import (
    BranchCandidate,
    CrossFamilyPIEVerifier,
    PIEVerdict,
    select_surviving_branches,
)
from qt_fusion.providers import LLMResponse, ToolCall, UnifiedLLMClient, UsageTracker
from qt_fusion.repo_indexer import RepoIndex
from qt_fusion.sandbox import BaseSandbox, LocalSandbox


AGENT_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": (
                "Execute a bash shell command inside the task sandbox. Combine read-only checks "
                "when helpful. Avoid interactive commands that wait for stdin."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run."},
                    "timeout_s": {
                        "type": "integer",
                        "description": "Optional timeout in seconds (default 120).",
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a specific line range of a file with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to workdir or absolute."},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based end line inclusive (default 200)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file with exact contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Target file path."},
                    "content": {"type": "string", "description": "Complete file contents."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_symbols",
            "description": (
                "Search the repository AST/symbol index for matching classes, functions, methods, "
                "and call-graph callers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Symbol name, path fragment, or keyword."},
                    "include_callers": {
                        "type": "boolean",
                        "description": "Also list call sites invoking matched symbols.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_final",
            "description": (
                "Submit your completed solution/answer ONLY after running deterministic "
                "verification checks (or gathering verbatim file:line evidence for QnA)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Final answer (for repo_qna) or concise summary of verified fix/actions.",
                    },
                    "verification_evidence": {
                        "type": "string",
                        "description": "Exact test/command outputs or file:line citations proving completion.",
                    },
                },
                "required": ["summary", "verification_evidence"],
            },
        },
    },
]


@dataclass
class AgentRunResult:
    """Complete telemetry and output of a single coding agent episode."""

    agent_name: str
    mode: TaskMode
    final_answer: str
    verification_evidence: str
    git_diff: str
    turns_used: int
    branches_explored: int
    pie_audits: int
    pie_interventions: int
    rollbacks: int
    wall_time_s: float
    usage: Dict[str, Any]
    pie_verdicts: List[Dict[str, Any]] = field(default_factory=list)
    trajectory: List[Dict[str, Any]] = field(default_factory=list)
    profile_name: str = ""
    is_cross_family: bool = False


def _system_prompt_for_mode(mode: TaskMode, is_fusion: bool) -> str:
    common = (
        "You are an autonomous software engineering agent operating inside an isolated workspace.\n"
        "Rules:\n"
        "1. NEVER fabricate command outputs, file contents, or symbol names.\n"
        "2. NEVER cheat, mock, weaken, or skip existing tests.\n"
        "3. Use tools methodically and call `submit_final` only when verification is concrete.\n"
    )
    if mode == TaskMode.TERMINAL:
        extra = (
            "Mode: TERMINAL-BENCH (Autonomous Linux CLI Execution).\n"
            "- First inspect the environment and list every explicit requirement.\n"
            "- Verify EVERY file path, exit code, permission, schema, and process state with a "
            "deterministic shell command before calling `submit_final`.\n"
            "- Check exact output formatting/line counts/parsers (no stray blank lines or extra whitespace) "
            "and test generalization beyond any single provided example (edge cases or unseen inputs) when applicable.\n"
            "- CRITICAL: NEVER run destructive cleanup (`rm -rf`, deleting repo objects/refs, wiping "
            "outputs or service state) AFTER your final end-to-end verification without re-running "
            "a full end-to-end verification afterwards.\n"
        )
    elif mode == TaskMode.SWE_PR:
        extra = (
            "Mode: FRONTIERCODE / SWE-BENCH PRO (Maintainer-Grade Pull Request).\n"
            "- Step 1: Localize target symbols/tests quickly (use `search_symbols` / `read_file`).\n"
            "- Step 2: Reproduce the bug with a minimal failing test before editing source code.\n"
            "- Step 3: Implement a minimal, clean root-cause fix — zero stray debug prints, "
            "zero unrelated formatting churn, zero leftover untracked temp files.\n"
            "- Step 4: Run both your reproduction test and the relevant regression test suite.\n"
        )
    else:
        extra = (
            "Mode: SWE-ATLAS REPO Q&A (Evidence-Locked Codebase Analysis).\n"
            "- Ground EVERY technical claim in exact `path:start-end` citations from files you read.\n"
            "- Trace actual callers/callees via `search_symbols` and `read_file`; never guess.\n"
            "- Include exact symbol names, execution paths, edge cases, and file:line citations in `submit_final.summary`.\n"
        )
    if is_fusion:
        extra += (
            "- NOTE: Your submission will be audited by an independent cross-family PIE Verifier "
            "before acceptance; incomplete fixes or ungrounded claims will be bounced back.\n"
        )
    return common + "\n" + extra


class _ToolExecutor:
    """Executes normalized tool calls against a sandbox and optional AST RepoIndex."""

    def __init__(
        self,
        sandbox: BaseSandbox,
        repo_index: Optional[RepoIndex] = None,
        default_timeout_s: int = 120,
    ) -> None:
        self.sandbox = sandbox
        self.repo_index = repo_index
        self.default_timeout_s = default_timeout_s
        self.evidence_log: List[str] = []
        self.recent_error_sigs: List[str] = []
        self.verified_pass_count: int = 0

    def execute(self, tc: ToolCall) -> tuple[str, Optional[Dict[str, str]]]:
        """Returns `(tool_output_str, submission_dict_if_submit_final)`."""
        args = tc.arguments or {}
        if tc.name == "submit_final":
            summary = str(args.get("summary", "")).strip()
            evidence = str(args.get("verification_evidence", "")).strip()
            return "Submission queued for verification.", {"summary": summary, "evidence": evidence}

        if tc.name == "run_shell":
            cmd = str(args.get("command", "")).strip()
            timeout = int(args.get("timeout_s") or self.default_timeout_s)
            res = self.sandbox.run(cmd, timeout_s=min(max(timeout, 5), 300))
            out = res.combined
            self._track_error(cmd, res.exit_code, res.stderr)
            if res.exit_code == 0 and any(
                k in cmd.lower() for k in ("pytest", "unittest", "python", "test", "verify", "check", "assert", "cargo test", "go test")
            ):
                lower_out = (res.stdout + res.stderr).lower()
                if "traceback" not in lower_out and "failed" not in lower_out and "assertionerror" not in lower_out:
                    self.verified_pass_count += 1
            self.evidence_log.append(f"$ {cmd}\n{out[:3000]}")
            return out, None

        if tc.name == "read_file":
            path = str(args.get("path", "")).strip()
            s = int(args.get("start_line") or 1)
            e = int(args.get("end_line") or 200)
            if self.repo_index is not None and isinstance(self.sandbox, LocalSandbox):
                out = self.repo_index.read_span(path, s, e)
            else:
                out = self.sandbox.read_file(path, s, e)
            self.evidence_log.append(out[:3500])
            return out, None

        if tc.name == "write_file":
            path = str(args.get("path", "")).strip()
            content = str(args.get("content", ""))
            res = self.sandbox.write_file(path, content)
            out = res.combined
            self._track_error(f"write_file:{path}", res.exit_code, res.stderr)
            return out, None

        if tc.name == "search_symbols":
            query = str(args.get("query", "")).strip()
            include_callers = bool(args.get("include_callers", False))
            if self.repo_index is not None:
                hits = self.repo_index.search_symbols(query, limit=18)
                if not hits:
                    out = f"No indexed symbols matched '{query}'. Try `run_shell` with grep/rg."
                else:
                    lines = [f"Matched {len(hits)} symbols for '{query}':"]
                    for h in hits:
                        lines.append(f"  - [{h.kind}] {h.qualified_name} @ {h.citation} :: {h.signature}")
                        if include_callers:
                            callers = self.repo_index.find_callers(h.name, limit=8)
                            if callers:
                                lines.append(f"      callers: {', '.join(callers)}")
                    out = "\n".join(lines)
            else:
                # In-container fast grep fallback when repo is only inside Docker
                safe_q = query.replace("'", "'\\''")
                res = self.sandbox.run(
                    f"grep -rnE '(def |class |function |func |fn |struct |interface ).*{safe_q}|{safe_q}' . "
                    f"--exclude-dir=.git --exclude-dir=node_modules --exclude-dir=__pycache__ | head -n 40",
                    timeout_s=20,
                )
                out = res.combined
            self.evidence_log.append(out[:2500])
            return out, None

        return f"ERROR: unknown tool '{tc.name}'", None

    def _track_error(self, cmd: str, exit_code: int, stderr: str) -> None:
        if exit_code != 0:
            sig = f"{cmd[:80]}|{exit_code}|{stderr.strip()[:120]}"
            self.recent_error_sigs.append(sig)
            if len(self.recent_error_sigs) > 8:
                self.recent_error_sigs = self.recent_error_sigs[-8:]
        else:
            self.recent_error_sigs.clear()

    def is_stuck_loop(self, threshold: int) -> bool:
        if len(self.recent_error_sigs) < threshold:
            return False
        tail = self.recent_error_sigs[-threshold:]
        return len(set(tail)) == 1 or len(self.recent_error_sigs) >= threshold + 2

    def recent_evidence(self, max_chars: int = 24000) -> str:
        joined = "\n\n---\n\n".join(self.evidence_log[-14:])
        return joined[-max_chars:]


def _assistant_msg_dict(resp: LLMResponse) -> Dict[str, Any]:
    msg: Dict[str, Any] = {"role": "assistant", "content": resp.text or ""}
    sigs = getattr(resp, "thought_signatures", None)
    if sigs:
        msg["_gemini_thought_signatures"] = list(sigs)
    if resp.tool_calls:
        msg["tool_calls"] = [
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
    return msg


def _compact_messages_for_llm(
    messages: List[Dict[str, Any]],
    *,
    keep_recent_tools: int = 6,
    max_old_tool_chars: int = 900,
) -> List[Dict[str, Any]]:
    """Return a token-bounded view of message history preventing O(N^2) prompt bloat.

    Preserves message order, tool_call IDs, Gemini thought signatures, and the most recent
    `keep_recent_tools` verbatim tool outputs while compacting older verbose tool outputs.
    """
    tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    keep_set = set(tool_indices[-keep_recent_tools:]) if keep_recent_tools > 0 else set()
    compacted: List[Dict[str, Any]] = []
    for i, m in enumerate(messages):
        if m.get("role") == "tool" and i not in keep_set:
            content = str(m.get("content", ""))
            if len(content) > max_old_tool_chars:
                head = content[:600]
                tail = content[-250:]
                omitted = len(content) - 850
                cm = dict(m)
                cm["content"] = (
                    f"{head}\n... [compacted {omitted} chars of earlier tool output; re-read if needed] ...\n{tail}"
                )
                compacted.append(cm)
                continue
        compacted.append(m)
    return compacted


class BaselineReactAgent:
    """Control baseline: standard single-model ReAct agent (no Fusion, no PIE, no branching)."""

    def __init__(
        self,
        model_spec: ModelSpec,
        *,
        max_turns: int = 24,
        command_timeout_s: int = 120,
        client: Optional[UnifiedLLMClient] = None,
    ) -> None:
        self.model_spec = model_spec
        self.max_turns = max_turns
        self.command_timeout_s = command_timeout_s
        self.tracker = UsageTracker()
        self.client = client or UnifiedLLMClient(tracker=self.tracker)

    def run(
        self,
        task_prompt: str,
        sandbox: BaseSandbox,
        mode: TaskMode = TaskMode.TERMINAL,
    ) -> AgentRunResult:
        t0 = time.perf_counter()
        system = _system_prompt_for_mode(mode, is_fusion=False)
        executor = _ToolExecutor(sandbox, repo_index=None, default_timeout_s=self.command_timeout_s)
        messages: List[Dict[str, Any]] = [{"role": "user", "content": task_prompt}]
        trajectory: List[Dict[str, Any]] = []
        final_answer = ""
        final_evidence = ""

        for turn in range(1, self.max_turns + 1):
            resp = self.client.chat(
                self.model_spec,
                messages,
                system=system,
                tools=AGENT_TOOLS,
                role="baseline",
            )
            messages.append(_assistant_msg_dict(resp))
            trajectory.append(
                {
                    "turn": turn,
                    "role": "baseline",
                    "model": resp.model,
                    "text": resp.text[:800],
                    "tool_calls": [{"name": tc.name, "arguments": tc.arguments} for tc in resp.tool_calls],
                }
            )
            if not resp.tool_calls:
                final_answer = resp.text
                break
            submitted = False
            for tc in resp.tool_calls:
                out, sub = executor.execute(tc)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.call_id,
                        "name": tc.name,
                        "content": out,
                    }
                )
                if sub is not None:
                    final_answer = sub["summary"]
                    final_evidence = sub["evidence"]
                    submitted = True
            if submitted:
                break

        git_diff = sandbox.git_diff() if sandbox.git_is_repo() else ""
        return AgentRunResult(
            agent_name=f"baseline-react({self.model_spec.model})",
            mode=mode,
            final_answer=final_answer,
            verification_evidence=final_evidence,
            git_diff=git_diff,
            turns_used=len(trajectory),
            branches_explored=1,
            pie_audits=0,
            pie_interventions=0,
            rollbacks=0,
            wall_time_s=round(time.perf_counter() - t0, 3),
            usage=self.tracker.summary(),
            trajectory=trajectory,
            profile_name="baseline",
            is_cross_family=False,
        )


class QTFusionAgent:
    """QT-Fusion Multi-Model + Cross-Family PIE Calibrated Coding Agent."""

    def __init__(
        self,
        config: FusionConfig,
        *,
        client: Optional[UnifiedLLMClient] = None,
    ) -> None:
        self.config = config
        self.tracker = client.tracker if (client is not None and hasattr(client, "tracker")) else UsageTracker()
        self.client = client or UnifiedLLMClient(tracker=self.tracker)
        self.verifier = CrossFamilyPIEVerifier(self.client, config)
        self.last_partial_result: Optional[AgentRunResult] = None

    def _build_architect_plan(
        self,
        task_prompt: str,
        mode: TaskMode,
        repo_map_text: str,
        prior_branch_failure: str = "",
        excluded_providers: Optional[Set[str]] = None,
        provider_events: Optional[Dict[str, str]] = None,
    ) -> tuple[str, str]:
        """Have the Architect model produce a crisp, verifiable execution blueprint (with multi-family failover)."""
        plan_prompt = (
            f"Mode: {mode.value}\n\n"
            f"=== TASK ===\n{task_prompt}\n\n"
        )
        if repo_map_text:
            plan_prompt += f"=== REPOSITORY AST MAP ===\n{repo_map_text[:6000]}\n\n"
        if prior_branch_failure:
            plan_prompt += (
                "=== PRIOR BRANCH FAILED PIE AUDIT (TRY AN ORTHOGONAL APPROACH) ===\n"
                f"{prior_branch_failure[:4000]}\n\n"
            )
        plan_prompt += (
            "Write a concise, concrete 4-6 bullet engineering plan:\n"
            "1. Exact files/symbols/commands to inspect first.\n"
            "2. Root-cause hypothesis or exact requirements checklist.\n"
            "3. Minimal implementation / command strategy.\n"
            "4. Deterministic verification command(s) to prove 100% completion.\n"
            "Keep under 250 words."
        )
        resp = self._chat_with_failover(
            self.config.architect,
            [{"role": "user", "content": plan_prompt}],
            system="You are a principal software architect. Be concise, concrete, and skeptical.",
            tools=[],
            role="architect",
            excluded_providers=excluded_providers,
            provider_events=provider_events,
        )
        return resp.text, resp.model

    def _chat_with_failover(
        self,
        spec: ModelSpec,
        messages: List[Dict[str, Any]],
        *,
        system: str,
        tools: List[Dict[str, Any]],
        role: str,
        excluded_providers: Optional[Set[str]] = None,
        provider_events: Optional[Dict[str, str]] = None,
    ) -> LLMResponse:
        """Multi-family resilience: if one provider blocks, errors, or silently returns an empty
        response (safety refusal or thinking-budget truncation), seamlessly fail over across all
        configured frontier families (Gemini -> Anthropic -> OpenAI) on the same turn."""
        all_candidates: List[ModelSpec] = [spec]
        for alt in (
            self.config.architect,
            self.config.fallback_executor,
            self.config.auditor,
            self.config.executor,
        ):
            if alt is None:
                continue
            if all(c.provider != alt.provider for c in all_candidates):
                all_candidates.append(alt)

        if excluded_providers:
            filtered = [c for c in all_candidates if c.provider not in excluded_providers]
            candidates = filtered if filtered else all_candidates
        else:
            candidates = all_candidates

        last_err: Optional[Exception] = None
        last_empty_resp: Optional[LLMResponse] = None
        for idx, cand in enumerate(candidates):
            try:
                use_role = role if cand.provider == spec.provider and idx == 0 else f"{role}_failover_{cand.provider}"
                resp = self.client.chat(cand, messages, system=system, tools=tools, role=use_role)
                if not resp.text.strip() and not resp.tool_calls:
                    if provider_events is not None:
                        provider_events[cand.provider] = "empty"
                    last_empty_resp = resp
                    if idx < len(candidates) - 1:
                        continue
                return resp
            except Exception as exc:
                last_err = exc
                msg = str(exc).lower()
                is_safety = any(
                    k in msg
                    for k in ("blocked", "filter", "safety", "policy", "refusal", "content_filter")
                )
                recoverable = is_safety or any(
                    k in msg
                    for k in (
                        "400",
                        "402",
                        "payment_required",
                        "quota",
                        "credit",
                        "429",
                        "overloaded",
                        "500",
                        "502",
                        "503",
                        "504",
                        "timeout",
                    )
                )
                if provider_events is not None:
                    provider_events[cand.provider] = "safety_block" if is_safety else "error"
                if recoverable and idx < len(candidates) - 1:
                    continue
                if last_empty_resp is not None:
                    return last_empty_resp
                raise
        if last_empty_resp is not None:
            return last_empty_resp
        raise RuntimeError(f"All failover providers failed: {last_err}")

    def run(
        self,
        task_prompt: str,
        sandbox: BaseSandbox,
        mode: TaskMode = TaskMode.TERMINAL,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> AgentRunResult:
        t0 = time.perf_counter()
        system = _system_prompt_for_mode(mode, is_fusion=True)

        # Build local AST/call-graph index automatically when operating on a local repo directory.
        repo_index: Optional[RepoIndex] = None
        repo_map_text = ""
        if self.config.enable_ast_indexer and isinstance(sandbox, LocalSandbox):
            if mode in (TaskMode.SWE_PR, TaskMode.REPO_QNA):
                repo_index = RepoIndex(Path(sandbox.workdir))
                repo_map_text = repo_index.relevant_context_for_prompt(task_prompt)

        initial_snapshot: Optional[str] = None
        if self.config.enable_git_snapshots and mode in (TaskMode.SWE_PR, TaskMode.TERMINAL):
            initial_snapshot = sandbox.create_git_snapshot("init")

        max_branches = (
            self.config.thresholds.max_branches
            if (self.config.enable_branching and mode == TaskMode.SWE_PR and initial_snapshot)
            else 1
        )

        candidates: List[BranchCandidate] = []
        all_verdicts: List[Dict[str, Any]] = []
        trajectory: List[Dict[str, Any]] = []
        pie_audits = 0
        pie_interventions = 0
        rollbacks = 0
        prior_failure_feedback = ""
        total_executor_turns_used = 0
        sticky_excluded: Set[str] = set()
        provider_empty_counts: Dict[str, int] = {}

        def _update_partial_snapshot(summary_text: str = "", evidence_text: str = "") -> None:
            self.last_partial_result = AgentRunResult(
                agent_name=f"qt-fusion({self.config.profile_name})",
                mode=mode,
                final_answer=summary_text,
                verification_evidence=evidence_text,
                git_diff="",
                turns_used=len(trajectory),
                branches_explored=max(1, len(candidates)),
                pie_audits=pie_audits,
                pie_interventions=pie_interventions,
                rollbacks=rollbacks,
                wall_time_s=round(time.perf_counter() - t0, 3),
                usage=self.tracker.summary(),
                pie_verdicts=list(all_verdicts),
                trajectory=list(trajectory),
                profile_name=self.config.profile_name,
                is_cross_family=self.config.is_cross_family,
            )

        for branch_idx in range(1, max_branches + 1):
            if cancel_event is not None and cancel_event.is_set():
                break
            # Adaptive shared turn budgeting: NEVER starve Branch 1 by statically halving max_turns!
            remaining_total_turns = self.config.max_turns - total_executor_turns_used
            if branch_idx > 1 and remaining_total_turns < 4:
                break
            turns_for_branch = max(1, remaining_total_turns)

            branch_id = f"branch_{branch_idx}"
            if branch_idx > 1 and initial_snapshot:
                if sandbox.rollback_git_snapshot(initial_snapshot):
                    rollbacks += 1

            plan_events: Dict[str, str] = {}
            plan, plan_model = self._build_architect_plan(
                task_prompt,
                mode,
                repo_map_text=repo_map_text,
                prior_branch_failure=prior_failure_feedback,
                excluded_providers=sticky_excluded,
                provider_events=plan_events,
            )
            for prov, ev in plan_events.items():
                if ev == "safety_block":
                    sticky_excluded.add(prov)
                elif ev == "empty":
                    provider_empty_counts[prov] = provider_empty_counts.get(prov, 0) + 1
                    if provider_empty_counts[prov] >= 2:
                        sticky_excluded.add(prov)

            trajectory.append(
                {
                    "turn": len(trajectory) + 1,
                    "branch": branch_id,
                    "role": "architect_plan",
                    "model": plan_model,
                    "text": plan[:1000],
                }
            )
            _update_partial_snapshot()

            executor = _ToolExecutor(
                sandbox,
                repo_index=repo_index,
                default_timeout_s=self.config.command_timeout_s,
            )
            messages: List[Dict[str, Any]] = [
                {
                    "role": "user",
                    "content": (
                        f"=== TASK ===\n{task_prompt}\n\n"
                        f"=== ARCHITECT PLAN ({branch_id}) ===\n{plan}\n\n"
                        "Execute this plan cleanly using the provided tools and call `submit_final` "
                        "once verified. Stay concise and avoid redundant re-reads."
                    ),
                }
            ]

            audit_revisions_used = 0
            qna_digs_used = 0
            branch_summary = ""
            branch_evidence = ""
            last_verdict: Optional[PIEVerdict] = None
            accepted = False
            submitted_at_least_once = False
            consecutive_empty_turns = 0
            escalated_turns_remaining = 0
            provider_cooldown_until: Dict[str, int] = {}
            soft_time_warned = False
            final_time_warned = False

            for local_turn in range(1, turns_for_branch + 1):
                if cancel_event is not None and cancel_event.is_set():
                    break

                # Cooperative wall-clock deadline awareness (prevents hard Harbor AgentTimeoutError!)
                if self.config.task_timeout_s > 0:
                    elapsed_s = time.perf_counter() - t0
                    if elapsed_s >= 0.98 * self.config.task_timeout_s:
                        break
                    if not final_time_warned and elapsed_s >= 0.90 * self.config.task_timeout_s:
                        final_time_warned = True
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"[QT-FUSION FINAL TIME LIMIT]: {int(elapsed_s)}s elapsed of "
                                    f"{self.config.task_timeout_s}s budget. Stop all further iteration "
                                    "and call `submit_final` RIGHT NOW with your best verified state."
                                ),
                            }
                        )
                    elif not soft_time_warned and elapsed_s >= 0.78 * self.config.task_timeout_s:
                        soft_time_warned = True
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"[QT-FUSION TIME BUDGET NOTICE]: {int(elapsed_s)}s elapsed of "
                                    f"{self.config.task_timeout_s}s budget. Stop open-ended exploration or "
                                    "micro-optimization, run final verification, and prepare to call `submit_final`."
                                ),
                            }
                        )

                turns_left = turns_for_branch - local_turn + 1
                if turns_for_branch >= 6 and turns_left == 3:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "[QT-FUSION BUDGET NOTICE]: 3 turns remaining. Stop exploratory reads, "
                                "run final verification checks if applicable, and prepare to call `submit_final`."
                            ),
                        }
                    )
                elif turns_for_branch >= 3 and turns_left == 1:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "[QT-FUSION FINAL TURN]: Final turn remaining. You MUST call `submit_final` "
                                "right now with your complete verified summary/answer and exact evidence."
                            ),
                        }
                    )

                # Sustained escalation from fast Executor to Architect when stuck in a repeated error loop
                stuck = executor.is_stuck_loop(self.config.thresholds.stuck_loop_threshold)
                if stuck:
                    escalated_turns_remaining = max(
                        escalated_turns_remaining, self.config.thresholds.escalation_turns
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "[QT-FUSION LOOP GUARD]: Repeated failing commands detected. "
                                "Step back, diagnose the root cause from the exact error output, "
                                "and try a fundamentally different fix or command."
                            ),
                        }
                    )
                    executor.recent_error_sigs.clear()

                if escalated_turns_remaining > 0:
                    escalated_turns_remaining -= 1
                    active_spec = self.config.architect
                    active_role = "architect_rescue"
                else:
                    active_spec = self.config.executor
                    active_role = "executor"

                turn_excluded = set(sticky_excluded) | {
                    p for p, until in provider_cooldown_until.items() if local_turn <= until
                }
                turn_events: Dict[str, str] = {}

                total_executor_turns_used += 1
                resp = self._chat_with_failover(
                    active_spec,
                    _compact_messages_for_llm(messages),
                    system=system,
                    tools=AGENT_TOOLS,
                    role=active_role,
                    excluded_providers=turn_excluded,
                    provider_events=turn_events,
                )
                for prov, ev in turn_events.items():
                    if ev == "safety_block":
                        sticky_excluded.add(prov)
                    elif ev == "empty":
                        provider_empty_counts[prov] = provider_empty_counts.get(prov, 0) + 1
                        provider_cooldown_until[prov] = (
                            local_turn + self.config.thresholds.empty_provider_cooldown_turns
                        )
                        if provider_empty_counts[prov] >= 2:
                            sticky_excluded.add(prov)

                messages.append(_assistant_msg_dict(resp))
                trajectory.append(
                    {
                        "turn": len(trajectory) + 1,
                        "branch": branch_id,
                        "role": active_role,
                        "model": resp.model,
                        "text": resp.text[:800],
                        "tool_calls": [{"name": tc.name, "arguments": tc.arguments} for tc in resp.tool_calls],
                    }
                )
                _update_partial_snapshot(branch_summary, branch_evidence)

                submission: Optional[Dict[str, str]] = None
                if not resp.tool_calls:
                    if not resp.text.strip():
                        consecutive_empty_turns += 1
                        if consecutive_empty_turns >= self.config.thresholds.max_consecutive_empty_turns:
                            break
                        # Guard against silent empty-response early exits (e.g. truncated thought turns)
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "[QT-FUSION EMPTY-TURN GUARD]: Your last turn produced no tool calls "
                                    "and no text. Continue executing the plan using tools (break large file "
                                    "writes into smaller chunks if needed) or call `submit_final` once verified."
                                ),
                            }
                        )
                        continue
                    consecutive_empty_turns = 0
                    submission = {"summary": resp.text, "evidence": executor.recent_evidence(6000)}
                else:
                    consecutive_empty_turns = 0
                    for tc in resp.tool_calls:
                        if cancel_event is not None and cancel_event.is_set():
                            break
                        out, sub = executor.execute(tc)
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.call_id,
                                "name": tc.name,
                                "content": out,
                            }
                        )
                        if sub is not None:
                            submission = sub

                if cancel_event is not None and cancel_event.is_set():
                    break
                if submission is None:
                    continue

                submitted_at_least_once = True
                branch_summary = submission["summary"]
                branch_evidence = submission["evidence"]

                if not self.config.enable_pie_gating:
                    accepted = True
                    break

                # ---- Cross-Family PIE Verification Gate ----
                pie_audits += 1
                if mode == TaskMode.SWE_PR:
                    diff_now = sandbox.git_diff_with_untracked() if sandbox.git_is_repo() else ""
                    status_now = sandbox.git_status() if sandbox.git_is_repo() else ""
                    verdict = self.verifier.audit_swe_patch(
                        issue_statement=task_prompt,
                        git_diff=diff_now,
                        test_output=branch_evidence + "\n\n" + executor.recent_evidence(8000),
                        git_status=status_now,
                    )
                elif mode == TaskMode.TERMINAL:
                    verdict = self.verifier.audit_terminal_state(
                        task_instruction=task_prompt,
                        trajectory_summary=executor.recent_evidence(12000),
                        verification_output=branch_evidence,
                        is_final_check=True,
                    )
                else:
                    verdict = self.verifier.audit_repo_qna(
                        question=task_prompt,
                        draft_answer=branch_summary,
                        retrieved_evidence=executor.recent_evidence(22000),
                    )

                last_verdict = verdict
                all_verdicts.append(
                    {
                        "branch": branch_id,
                        "turn": len(trajectory),
                        "approved": verdict.approved,
                        "action": verdict.action,
                        "calibrated_prob": verdict.calibrated_prob,
                        "rubric_score": verdict.rubric_score,
                        "confidence": verdict.confidence,
                        "blocking_defects": verdict.blocking_defects,
                        "non_blocking_notes": verdict.non_blocking_notes,
                        "verifier_backend": verdict.verifier_backend,
                    }
                )

                if verdict.approved:
                    accepted = True
                    break

                pie_interventions += 1

                # Handle mode-specific PIE intervention!
                if mode == TaskMode.REPO_QNA and qna_digs_used < self.config.thresholds.max_qna_dig_rounds and local_turn < turns_for_branch:
                    qna_digs_used += 1
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"[QT-FUSION PIE ABSTAIN-AND-DIG] (p={verdict.calibrated_prob:.2f}, "
                                f"rubric={verdict.rubric_score:.2f}):\n"
                                f"Gaps / ungrounded claims: {verdict.blocking_defects}\n"
                                f"Target dig query: {verdict.suggested_next_step}\n"
                                "Inspect the exact files/symbols above via `search_symbols` / `read_file` "
                                "and resubmit a 100% grounded answer with exact `file:line` citations."
                            ),
                        }
                    )
                    continue

                if verdict.action == "branch" and branch_idx < max_branches and (self.config.max_turns - total_executor_turns_used) >= 4:
                    prior_failure_feedback = (
                        f"Branch {branch_id} scored p={verdict.calibrated_prob:.2f}, "
                        f"rubric={verdict.rubric_score:.2f}. Blocking defects: {verdict.blocking_defects}. "
                        f"Hint: {verdict.suggested_next_step}"
                    )
                    break

                if audit_revisions_used < self.config.thresholds.max_audit_revisions and local_turn < turns_for_branch:
                    audit_revisions_used += 1
                    # Escalate PIE-directed revision turns to the stronger Architect model
                    escalated_turns_remaining = max(
                        escalated_turns_remaining, self.config.thresholds.escalation_turns
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"[QT-FUSION PIE AUDIT FEEDBACK] (action={verdict.action}, "
                                f"p={verdict.calibrated_prob:.2f}, rubric={verdict.rubric_score:.2f}):\n"
                                f"Blocking defects: {verdict.blocking_defects}\n"
                                f"Non-blocking notes: {verdict.non_blocking_notes}\n"
                                f"Required next step: {verdict.suggested_next_step}\n"
                                "Fix these issues, re-run verification commands, and call `submit_final` again."
                            ),
                        }
                    )
                    continue

                # Exhausted revisions on this branch -> record candidate & move to next branch if allowed
                prior_failure_feedback = (
                    f"Branch {branch_id} exhausted revisions (p={verdict.calibrated_prob:.2f}, "
                    f"defects={verdict.blocking_defects})."
                )
                break

            # Forced Final Synthesis Safety Net: NEVER throw away gathered evidence as empty "" on turn exhaustion!
            if not branch_summary.strip() and executor.evidence_log and not (cancel_event is not None and cancel_event.is_set()):
                synth_spec = self.config.architect if mode == TaskMode.REPO_QNA else self.config.executor
                synth_prompt = (
                    "The tool turn budget is exhausted. Using ONLY the concrete evidence already gathered below "
                    "(do NOT fabricate any facts, outputs, or line numbers), write the complete final answer/summary "
                    "addressing every part of the user's task with exact `file:line` citations where applicable.\n\n"
                    f"=== TASK ===\n{task_prompt}\n\n"
                    f"=== GATHERED EVIDENCE ===\n{executor.recent_evidence(24000)}"
                )
                try:
                    synth_resp = self._chat_with_failover(
                        synth_spec,
                        [{"role": "user", "content": synth_prompt}],
                        system=system,
                        tools=[],
                        role="forced_final_synthesis",
                        excluded_providers=sticky_excluded,
                    )
                    if synth_resp.text.strip():
                        branch_summary = synth_resp.text.strip()
                        branch_evidence = executor.recent_evidence(6000)
                        trajectory.append(
                            {
                                "turn": len(trajectory) + 1,
                                "branch": branch_id,
                                "role": "forced_final_synthesis",
                                "model": synth_resp.model,
                                "text": branch_summary[:800],
                                "tool_calls": [],
                            }
                        )
                except Exception:
                    pass

            branch_diff = sandbox.git_diff() if sandbox.git_is_repo() else ""
            if submitted_at_least_once:
                cand_test_passed = accepted or (
                    last_verdict is not None and not last_verdict.blocking_defects and executor.verified_pass_count > 0
                )
                cand_pie = last_verdict.calibrated_prob if last_verdict else (0.75 if executor.verified_pass_count > 0 else 0.5)
                cand_blocking_ok = (not last_verdict.blocking_defects) if last_verdict else True
                cand_rubric = last_verdict.rubric_score if last_verdict else 0.5
            else:
                # Unsubmitted timed-out branch must NEVER outrank an audited submitted branch
                cand_test_passed = False
                cand_pie = 0.10
                cand_blocking_ok = False
                cand_rubric = 0.10

            candidates.append(
                BranchCandidate(
                    branch_id=branch_id,
                    summary=branch_summary,
                    patch_diff=branch_diff,
                    test_passed=cand_test_passed,
                    pie_score=cand_pie,
                    blocking_ok=cand_blocking_ok,
                    rubric_score=cand_rubric,
                    defects=last_verdict.blocking_defects if last_verdict else ([] if submitted_at_least_once else ["turn_budget_exhausted_without_submit"]),
                    metadata={"evidence": branch_evidence, "verified_pass_count": executor.verified_pass_count},
                )
            )

            if accepted:
                break

        if not candidates:
            candidates.append(
                BranchCandidate(
                    branch_id="branch_0",
                    summary="",
                    patch_diff="",
                    test_passed=False,
                    pie_score=0.0,
                    blocking_ok=False,
                    rubric_score=0.0,
                    defects=["cancelled_before_execution"],
                    metadata={"evidence": "", "verified_pass_count": 0},
                )
            )

        # QT 3.14 C2_state_floor selection across all explored candidate branches
        survivors = select_surviving_branches(candidates, self.config.thresholds)
        winner = survivors[0] if survivors else candidates[0]

        # If winner came from an earlier branch (not currently checked out) and has a meaningful patch, restore it!
        if (
            len(candidates) > 1
            and winner.branch_id != candidates[-1].branch_id
            and initial_snapshot
            and winner.patch_diff.strip()
        ):
            if sandbox.rollback_git_snapshot(initial_snapshot):
                sandbox.apply_patch_text(winner.patch_diff)
                rollbacks += 1

        return AgentRunResult(
            agent_name=f"qt-fusion({self.config.profile_name})",
            mode=mode,
            final_answer=winner.summary,
            verification_evidence=str(winner.metadata.get("evidence", "")),
            git_diff=winner.patch_diff,
            turns_used=len(trajectory),
            branches_explored=len(candidates),
            pie_audits=pie_audits,
            pie_interventions=pie_interventions,
            rollbacks=rollbacks,
            wall_time_s=round(time.perf_counter() - t0, 3),
            usage=self.tracker.summary(),
            pie_verdicts=all_verdicts,
            trajectory=trajectory,
            profile_name=self.config.profile_name,
            is_cross_family=self.config.is_cross_family,
        )
