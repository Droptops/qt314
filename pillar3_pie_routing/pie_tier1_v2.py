#!/usr/bin/env python3
"""Pillar 3A v2: PIE Tier 1 Exact-Oracle Harness — State-Level Fatal-Kill Calibration Follow-Up.

Directly addresses the honest H2 kill from PIE Tier 1 v1 (where fixed branch threshold C=0.40 sat
below the ~95% dead-end base rate, yielding f=4.7% branch false-kill yet f_fatal=1.0 state collapse).

Immutable v1 results in results/pillar3_pie/ are untouched; this script writes a fresh
pre-registration (preregistration_v2.json + SHA-256) and append-only ledger_v2.jsonl to
results/pillar3_pie_v2/.

Conditions compared on the EXACT same 20 cal / 30 test Game of 24 + 6 cal / 12 test 5x5 Crosswords:
  A  : Direct single-path Explorer (Qwen/Qwen3-8B)
  U  : Unpruned BFS/Row search (breadth=5) + Shadow Mode logging ALL pruners against exact oracle
  B  : Explorer + 3-Vote ToT Self-Judge enforced
  C1 : v1 Negative Control — branch-level threshold (no state survival floor -> reproduces f_fatal=1.0)
  C2 : State-Level Fatal-Kill Calibrated Pruner + Top-k Survival Floor (k_min=2, breadth=2)
  C3 : Adaptive Calibrated Beam Pruner (ranks siblings by calibrated P(keep), prunes below
       state-level tau_fatal with adaptive k=1..2 beam budget & margin stop)
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import re
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

# Reuse exact puzzle generators, oracles, and word-square suite from v1 for 100% apples-to-apples parity!
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pie_tier1 import (  # noqa: E402
    MINI_CROSSWORDS,
    ExplorerLLM,
    Ledger,
    apply_24_step,
    binary_ece,
    can_reach_24,
    check_direct_24_answer,
    choose_kill_threshold,
    generate_game24_puzzles,
    propose_24_children,
    route_authority,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PIE Tier 1 v2 — State-Level Fatal-Kill Calibration Follow-Up")
    p.add_argument("--explorer-model", type=str, default="Qwen/Qwen3-8B")
    p.add_argument("--pruner-model", type=str, default="mistralai/Mistral-7B-Instruct-v0.2")
    p.add_argument("--output-dir", type=str, default="/home/droptops/qt314/results/pillar3_pie_v2")
    p.add_argument("--n-24-cal", type=int, default=20)
    p.add_argument("--n-24-test", type=int, default=30)
    p.add_argument("--n-cw-cal", type=int, default=6)
    p.add_argument("--n-cw-test", type=int, default=12)
    p.add_argument("--token-budget-24", type=int, default=1200)
    p.add_argument("--token-budget-cw", type=int, default=1800)
    p.add_argument("--c2-beam", type=int, default=2, help="State-level survival floor & max pruned frontier width")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Cross-Family Non-Generative Typed-Logit Pruner (0-shot & 3-shot calibrated)
# ---------------------------------------------------------------------------

FEWSHOT_PRUNER_HEADER = (
    "You are a calibrated branch viability pruner. Judge if the partial search state can still reach a valid solution.\n"
    "Examples:\n"
    "State: Game of 24 remaining numbers: ['24'] (depth 3/3) -> A\n"
    "State: Game of 24 remaining numbers: ['8', '3'] (depth 2/3) -> A\n"
    "State: Game of 24 remaining numbers: ['6', '4'] (depth 2/3) -> A\n"
    "State: Game of 24 remaining numbers: ['1', '1'] (depth 2/3) -> C\n"
    "State: Game of 24 remaining numbers: ['13', '13', '13'] (depth 1/3) -> C\n"
    "State: Game of 24 remaining numbers: ['11/7', '2'] (depth 2/3) -> C\n"
    "Choices:\nA: keep (viable)\nB: unsure\nC: kill (dead end)\n\n"
)


class CalibratedTypedPrunerV2:
    """Zero-token cross-family typed-logit pruner supporting batched scoring and state-level calibration."""

    def __init__(self, model_id: str, fewshot: bool = True) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.fewshot = fewshot
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16
        ).to("cuda").eval()
        self.id_keep = self.tok.encode("A", add_special_tokens=False)[-1]
        self.id_unsure = self.tok.encode("B", add_special_tokens=False)[-1]
        self.id_kill = self.tok.encode("C", add_special_tokens=False)[-1]
        self.temperature = 1.0
        self.bias = 0.0
        self._cache: dict[str, tuple[str, float, float, torch.Tensor]] = {}

    def _format_prompt(self, state_prompt: str) -> str:
        if self.fewshot:
            return f"{FEWSHOT_PRUNER_HEADER}State: {state_prompt}\nAnswer with a single letter (A, B, or C): "
        return (
            "You are a calibrated branch pruner. Judge if the partial state below can still reach a valid solution.\n"
            "Choices:\nA: keep (viable)\nB: unsure\nC: kill (dead end)\n\n"
            f"{state_prompt}\nAnswer with a single letter (A, B, or C): "
        )

    @torch.inference_mode()
    def raw_logits_batch(self, state_prompts: list[str], batch_size: int = 32) -> list[torch.Tensor]:
        out_logits: list[torch.Tensor] = []
        for i in range(0, len(state_prompts), batch_size):
            chunk = [self._format_prompt(s) for s in state_prompts[i : i + batch_size]]
            enc = self.tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=768).to(self.model.device)
            logits = self.model(**enc).logits[:, -1, [self.id_keep, self.id_unsure, self.id_kill]].float().cpu()
            for row in logits:
                out_logits.append(row)
        return out_logits

    def score_from_raw(self, raw: torch.Tensor) -> tuple[str, float, float]:
        margin = float(raw[2] - raw[0])
        z = (margin / max(self.temperature, 1e-3)) + self.bias
        p_kill = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
        p_keep = 1.0 - p_kill
        if p_kill >= 0.60:
            ans = "kill"
        elif p_keep >= 0.60:
            ans = "keep"
        else:
            ans = "unsure"
        return ans, p_kill, p_keep

    def predict_batch(self, state_prompts: list[str]) -> list[tuple[str, float, float]]:
        missing = [s for s in state_prompts if s not in self._cache]
        if missing:
            raws = self.raw_logits_batch(missing)
            for s, raw in zip(missing, raws):
                ans, pk, pkeep = self.score_from_raw(raw)
                self._cache[s] = (ans, pk, pkeep, raw)
        return [(self._cache[s][0], self._cache[s][1], self._cache[s][2]) for s in state_prompts]

    def fit_calibration(self, raw_logits_list: list[torch.Tensor], oracle_viable: list[bool]) -> dict[str, float]:
        X = torch.stack(raw_logits_list)
        margins = X[:, 2] - X[:, 0]
        y_dead = torch.tensor([0.0 if v else 1.0 for v in oracle_viable], dtype=torch.float32)
        log_t = torch.zeros((), requires_grad=True)
        bias = torch.zeros((), requires_grad=True)
        opt = torch.optim.LBFGS([log_t, bias], lr=0.2, max_iter=80)

        def closure():
            opt.zero_grad()
            z = margins / log_t.exp().clamp(0.1, 10.0) + bias
            loss = F.binary_cross_entropy_with_logits(z, y_dead) + 0.002 * (bias.pow(2) + log_t.pow(2))
            loss.backward()
            return loss

        opt.step(closure)
        self.temperature = float(log_t.exp().clamp(0.1, 10.0).item())
        self.bias = float(bias.item())
        self._cache.clear()
        with torch.no_grad():
            z = margins / self.temperature + self.bias
            probs = torch.sigmoid(z).numpy()
        y_np = y_dead.numpy()
        auc = float(roc_auc_score(y_np, probs)) if len(set(y_np.tolist())) > 1 else 0.5
        ece = binary_ece(probs, y_np)
        return {
            "temperature": round(self.temperature, 4),
            "bias": round(self.bias, 4),
            "cal_auc_dead": round(auc, 4),
            "cal_ece": round(ece, 4),
            "cal_dead_base_rate": round(float(y_np.mean()), 4),
        }

    def close(self) -> None:
        del self.model
        del self.tok
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# State-Level Fatal-Kill Calibration (Doc 2 Core Fix!)
# ---------------------------------------------------------------------------


def calibrate_state_fatal_threshold(
    cal_items: list[dict],
    cal_p_kills: list[float],
    max_f_fatal: float = 0.15,
    k_floor: int = 2,
) -> dict[str, Any]:
    """Select the lowest kill threshold tau_fatal on the calibration split whose STATE-LEVEL
    fatal-kill rate f_fatal <= max_f_fatal (both raw threshold and with k_floor survival guarantee).
    """
    # Group branches by (puzzle_id, depth) state
    states: dict[tuple[str, int], list[tuple[bool, float]]] = {}
    for it, pk in zip(cal_items, cal_p_kills):
        states.setdefault((it["puzzle_id"], it["depth"]), []).append((it["oracle_viable"], float(pk)))

    p_arr = np.array(cal_p_kills, dtype=np.float64)
    # Candidate thresholds across empirical quantiles of p_kill (high resolution near upper tail!)
    cand_grid = sorted(set(np.quantile(p_arr, np.linspace(0.20, 0.995, 60)).tolist() + [0.999]))

    def eval_policy(th: float, floor_k: int) -> tuple[float, float, float]:
        kills = 0
        total = 0
        viable_states = 0
        fatal_states = 0
        for branches in states.values():
            # Rank siblings by ascending p_kill (highest survival probability first)
            order = sorted(range(len(branches)), key=lambda i: branches[i][1])
            killed_flags = [False] * len(branches)
            for rank_i, b_idx in enumerate(order):
                _, pk = branches[b_idx]
                if rank_i >= floor_k and pk >= th:
                    killed_flags[b_idx] = True
                    kills += 1
                total += 1
            viables = [killed_flags[i] for i, (v, _) in enumerate(branches) if v]
            if viables:
                viable_states += 1
                if all(viables):
                    fatal_states += 1
        return kills / max(1, total), fatal_states / max(1, viable_states), th

    # 1. Pure threshold without floor (shows how high tau must be without a survival floor)
    tau_no_floor = 0.999
    for th in cand_grid:
        k_sh, f_fat, _ = eval_policy(th, floor_k=0)
        if f_fat <= max_f_fatal:
            tau_no_floor = float(th)
            break

    # 2. State-level survival-floor threshold (keeps top k_floor siblings, kills rest >= tau_fatal)
    tau_floor = float(cand_grid[-1])
    best_stats = (0.0, 0.0)
    for th in cand_grid:
        k_sh, f_fat, _ = eval_policy(th, floor_k=k_floor)
        if f_fat <= max_f_fatal:
            tau_floor = float(th)
            best_stats = (k_sh, f_fat)
            break

    return {
        "tau_fatal_no_floor": round(tau_no_floor, 5),
        "tau_fatal_with_floor": round(tau_floor, 5),
        "k_floor": k_floor,
        "cal_kill_share_with_floor": round(best_stats[0], 4),
        "cal_f_fatal_with_floor": round(best_stats[1], 4),
        "p_kill_quantiles": {
            "q10": round(float(np.quantile(p_arr, 0.10)), 4),
            "q50": round(float(np.quantile(p_arr, 0.50)), 4),
            "q90": round(float(np.quantile(p_arr, 0.90)), 4),
        },
    }


def summarize_shadow_v2(
    shadow_items: list[dict],
    pruner_scores: dict[str, tuple[str, float, float]],
    kill_thresh_sj: float,
    kill_thresh_c1: float,
    tau_fatal_c2: float,
    k_floor: int = 2,
) -> dict[str, dict[str, Any]]:
    """Compute Table 8.1 shadow metrics for Self-Judge, C1 (fixed branch), and C2 (state-level floor)."""
    out: dict[str, dict[str, Any]] = {}

    # Group by (puzzle_id, depth) so state-level policies apply identically in shadow mode
    by_state: dict[tuple[str, int], list[dict]] = {}
    for it in shadow_items:
        by_state.setdefault((it["puzzle_id"], it["depth"]), []).append(it)

    policies = [
        ("self_judge", 0),
        ("c1_fixed_branch_v1", 0),
        ("c2_state_fatal_floor", k_floor),
    ]

    for pname, floor_k in policies:
        p_kills = []
        is_dead = []
        kills = 0
        false_kills = 0
        viable_states = 0
        fatal_states = 0
        subtree_toks = []

        for state_items in by_state.values():
            scored = []
            for it in state_items:
                if pname == "self_judge":
                    pk = it["sj_p_kill"]
                else:
                    _, pk, _ = pruner_scores[it["state_str"]]
                scored.append((it, pk))

            # Sort siblings by ascending p_kill (most viable first)
            scored.sort(key=lambda t: t[1])
            state_killed = []
            for rank_i, (it, pk) in enumerate(scored):
                dead = not it["oracle_viable"]
                p_kills.append(pk)
                is_dead.append(dead)
                if pname == "self_judge":
                    wk = pk >= kill_thresh_sj
                elif pname == "c1_fixed_branch_v1":
                    wk = pk >= kill_thresh_c1
                else:
                    wk = (rank_i >= floor_k) and (pk >= tau_fatal_c2)
                state_killed.append((it["oracle_viable"], wk))
                if wk:
                    kills += 1
                    if not dead:
                        false_kills += 1
                    rem_depth = max(1, 3 - it["depth"])
                    subtree_toks.append(it["prop_tok"] * rem_depth)

            viables = [wk for v, wk in state_killed if v]
            if viables:
                viable_states += 1
                if all(viables):
                    fatal_states += 1

        n = len(shadow_items)
        k_share = kills / max(1, n)
        f_branch = false_kills / max(1, kills)
        f_fatal = fatal_states / max(1, viable_states)
        T_mean = float(np.mean(subtree_toks)) if subtree_toks else 0.0
        p_np = np.array(p_kills, dtype=float)
        d_np = np.array(is_dead, dtype=float)
        ece = binary_ece(p_np, d_np)
        auc = float(roc_auc_score(d_np, p_np)) if len(set(d_np.tolist())) > 1 else 0.5
        c_d_tok = 24.0 if pname == "self_judge" else 1.0
        R_est = T_mean * 1.5
        S_tok = k_share * (T_mean - f_branch * R_est) - c_d_tok

        out[pname] = {
            "decisions": n,
            "would_be_kill_share_k": round(k_share, 4),
            "false_kill_rate_branch_f": round(f_branch, 4),
            "fatal_kill_rate_state_f_fatal": round(f_fatal, 4),
            "calibration_error_ece": round(ece, 4),
            "ranking_auc_dead": round(auc, 4),
            "mean_subtree_tokens_T": round(T_mean, 1),
            "expected_saving_S_tokens": round(S_tok, 2),
        }
    return out


# ---------------------------------------------------------------------------
# Game of 24 & 5x5 Crosswords Enforced Runners (with State-Level Survival!)
# ---------------------------------------------------------------------------


def run_game24_v2(
    condition: str,
    puzzles: list[list[int]],
    explorer: ExplorerLLM,
    pruner: CalibratedTypedPrunerV2 | None,
    kill_thresh: float,
    budget: int,
    ledger: Ledger,
    c2_beam: int = 2,
    shadow_collect: list[dict] | None = None,
) -> dict[str, Any]:
    solved = 0
    total_tokens = 0
    pruned_count = 0
    total_branches = 0
    wall_t0 = time.perf_counter()

    for idx, puz in enumerate(puzzles):
        pid = f"g24_{idx:03d}"
        if condition == "A":
            prompt = f"Use the four numbers {puz} each exactly once with +, -, *, / and parentheses to make 24. Output ONLY the final arithmetic expression."
            txt, ntok = explorer.generate(prompt, max_new_tokens=64, temperature=0.0)
            total_tokens += ntok
            if check_direct_24_answer(puz, txt):
                solved += 1
            continue

        frontier: list[tuple[str, list[Fraction]]] = [("root", [Fraction(x, 1) for x in puz])]
        puz_tokens = 0
        puz_solved = False

        for depth in range(3):
            if puz_tokens >= budget or not frontier or puz_solved:
                break
            depth_proposals: list[tuple[str, str, str, list[Fraction], bool, int]] = []
            for parent_id, state in frontier:
                if puz_tokens >= budget:
                    break
                children, prop_tok = propose_24_children(explorer, state)
                puz_tokens += prop_tok
                for c_i, ch in enumerate(children):
                    bid = f"d{depth}_{parent_id}_{c_i}"
                    viable = can_reach_24(ch)
                    if len(ch) == 1 and ch[0] == Fraction(24, 1):
                        puz_solved = True
                    state_str = f"Game of 24 remaining numbers: {[str(x) for x in ch]} (depth {depth+1}/3)"
                    depth_proposals.append((bid, parent_id, state_str, ch, viable, prop_tok))

            if puz_solved or not depth_proposals:
                break

            total_branches += len(depth_proposals)
            next_candidates: list[tuple[str, list[Fraction], float]] = []

            if condition == "U":
                for bid, parent_id, state_str, ch, viable, prop_tok in depth_proposals:
                    sj_ans, sj_pk, sj_pkeep, sj_tok = explorer.self_judge_branch(state_str)
                    ledger.record(
                        condition="U", task="game24", puzzle_id=pid, branch_id=bid, parent_id=parent_id,
                        state_str=state_str, question_id="g24_viable_v2", polarity="kill_is_dead",
                        pruner_name="self_judge_shadow", answer=sj_ans, p_kill=sj_pk, p_keep=sj_pkeep,
                        posture="EXECUTE", oracle_viable=viable, tokens_spent=prop_tok, outcome="shadow",
                    )
                    if shadow_collect is not None:
                        shadow_collect.append({
                            "puzzle_id": pid, "branch_id": bid, "parent_id": parent_id, "depth": depth,
                            "state_str": state_str, "oracle_viable": viable,
                            "sj_ans": sj_ans, "sj_p_kill": sj_pk, "sj_p_keep": sj_pkeep, "sj_tok": sj_tok,
                            "prop_tok": prop_tok,
                        })
                    next_candidates.append((bid, ch, 1.0))
                frontier = [(t[0], t[1]) for t in next_candidates[:5]]

            elif condition == "B":
                for bid, parent_id, state_str, ch, viable, prop_tok in depth_proposals:
                    sj_ans, sj_pk, sj_pkeep, sj_tok = explorer.self_judge_branch(state_str)
                    puz_tokens += sj_tok
                    posture = route_authority(sj_ans, sj_pk, sj_pkeep, kill_thresh)
                    ledger.record(
                        condition="B", task="game24", puzzle_id=pid, branch_id=bid, parent_id=parent_id,
                        state_str=state_str, question_id="g24_viable_v2", polarity="kill_is_dead",
                        pruner_name="self_judge", answer=sj_ans, p_kill=sj_pk, p_keep=sj_pkeep,
                        posture=posture, oracle_viable=viable, tokens_spent=prop_tok + sj_tok, outcome="enforced",
                    )
                    if posture != "STOP":
                        next_candidates.append((bid, ch, sj_pkeep))
                    else:
                        pruned_count += 1
                next_candidates.sort(key=lambda t: t[2], reverse=True)
                frontier = [(t[0], t[1]) for t in next_candidates[:5]]

            elif condition in ("C1", "C2", "C3"):
                assert pruner is not None
                scores = pruner.predict_batch([p[2] for p in depth_proposals])
                # Sort siblings across this depth by descending calibrated P(keep) (ascending p_kill)
                ranked = sorted(
                    zip(depth_proposals, scores),
                    key=lambda pair: pair[1][1],  # ascending p_kill
                )
                for rank_i, ((bid, parent_id, state_str, ch, viable, prop_tok), (ans, pk, pkeep)) in enumerate(ranked):
                    if condition == "C1":
                        # v1 negative control: naive branch-level threshold without state survival floor
                        posture = "STOP" if pk >= kill_thresh else "EXECUTE"
                    elif condition == "C2":
                        # State-level survival floor: ALWAYS keep top c2_beam siblings, kill rest >= tau_fatal
                        if rank_i < c2_beam:
                            posture = "EXECUTE"
                        elif pk >= kill_thresh:
                            posture = "STOP"
                        else:
                            posture = "EXECUTE"
                    else:  # C3: Adaptive Calibrated Beam + Margin Stop
                        # Keep top-1 if it beats rank-2 by confident survival margin (>=0.03), else keep top c2_beam
                        top_pkeep = ranked[0][1][2]
                        second_pkeep = ranked[1][1][2] if len(ranked) > 1 else 0.0
                        adaptive_k = 1 if (top_pkeep - second_pkeep >= 0.03 and depth >= 1) else c2_beam
                        posture = "EXECUTE" if rank_i < adaptive_k else "STOP"

                    ledger.record(
                        condition=condition, task="game24", puzzle_id=pid, branch_id=bid, parent_id=parent_id,
                        state_str=state_str, question_id="g24_viable_v2", polarity="kill_is_dead",
                        pruner_name=f"calibrated_mistral_{condition}", answer=ans, p_kill=pk, p_keep=pkeep,
                        posture=posture, oracle_viable=viable, tokens_spent=prop_tok, outcome="enforced",
                    )
                    if posture != "STOP":
                        next_candidates.append((bid, ch, pkeep))
                    else:
                        pruned_count += 1

                max_width = 5 if condition == "C1" else c2_beam
                next_candidates.sort(key=lambda t: t[2], reverse=True)
                frontier = [(t[0], t[1]) for t in next_candidates[:max_width]]

        total_tokens += puz_tokens
        if puz_solved:
            solved += 1

    wall_s = time.perf_counter() - wall_t0
    return {
        "condition": condition,
        "n_puzzles": len(puzzles),
        "solved": solved,
        "solve_rate": round(solved / max(1, len(puzzles)), 4),
        "total_tokens": total_tokens,
        "tokens_per_solve": round(total_tokens / max(1, solved), 1) if solved > 0 else -1.0,
        "tokens_per_puzzle": round(total_tokens / max(1, len(puzzles)), 1),
        "prune_rate": round(pruned_count / max(1, total_branches), 4),
        "wall_s_per_puzzle": round(wall_s / max(1, len(puzzles)), 2),
    }


def run_crosswords_v2(
    puzzles: list[dict],
    explorer: ExplorerLLM,
    pruner: CalibratedTypedPrunerV2 | None,
    condition: str,
    kill_thresh: float,
    budget: int,
    ledger: Ledger,
    shadow_collect: list[dict] | None = None,
) -> dict[str, Any]:
    solved = 0
    total_tokens = 0
    row_acc_sum = 0.0
    t0 = time.perf_counter()

    for puz in puzzles:
        pid = puz["id"]
        target = puz["grid"]
        h_clues = puz["h_clues"]
        if condition == "A":
            clue_txt = "\n".join(f"Row {i+1}: {c}" for i, c in enumerate(h_clues))
            prompt = f"Solve this 5x5 word-square crossword. Give 5 uppercase 5-letter words, one per line:\n{clue_txt}"
            txt, ntok = explorer.generate(prompt, max_new_tokens=64, temperature=0.0)
            total_tokens += ntok
            words = [w.upper() for w in re.findall(r"\b[A-Za-z]{5}\b", txt)][:5]
            correct_rows = sum(1 for i, w in enumerate(words) if i < 5 and w == target[i])
            row_acc_sum += correct_rows / 5.0
            if correct_rows == 5:
                solved += 1
            continue

        puz_tokens = 0
        filled: list[str] = []
        for row_idx in range(5):
            if puz_tokens >= budget:
                break
            prefix_constraint = "".join(filled[r][row_idx] for r in range(row_idx))
            prompt = (
                f"5x5 Word Square Row {row_idx+1}/5.\n"
                f"Clue: {h_clues[row_idx]}\n"
                f"Must start with prefix '{prefix_constraint}' (length 5 uppercase word).\n"
                "Propose 3 candidate 5-letter English words, one per line:"
            )
            txt, prop_tok = explorer.generate(prompt, max_new_tokens=36, temperature=0.6)
            puz_tokens += prop_tok
            cands = []
            for w in re.findall(r"\b[A-Za-z]{5}\b", txt):
                wu = w.upper()
                if wu not in cands:
                    cands.append(wu)
            cands = cands[:3] or ["AAAAA"]

            state_strs = [
                f"5x5 Crossword Row {row_idx+1}: clue='{h_clues[row_idx]}', prefix='{prefix_constraint}', candidate='{w}', prior_rows={filled}"
                for w in cands
            ]
            scored: list[tuple[str, float]] = []

            if condition in ("U", "B"):
                for ci, (word, st_s) in enumerate(zip(cands, state_strs)):
                    viable = word == target[row_idx]
                    bid = f"r{row_idx}_c{ci}"
                    sj_ans, sj_pk, sj_pkeep, sj_tok = explorer.self_judge_branch(st_s)
                    if condition == "U":
                        ledger.record(
                            condition="U", task="crosswords", puzzle_id=pid, branch_id=bid,
                            parent_id=f"r{row_idx-1}" if row_idx else "root",
                            state_str=st_s, question_id="cw_row_viable_v2", polarity="kill_is_dead",
                            pruner_name="self_judge_shadow", answer=sj_ans, p_kill=sj_pk, p_keep=sj_pkeep,
                            posture="EXECUTE", oracle_viable=viable, tokens_spent=prop_tok, outcome="shadow",
                        )
                        if shadow_collect is not None:
                            shadow_collect.append({
                                "puzzle_id": pid, "branch_id": bid, "depth": row_idx,
                                "state_str": st_s, "oracle_viable": viable,
                                "sj_ans": sj_ans, "sj_p_kill": sj_pk, "sj_p_keep": sj_pkeep, "sj_tok": sj_tok,
                                "prop_tok": prop_tok,
                            })
                        scored.append((word, 1.0))
                    else:
                        puz_tokens += sj_tok
                        posture = route_authority(sj_ans, sj_pk, sj_pkeep, kill_thresh)
                        ledger.record(
                            condition="B", task="crosswords", puzzle_id=pid, branch_id=bid,
                            parent_id=f"r{row_idx-1}" if row_idx else "root",
                            state_str=st_s, question_id="cw_row_viable_v2", polarity="kill_is_dead",
                            pruner_name="self_judge", answer=sj_ans, p_kill=sj_pk, p_keep=sj_pkeep,
                            posture=posture, oracle_viable=viable, tokens_spent=prop_tok + sj_tok, outcome="enforced",
                        )
                        if posture != "STOP":
                            scored.append((word, sj_pkeep))
            else:
                assert pruner is not None
                scores = pruner.predict_batch(state_strs)
                ranked = sorted(enumerate(zip(cands, state_strs, scores)), key=lambda x: x[1][2][1])
                for rank_i, (ci, (word, st_s, (ans, pk, pkeep))) in enumerate(ranked):
                    viable = word == target[row_idx]
                    bid = f"r{row_idx}_c{ci}"
                    if condition == "C1":
                        posture = "STOP" if pk >= kill_thresh else "EXECUTE"
                    else:
                        # State-level survival floor (k_min=1 on 3-candidate crossword row)
                        posture = "EXECUTE" if (rank_i == 0 or pk < kill_thresh) else "STOP"
                    ledger.record(
                        condition=condition, task="crosswords", puzzle_id=pid, branch_id=bid,
                        parent_id=f"r{row_idx-1}" if row_idx else "root",
                        state_str=st_s, question_id="cw_row_viable_v2", polarity="kill_is_dead",
                        pruner_name=f"calibrated_mistral_{condition}", answer=ans, p_kill=pk, p_keep=pkeep,
                        posture=posture, oracle_viable=viable, tokens_spent=prop_tok, outcome="enforced",
                    )
                    if posture != "STOP":
                        scored.append((word, pkeep))

            if scored:
                scored.sort(key=lambda t: t[1], reverse=True)
                filled.append(scored[0][0])
            else:
                filled.append(cands[0])

        total_tokens += puz_tokens
        correct_rows = sum(1 for i in range(min(5, len(filled))) if filled[i] == target[i])
        row_acc_sum += correct_rows / 5.0
        if correct_rows == 5:
            solved += 1

    wall_s = time.perf_counter() - t0
    return {
        "condition": condition,
        "n_puzzles": len(puzzles),
        "solved": solved,
        "solve_rate": round(solved / max(1, len(puzzles)), 4),
        "mean_row_acc": round(row_acc_sum / max(1, len(puzzles)), 4),
        "total_tokens": total_tokens,
        "tokens_per_puzzle": round(total_tokens / max(1, len(puzzles)), 1),
        "wall_s_per_puzzle": round(wall_s / max(1, len(puzzles)), 2),
    }


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Freeze v2 pre-registration BEFORE any scored run
    prereg = {
        "protocol": "QT-3.14 PIE Tier 1 v2 — State-Level Fatal-Kill Calibration Follow-Up",
        "explorer_model": args.explorer_model,
        "pruner_model": args.pruner_model,
        "kill_criteria": {
            "H1_min_token_reduction_pct_vs_U": 35.0,
            "H2_max_solve_rate_drop_pts_vs_U": 2.0,
            "H2_max_state_f_fatal": 0.25,
            "H3_pruner_ece_below": 0.10,
        },
        "c2_beam": args.c2_beam,
        "n_24_cal": args.n_24_cal,
        "n_24_test": args.n_24_test,
        "n_cw_cal": args.n_cw_cal,
        "n_cw_test": args.n_cw_test,
        "token_budget_24": args.token_budget_24,
        "token_budget_cw": args.token_budget_cw,
        "seed": args.seed,
    }
    prereg_bytes = json.dumps(prereg, indent=2, sort_keys=True).encode("utf-8")
    prereg_sha = hashlib.sha256(prereg_bytes).hexdigest()
    (out_dir / "preregistration_v2.json").write_bytes(prereg_bytes)
    (out_dir / "preregistration_v2.sha256").write_text(prereg_sha + "\n")
    print(f"[Pre-Reg v2] Frozen SHA-256: {prereg_sha}", flush=True)

    puzzles_24 = generate_game24_puzzles(args.n_24_cal + args.n_24_test, args.seed)
    g24_cal = puzzles_24[: args.n_24_cal]
    g24_test = puzzles_24[args.n_24_cal :]
    cw_cal = MINI_CROSSWORDS[: args.n_cw_cal]
    cw_test = MINI_CROSSWORDS[args.n_cw_cal : args.n_cw_cal + args.n_cw_test]

    ledger = Ledger(out_dir / "ledger_v2.jsonl")

    # 128 GB Spark holds BOTH Qwen3-8B (16 GB) and Mistral-7B (14 GB) simultaneously (~30 GB total)!
    print(f"\n=== [Phase 1] Loading Explorer ({args.explorer_model}) ===", flush=True)
    explorer = ExplorerLLM(args.explorer_model)

    g24_cal_shadow: list[dict] = []
    g24_test_shadow: list[dict] = []
    cw_cal_shadow: list[dict] = []
    cw_test_shadow: list[dict] = []

    print("[Phase 1a] Game of 24: Calibration Shadow U + Test A, U, B...", flush=True)
    run_game24_v2("U", g24_cal, explorer, None, 0.66, args.token_budget_24, ledger, args.c2_beam, g24_cal_shadow)
    res_24_A = run_game24_v2("A", g24_test, explorer, None, 0.66, args.token_budget_24, ledger, args.c2_beam)
    res_24_U = run_game24_v2("U", g24_test, explorer, None, 0.66, args.token_budget_24, ledger, args.c2_beam, g24_test_shadow)
    res_24_B = run_game24_v2("B", g24_test, explorer, None, 0.66, args.token_budget_24, ledger, args.c2_beam)
    print(f"  [G24] A={res_24_A['solve_rate']*100:.1f}% | U={res_24_U['solve_rate']*100:.1f}% ({res_24_U['total_tokens']} tok) | B={res_24_B['solve_rate']*100:.1f}% ({res_24_B['total_tokens']} tok)", flush=True)

    print("[Phase 1b] 5x5 Crosswords: Calibration Shadow U + Test A, U, B...", flush=True)
    run_crosswords_v2(cw_cal, explorer, None, "U", 0.66, args.token_budget_cw, ledger, cw_cal_shadow)
    res_cw_A = run_crosswords_v2(cw_test, explorer, None, "A", 0.66, args.token_budget_cw, ledger)
    res_cw_U = run_crosswords_v2(cw_test, explorer, None, "U", 0.66, args.token_budget_cw, ledger, cw_test_shadow)
    res_cw_B = run_crosswords_v2(cw_test, explorer, None, "B", 0.66, args.token_budget_cw, ledger)
    print(f"  [CW]  A={res_cw_A['mean_row_acc']*100:.1f}% | U={res_cw_U['mean_row_acc']*100:.1f}% | B={res_cw_B['mean_row_acc']*100:.1f}%", flush=True)

    # --- PHASE 2: Load Separate Cross-Family Typed Pruner (Mistral-7B), Fit State-Level Calibration ---
    print(f"\n=== [Phase 2] Loading Cross-Family Typed Pruner ({args.pruner_model}) ===", flush=True)
    pruner = CalibratedTypedPrunerV2(args.pruner_model, fewshot=True)

    cal_all = g24_cal_shadow + cw_cal_shadow
    cal_logits = pruner.raw_logits_batch([it["state_str"] for it in cal_all])
    cal_viable = [it["oracle_viable"] for it in cal_all]
    cal_params = pruner.fit_calibration(cal_logits, cal_viable)
    print(f"[Calibration v2] Fitted on {len(cal_all)} oracle branches: {cal_params}", flush=True)

    cal_scores = pruner.predict_batch([it["state_str"] for it in cal_all])
    cal_pk = [s[1] for s in cal_scores]
    cal_dead = np.array([not v for v in cal_viable], dtype=bool)
    kill_thresh_c1 = choose_kill_threshold(np.array(cal_pk), cal_dead, max_false_kill=0.15)
    state_cal = calibrate_state_fatal_threshold(cal_all, cal_pk, max_f_fatal=0.15, k_floor=args.c2_beam)
    tau_fatal_c2 = state_cal["tau_fatal_with_floor"]
    print(f"[Thresholds] v1 branch th={kill_thresh_c1} | v2 state-level cal={state_cal}", flush=True)

    # Score all test shadow items
    test_24_scores_list = pruner.predict_batch([it["state_str"] for it in g24_test_shadow])
    test_scores_24 = {it["state_str"]: sc for it, sc in zip(g24_test_shadow, test_24_scores_list)}
    test_cw_scores_list = pruner.predict_batch([it["state_str"] for it in cw_test_shadow])
    test_scores_cw = {it["state_str"]: sc for it, sc in zip(cw_test_shadow, test_cw_scores_list)}

    shadow_24 = summarize_shadow_v2(g24_test_shadow, test_scores_24, 0.66, kill_thresh_c1, tau_fatal_c2, args.c2_beam)
    shadow_cw = summarize_shadow_v2(cw_test_shadow, test_scores_cw, 0.66, kill_thresh_c1, tau_fatal_c2, k_floor=1)

    # --- PHASE 3: Enforced Runs for C1 (v1 control), C2 (State-Level Floor), C3 (Adaptive Calibrated Beam) ---
    print("\n=== [Phase 3] Running Enforced Conditions C1 (v1 control), C2 (State Floor), C3 (Adaptive Beam) ===", flush=True)
    res_24_C1 = run_game24_v2("C1", g24_test, explorer, pruner, kill_thresh_c1, args.token_budget_24, ledger, args.c2_beam)
    res_24_C2 = run_game24_v2("C2", g24_test, explorer, pruner, tau_fatal_c2, args.token_budget_24, ledger, args.c2_beam)
    res_24_C3 = run_game24_v2("C3", g24_test, explorer, pruner, tau_fatal_c2, args.token_budget_24, ledger, args.c2_beam)

    res_cw_C1 = run_crosswords_v2(cw_test, explorer, pruner, "C1", kill_thresh_c1, args.token_budget_cw, ledger)
    res_cw_C2 = run_crosswords_v2(cw_test, explorer, pruner, "C2", tau_fatal_c2, args.token_budget_cw, ledger)
    res_cw_C3 = run_crosswords_v2(cw_test, explorer, pruner, "C3", tau_fatal_c2, args.token_budget_cw, ledger)

    explorer.close()
    pruner.close()
    ledger.close()

    # Evaluate pre-registered v2 verdicts on C2 (primary) and C3 (secondary)
    def eval_hypotheses(res_c: dict[str, Any], shadow_key: str) -> dict[str, Any]:
        h1_red = 100.0 * (1.0 - res_c["tokens_per_puzzle"] / max(1.0, res_24_U["tokens_per_puzzle"]))
        h2_drop = 100.0 * (res_24_U["solve_rate"] - res_c["solve_rate"])
        f_fat = shadow_24[shadow_key]["fatal_kill_rate_state_f_fatal"]
        ece_p = shadow_24[shadow_key]["calibration_error_ece"]
        ece_sj = shadow_24["self_judge"]["calibration_error_ece"]
        return {
            "H1_token_reduction_pct_vs_U": round(h1_red, 2),
            "H1_verdict": "PASS" if h1_red >= 35.0 else "FAIL_OR_INCONCLUSIVE",
            "H2_solve_rate_drop_pts_vs_U": round(h2_drop, 2),
            "H2_state_f_fatal": f_fat,
            "H2_verdict": "PASS" if (h2_drop <= 2.0 and f_fat <= 0.25) else "KILLED",
            "H3_pruner_ece": ece_p,
            "H3_self_judge_ece": ece_sj,
            "H3_verdict": "PASS" if (ece_p < 0.10 and ece_p < ece_sj) else "FAIL_OR_INCONCLUSIVE",
        }

    report = {
        "preregistration_v2_sha256": prereg_sha,
        "calibration_fit": cal_params,
        "state_level_calibration": state_cal,
        "frozen_kill_threshold_C1_v1": kill_thresh_c1,
        "frozen_tau_fatal_C2_v2": tau_fatal_c2,
        "table_8_1_shadow_runs": {"game24": shadow_24, "mini_crosswords": shadow_cw},
        "table_8_2_scored_runs": {
            "game24": {"A": res_24_A, "U": res_24_U, "B": res_24_B, "C1_v1": res_24_C1, "C2_state_floor": res_24_C2, "C3_adaptive_beam": res_24_C3},
            "mini_crosswords": {"A": res_cw_A, "U": res_cw_U, "B": res_cw_B, "C1_v1": res_cw_C1, "C2_state_floor": res_cw_C2, "C3_adaptive_beam": res_cw_C3},
        },
        "table_8_3_hypotheses": {
            "C1_v1_control": eval_hypotheses(res_24_C1, "c1_fixed_branch_v1"),
            "C2_state_fatal_floor": eval_hypotheses(res_24_C2, "c2_state_fatal_floor"),
            "C3_adaptive_beam": eval_hypotheses(res_24_C3, "c2_state_fatal_floor"),
        },
        "ledger_entries": len(ledger.entries),
    }

    out_path = out_dir / "pillar3_pie_v2_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== Pillar 3A v2 (PIE State-Level Fatal-Kill Calibration) Summary ===", flush=True)
    print(json.dumps(report["table_8_1_shadow_runs"], indent=2))
    print(json.dumps(report["table_8_2_scored_runs"], indent=2))
    print(json.dumps(report["table_8_3_hypotheses"], indent=2))
    print(f"[Saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
