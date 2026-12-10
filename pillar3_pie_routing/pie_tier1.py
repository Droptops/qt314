#!/usr/bin/env python3
"""Pillar 3A: PIE (Prune, Route, Explore) — Tier 1 Exact-Oracle Harness (Doc 2).

Implements Manny's pre-registered Tier 1 protocol on local open weights:
  - Task 1: Game of 24 (BFS breadth=5, exact rational-arithmetic reachability oracle)
  - Task 2: 5x5 Mini Crosswords (DFS search, exact ground-truth grid oracle)
  - Pre-registration commitment (preregistration.json + SHA-256 frozen before scored runs)
  - DICE-hardened append-only JSONL ledger (state_sha256, question_id, polarity, request_id)
  - Conditions:
      A: Explorer direct (no search harness)
      U: Unpruned search + Shadow Mode logging ALL pruners against exact oracle
         (measures k, branch-level f, state-level fatal f_fatal, earliest-ancestor T, ECE, S)
      B: Explorer + Self-Judge enforced
      C: Explorer + Cross-Family Calibrated Pruner (temperature-scaled 3-way logit classifier)
         + Authority Router (EXECUTE / ADVISE / DEFER / STOP)
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import math
import random
import re
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PIE Tier 1 Exact-Oracle Harness (Game of 24 + 5x5 Crosswords)")
    p.add_argument("--explorer-model", type=str, default="Qwen/Qwen3-8B")
    p.add_argument("--pruner-model", type=str, default="mistralai/Mistral-7B-Instruct-v0.2")
    p.add_argument("--output-dir", type=str, default="/home/droptops/qt314/results/pillar3_pie")
    p.add_argument("--n-24-cal", type=int, default=20)
    p.add_argument("--n-24-test", type=int, default=30)
    p.add_argument("--n-cw-cal", type=int, default=6)
    p.add_argument("--n-cw-test", type=int, default=12)
    p.add_argument("--token-budget-24", type=int, default=1200)
    p.add_argument("--token-budget-cw", type=int, default=1800)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Exact Game of 24 Rational Oracle
# ---------------------------------------------------------------------------


def can_reach_24(nums: list[Fraction]) -> bool:
    """Exact recursive solver checking whether 24 is reachable from `nums` using +,-,*,/."""
    n = len(nums)
    if n == 0:
        return False
    if n == 1:
        return nums[0] == Fraction(24, 1)
    # Deduplicate unordered pairs for speed
    for i in range(n):
        for j in range(i + 1, n):
            a, b = nums[i], nums[j]
            rest = [nums[k] for k in range(n) if k != i and k != j]
            cands = [a + b, a - b, b - a, a * b]
            if b != 0:
                cands.append(a / b)
            if a != 0:
                cands.append(b / a)
            for c in cands:
                if can_reach_24(rest + [c]):
                    return True
    return False


def generate_game24_puzzles(total: int, seed: int) -> list[list[int]]:
    """Deterministic collection of non-trivial solvable 4-number Game of 24 puzzles (1..13)."""
    rng = random.Random(seed)
    seen: set[tuple[int, ...]] = set()
    puzzles: list[list[int]] = []
    # Prioritize medium-hard puzzles (avoiding trivial all-sum=24 or 1,2,3,4)
    while len(puzzles) < total:
        nums = sorted(rng.randint(1, 13) for _ in range(4))
        key = tuple(nums)
        if key in seen or sum(nums) == 24:
            continue
        if can_reach_24([Fraction(x, 1) for x in nums]):
            seen.add(key)
            puzzles.append(nums)
    return puzzles


def apply_24_step(nums: list[Fraction], line: str) -> list[Fraction] | None:
    """Parse one equation like '8 - 2 = 6' and return updated remaining numbers if legal."""
    m = re.search(r"(\d+(?:/\d+)?)\s*([+\-*/x×])\s*(\d+(?:/\d+)?)\s*=\s*(-?\d+(?:/\d+)?)", line)
    if not m:
        return None
    try:
        a = Fraction(m.group(1))
        op = m.group(2)
        b = Fraction(m.group(3))
        res = Fraction(m.group(4))
    except (ValueError, ZeroDivisionError):
        return None
    # Verify numbers exist in multiset
    rem = list(nums)
    if a in rem:
        rem.remove(a)
    else:
        return None
    if b in rem:
        rem.remove(b)
    else:
        return None
    if op == "+":
        expected = a + b
    elif op == "-":
        expected = a - b
    elif op in ("*", "x", "×"):
        expected = a * b
    elif op == "/":
        if b == 0:
            return None
        expected = a / b
    else:
        return None
    if expected != res:
        return None
    rem.append(res)
    return rem


def check_direct_24_answer(orig_nums: list[int], text: str) -> bool:
    """Verify if a direct expression uses the exact 4 numbers and evaluates to 24."""
    exprs = re.findall(r"[0-9\+\-\*/\(\)\s]+", text)
    target_multiset = sorted(orig_nums)
    for raw in reversed(exprs):
        cleaned = raw.strip()
        if not cleaned or len(cleaned) < 5:
            continue
        used = [int(x) for x in re.findall(r"\d+", cleaned)]
        if sorted(used) != target_multiset:
            continue
        if not re.fullmatch(r"[0-9\+\-\*/\(\)\s]+", cleaned):
            continue
        try:
            val = eval(cleaned, {"__builtins__": {}}, {})
            if abs(float(val) - 24.0) < 1e-6:
                return True
        except Exception:
            continue
    return False


# ---------------------------------------------------------------------------
# Exact 5x5 Mini Crosswords Benchmark (Valid English 5x5 Word Squares + Clues)
# ---------------------------------------------------------------------------

MINI_CROSSWORDS: list[dict[str, Any]] = [
    {
        "id": "cw_01",
        "grid": ["HEART", "EMBER", "ABUSE", "RESIN", "TREND"],
        "h_clues": ["Organ that pumps blood", "Glowing piece of coal", "Misuse or mistreatment", "Sticky tree substance", "General direction of change"],
        "v_clues": ["Organ that pumps blood", "Glowing piece of coal", "Misuse or mistreatment", "Sticky tree substance", "General direction of change"],
    },
    {
        "id": "cw_02",
        "grid": ["SATOR", "AREPO", "TENET", "OPERA", "ROTAS"],
        "h_clues": ["Latin sower", "Ancient square proper name", "Core belief or principle", "Sung dramatic work", "Latin wheels"],
        "v_clues": ["Latin sower", "Ancient square proper name", "Core belief or principle", "Sung dramatic work", "Latin wheels"],
    },
    {
        "id": "cw_03",
        "grid": ["CLASS", "LIGHT", "AGREE", "SHEER", "STERN"],
        "h_clues": ["Group of students", "Opposite of dark", "Share the same opinion", "Pure or transparent", "Strict or rear of a ship"],
        "v_clues": ["Group of students", "Opposite of dark", "Share the same opinion", "Pure or transparent", "Strict or rear of a ship"],
    },
    {
        "id": "cw_04",
        "grid": ["CHASE", "HAVEN", "AVERT", "SERVE", "ENTER"],
        "h_clues": ["Pursue quickly", "Safe harbor or refuge", "Turn away or prevent", "Deliver food or assist", "Walk inside"],
        "v_clues": ["Pursue quickly", "Safe harbor or refuge", "Turn away or prevent", "Deliver food or assist", "Walk inside"],
    },
    {
        "id": "cw_05",
        "grid": ["SCENT", "CANOE", "ENTER", "NOELS", "TERSE"],
        "h_clues": ["Pleasant smell or fragrance", "Narrow paddled boat", "Go inside a room", "Christmas carols", "Brief and concise in speech"],
        "v_clues": ["Pleasant smell or fragrance", "Narrow paddled boat", "Go inside a room", "Christmas carols", "Brief and concise in speech"],
    },
    {
        "id": "cw_06",
        "grid": ["TIGER", "IMAGE", "GAMES", "EGEST", "RESTS"],
        "h_clues": ["Striped jungle big cat", "Picture or likeness", "Sports or board pastimes", "Expel undigested matter", "Takes a quiet break"],
        "v_clues": ["Striped jungle big cat", "Picture or likeness", "Sports or board pastimes", "Expel undigested matter", "Takes a quiet break"],
    },
    {
        "id": "cw_07",
        "grid": ["WATER", "ALIVE", "TIDES", "EVENT", "RESTS"],
        "h_clues": ["H2O liquid", "Living and breathing", "Ocean rise and fall", "Happening or occasion", "Takes a break"],
        "v_clues": ["H2O liquid", "Living and breathing", "Ocean rise and fall", "Happening or occasion", "Takes a break"],
    },
    {
        "id": "cw_08",
        "grid": ["LASER", "AWARE", "SALES", "ERECT", "RESTS"],
        "h_clues": ["Focused coherent light beam", "Conscious and alert", "Retail transactions", "Build upright", "Takes a quiet break"],
        "v_clues": ["Focused coherent light beam", "Conscious and alert", "Retail transactions", "Build upright", "Takes a quiet break"],
    },
    {
        "id": "cw_09",
        "grid": ["PHASE", "HAVEN", "AVERT", "SERVE", "ENTER"],
        "h_clues": ["Stage in a cycle", "Safe harbor or refuge", "Turn away or prevent", "Bring food or assist", "Step inside"],
        "v_clues": ["Stage in a cycle", "Safe harbor or refuge", "Turn away or prevent", "Bring food or assist", "Step inside"],
    },
    {
        "id": "cw_10",
        "grid": ["TOAST", "ORDER", "ADORE", "SERFS", "TRESS"],
        "h_clues": ["Browned bread or celebratory drink", "Arrangement or command", "Love deeply", "Medieval feudal laborers", "Long lock of hair"],
        "v_clues": ["Browned bread or celebratory drink", "Arrangement or command", "Love deeply", "Medieval feudal laborers", "Long lock of hair"],
    },
    {
        "id": "cw_11",
        "grid": ["ROAST", "ORDER", "ADORE", "SERFS", "TRESS"],
        "h_clues": ["Cook meat in an oven", "Sequence or command", "Cherish deeply", "Medieval bonded laborers", "Long lock of hair"],
        "v_clues": ["Cook meat in an oven", "Sequence or command", "Cherish deeply", "Medieval bonded laborers", "Long lock of hair"],
    },
    {
        "id": "cw_12",
        "grid": ["SMART", "METER", "ATONE", "RENTS", "TRESS"],
        "h_clues": ["Clever and quick-witted", "Metric unit of length", "Make up for a wrong", "Leases an apartment", "Lock of hair"],
        "v_clues": ["Clever and quick-witted", "Metric unit of length", "Make up for a wrong", "Leases an apartment", "Lock of hair"],
    },
    {
        "id": "cw_13",
        "grid": ["BEARD", "ENTER", "ATONE", "RENTS", "DRESS"],
        "h_clues": ["Facial hair on chin", "Walk inside", "Make amends", "Monthly housing payments", "One-piece garment"],
        "v_clues": ["Facial hair on chin", "Walk inside", "Make amends", "Monthly housing payments", "One-piece garment"],
    },
    {
        "id": "cw_14",
        "grid": ["BEAST", "EAGER", "AGATE", "SETTS", "TRESS"],
        "h_clues": ["Large wild animal", "Keen and enthusiastic", "Banded semiprecious stone", "Granite paving stones or badger dens", "Long lock of hair"],
        "v_clues": ["Large wild animal", "Keen and enthusiastic", "Banded semiprecious stone", "Granite paving stones or badger dens", "Long lock of hair"],
    },
    {
        "id": "cw_15",
        "grid": ["CARDS", "AWARE", "RAVEN", "DREAD", "SENDS"],
        "h_clues": ["Playing deck items", "Knowledgeable and alert", "Large black bird", "Deep fear or apprehension", "Dispatches in the mail"],
        "v_clues": ["Playing deck items", "Knowledgeable and alert", "Large black bird", "Deep fear or apprehension", "Dispatches in the mail"],
    },
    {
        "id": "cw_16",
        "grid": ["GLASS", "LIGHT", "AGREE", "SHEER", "STERN"],
        "h_clues": ["Transparent window material", "Visible illumination", "Hold the same view", "Utter or see-through", "Strict or rear of a ship"],
        "v_clues": ["Transparent window material", "Visible illumination", "Hold the same view", "Utter or see-through", "Strict or rear of a ship"],
    },
    {
        "id": "cw_17",
        "grid": ["CHART", "HATER", "ATONE", "RENTS", "TRESS"],
        "h_clues": ["Data diagram or sea map", "Harsh detractor", "Make amends", "Pays to occupy a flat", "Lock of hair"],
        "v_clues": ["Data diagram or sea map", "Harsh detractor", "Make amends", "Pays to occupy a flat", "Lock of hair"],
    },
    {
        "id": "cw_18",
        "grid": ["PARTS", "AWARE", "RAVEN", "TREAD", "SENDS"],
        "h_clues": ["Components or roles", "Mindful and alert", "Black corvid bird", "Walk upon or tire groove", "Transmits or mails"],
        "v_clues": ["Components or roles", "Mindful and alert", "Black corvid bird", "Walk upon or tire groove", "Transmits or mails"],
    },
]

# Verify 100% of 5x5 grids are exact symmetric word squares
for _cw in MINI_CROSSWORDS:
    _g = _cw["grid"]
    assert len(_g) == 5 and all(len(r) == 5 for r in _g), f"Bad shape in {_cw['id']}"
    for _r in range(5):
        for _c in range(5):
            assert _g[_r][_c] == _g[_c][_r], f"Asymmetry in {_cw['id']} at ({_r},{_c})"


# ---------------------------------------------------------------------------
# DICE-Hardened Append-Only Ledger & Authority Router
# ---------------------------------------------------------------------------


class Ledger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.entries: list[dict[str, Any]] = []
        self._fp = path.open("w", encoding="utf-8")

    def record(
        self,
        condition: str,
        task: str,
        puzzle_id: str,
        branch_id: str,
        parent_id: str | None,
        state_str: str,
        question_id: str,
        polarity: str,
        pruner_name: str,
        answer: str,
        p_kill: float,
        p_keep: float,
        posture: str,
        oracle_viable: bool,
        tokens_spent: int,
        outcome: str,
    ) -> dict[str, Any]:
        state_hash = hashlib.sha256(state_str.encode("utf-8")).hexdigest()[:16]
        req_id = hashlib.sha256(f"{puzzle_id}:{branch_id}:{question_id}:{state_hash}".encode()).hexdigest()[:16]
        rec = {
            "condition": condition,
            "task": task,
            "puzzle_id": puzzle_id,
            "branch_id": branch_id,
            "parent_id": parent_id,
            "state_sha256": state_hash,
            "question_id": question_id,
            "polarity": polarity,
            "request_bound_id": req_id,
            "pruner": pruner_name,
            "answer": answer,
            "p_kill": round(float(p_kill), 4),
            "p_keep": round(float(p_keep), 4),
            "posture": posture,
            "oracle_viable": bool(oracle_viable),
            "tokens_spent": int(tokens_spent),
            "outcome": outcome,
        }
        self.entries.append(rec)
        self._fp.write(json.dumps(rec) + "\n")
        return rec

    def close(self) -> None:
        self._fp.flush()
        self._fp.close()


def route_authority(answer: str, p_kill: float, p_keep: float, kill_thresh: float, has_side_effects: bool = False) -> str:
    """Doc 2 Section 3.2: Separate judgment (Prune) from authority (Route)."""
    if answer == "kill" and p_kill >= kill_thresh:
        return "STOP"
    if has_side_effects and p_keep < 0.85:
        return "DEFER"
    if answer == "unsure":
        return "ADVISE"
    return "EXECUTE"


# ---------------------------------------------------------------------------
# Local HF Model Wrappers (Explorer + Separate Typed-Logit Pruner)
# ---------------------------------------------------------------------------


class ExplorerLLM:
    def __init__(self, model_id: str) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16
        ).to("cuda").eval()

    @torch.inference_mode()
    def generate(self, prompt: str, max_new_tokens: int = 96, temperature: float = 0.4) -> tuple[str, int]:
        msgs = [{"role": "user", "content": prompt}]
        try:
            txt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            txt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = self.tok([txt], return_tensors="pt").to(self.model.device)
        out = self.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0),
            temperature=temperature if temperature > 0 else None,
            top_p=0.95 if temperature > 0 else None,
            pad_token_id=self.tok.pad_token_id,
        )
        gen_ids = out[0, enc["input_ids"].shape[1] :]
        return self.tok.decode(gen_ids, skip_special_tokens=True).strip(), int(gen_ids.numel())

    @torch.inference_mode()
    def self_judge_branch(self, state_prompt: str) -> tuple[str, float, float, int]:
        """Tree-of-Thoughts 3-vote self-judge (batched num_return_sequences=3 for 3x speed)."""
        p = (
            f"{state_prompt}\nEvaluate whether this branch can still reach the solution. "
            "Answer with ONE word only: sure, maybe, or impossible."
        )
        msgs = [{"role": "user", "content": p}]
        try:
            txt_in = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            txt_in = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = self.tok([txt_in], return_tensors="pt").to(self.model.device)
        out = self.model.generate(
            **enc,
            max_new_tokens=8,
            do_sample=True,
            temperature=0.7,
            top_p=0.95,
            num_return_sequences=3,
            pad_token_id=self.tok.pad_token_id,
        )
        in_len = enc["input_ids"].shape[1]
        votes = []
        tot_tok = 0
        for row in out:
            gen_ids = row[in_len:]
            tot_tok += int((gen_ids != self.tok.pad_token_id).sum().item())
            low = self.tok.decode(gen_ids, skip_special_tokens=True).lower()
            if "impossible" in low:
                votes.append("kill")
            elif "sure" in low:
                votes.append("keep")
            else:
                votes.append("unsure")
        p_kill = votes.count("kill") / 3.0
        p_keep = votes.count("keep") / 3.0
        ans = "kill" if p_kill >= 0.5 else ("keep" if p_keep >= 0.5 else "unsure")
        return ans, p_kill, p_keep, max(3, tot_tok)

    def close(self) -> None:
        del self.model
        del self.tok
        gc.collect()
        torch.cuda.empty_cache()


class CalibratedTypedPruner:
    """Non-generative 3-way typed decision pruner (keep / unsure / kill) read directly from label logits.

    Writes ZERO tokens (1 forward pass only!) and supports Platt/temperature calibration on the
    calibration split before freezing thresholds for scored test runs.
    """

    def __init__(self, model_id: str) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16
        ).to("cuda").eval()
        # Single-token IDs for A=keep, B=unsure, C=kill
        self.id_keep = self.tok.encode("A", add_special_tokens=False)[-1]
        self.id_unsure = self.tok.encode("B", add_special_tokens=False)[-1]
        self.id_kill = self.tok.encode("C", add_special_tokens=False)[-1]
        self.temperature = 1.0
        self.bias = 0.0  # Platt scalar bias on (kill_logit - keep_logit)

    @torch.inference_mode()
    def raw_logits(self, state_prompt: str) -> torch.Tensor:
        prompt = (
            "You are a calibrated branch pruner. Judge if the partial state below can still reach a valid solution.\n"
            "Choices:\nA: keep (viable)\nB: unsure\nC: kill (dead end)\n\n"
            f"{state_prompt}\nAnswer with a single letter (A, B, or C): "
        )
        enc = self.tok(prompt, return_tensors="pt", truncation=True, max_length=768).to(self.model.device)
        logits = self.model(**enc).logits[0, -1, [self.id_keep, self.id_unsure, self.id_kill]].float().cpu()
        return logits

    def predict(self, state_prompt: str) -> tuple[str, float, float, torch.Tensor]:
        raw = self.raw_logits(state_prompt)
        # Platt-calibrated P(dead | branch) from kill - keep logit margin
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
        return ans, p_kill, p_keep, raw

    def fit_calibration(self, raw_logits_list: list[torch.Tensor], oracle_viable: list[bool]) -> dict[str, float]:
        """Platt / temperature scaling of (kill - keep) logit margin against exact oracle dead-end labels."""
        X = torch.stack(raw_logits_list)
        margins = X[:, 2] - X[:, 0]
        y_dead = torch.tensor([0.0 if v else 1.0 for v in oracle_viable], dtype=torch.float32)
        log_t = torch.zeros((), requires_grad=True)
        bias = torch.zeros((), requires_grad=True)
        opt = torch.optim.LBFGS([log_t, bias], lr=0.2, max_iter=60)

        def closure():
            opt.zero_grad()
            z = margins / log_t.exp().clamp(0.1, 10.0) + bias
            loss = F.binary_cross_entropy_with_logits(z, y_dead) + 0.005 * (bias.pow(2) + log_t.pow(2))
            loss.backward()
            return loss

        opt.step(closure)
        self.temperature = float(log_t.exp().clamp(0.1, 10.0).item())
        self.bias = float(bias.item())
        return {"temperature": round(self.temperature, 4), "bias": round(self.bias, 4)}

    def close(self) -> None:
        del self.model
        del self.tok
        gc.collect()
        torch.cuda.empty_cache()


def binary_ece(p_kill: np.ndarray, is_dead: np.ndarray, n_bins: int = 10) -> float:
    if len(p_kill) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (p_kill >= lo) & (p_kill <= hi if i == n_bins - 1 else p_kill < hi)
        if m.any():
            ece += (m.sum() / len(p_kill)) * abs(float(is_dead[m].mean()) - float(p_kill[m].mean()))
    return float(ece)


def choose_kill_threshold(p_kills: np.ndarray, is_dead: np.ndarray, max_false_kill: float = 0.15) -> float:
    """Freeze kill threshold on calibration split to control false-kill rate f <= max_false_kill."""
    best_th = 0.85
    for th in np.linspace(0.40, 0.95, 23):
        killed = p_kills >= th
        if killed.sum() < 5:
            continue
        fk = float((~is_dead[killed]).mean())
        if fk <= max_false_kill:
            best_th = float(th)
            break
    return round(best_th, 3)


# ---------------------------------------------------------------------------
# Game of 24 Search Runner (Direct A, Shadow U, Self-Judge B, Pruned C)
# ---------------------------------------------------------------------------


def propose_24_children(explorer: ExplorerLLM, nums: list[Fraction]) -> tuple[list[list[Fraction]], int]:
    s = ", ".join(str(x) for x in nums)
    prompt = (
        f"Game of 24: Remaining numbers are [{s}]. "
        "Propose up to 5 distinct single arithmetic operations combining two numbers (one per line, format: a + b = c). "
        "No explanations."
    )
    txt, ntok = explorer.generate(prompt, max_new_tokens=90, temperature=0.5)
    children: list[list[Fraction]] = []
    seen = set()
    for line in txt.splitlines():
        nxt = apply_24_step(nums, line)
        if nxt is not None:
            key = tuple(sorted(nxt))
            if key not in seen:
                seen.add(key)
                children.append(nxt)
    return children[:5], ntok


def run_game24_condition(
    condition: str,
    puzzles: list[list[int]],
    explorer: ExplorerLLM,
    pruner_scores_lookup: dict[str, tuple[str, float, float]] | None,
    kill_thresh: float,
    budget: int,
    ledger: Ledger,
    shadow_collect: list[dict] | None = None,
) -> dict[str, Any]:
    solved = 0
    total_tokens = 0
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

        # Breadth-first search (breadth=5, 3 steps: 4 -> 3 -> 2 -> 1 numbers)
        frontier: list[tuple[str, list[Fraction]]] = [("root", [Fraction(x, 1) for x in puz])]
        puz_tokens = 0
        puz_solved = False

        for depth in range(3):
            if puz_tokens >= budget or not frontier or puz_solved:
                break
            next_candidates: list[tuple[str, str, list[Fraction], float, bool, int]] = []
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
                    if condition == "U":
                        # Shadow mode: record self-judge & store state for cross-family pruner scoring
                        sj_ans, sj_pk, sj_pkeep, sj_tok = explorer.self_judge_branch(state_str)
                        # Note: in Condition U (unpruned), self-judge tokens are logged as shadow, NOT charged to U
                        ledger.record(
                            condition="U", task="game24", puzzle_id=pid, branch_id=bid, parent_id=parent_id,
                            state_str=state_str, question_id="g24_viable_v1", polarity="kill_is_dead",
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
                        next_candidates.append((bid, state_str, ch, 1.0, viable, prop_tok))
                    elif condition == "B":
                        sj_ans, sj_pk, sj_pkeep, sj_tok = explorer.self_judge_branch(state_str)
                        puz_tokens += sj_tok
                        posture = route_authority(sj_ans, sj_pk, sj_pkeep, kill_thresh)
                        ledger.record(
                            condition="B", task="game24", puzzle_id=pid, branch_id=bid, parent_id=parent_id,
                            state_str=state_str, question_id="g24_viable_v1", polarity="kill_is_dead",
                            pruner_name="self_judge", answer=sj_ans, p_kill=sj_pk, p_keep=sj_pkeep,
                            posture=posture, oracle_viable=viable, tokens_spent=prop_tok + sj_tok, outcome="enforced",
                        )
                        if posture != "STOP":
                            next_candidates.append((bid, state_str, ch, sj_pkeep, viable, prop_tok + sj_tok))
                    elif condition == "C":
                        assert pruner_scores_lookup is not None
                        ans, pk, pkeep = pruner_scores_lookup.get(state_str, ("unsure", 0.33, 0.33))
                        posture = route_authority(ans, pk, pkeep, kill_thresh)
                        ledger.record(
                            condition="C", task="game24", puzzle_id=pid, branch_id=bid, parent_id=parent_id,
                            state_str=state_str, question_id="g24_viable_v1", polarity="kill_is_dead",
                            pruner_name="calibrated_mistral_pruner", answer=ans, p_kill=pk, p_keep=pkeep,
                            posture=posture, oracle_viable=viable, tokens_spent=prop_tok, outcome="enforced",
                        )
                        if posture != "STOP":
                            next_candidates.append((bid, state_str, ch, pkeep, viable, prop_tok))

            # Keep top 5 surviving candidates by keep score
            next_candidates.sort(key=lambda t: t[3], reverse=True)
            frontier = [(t[0], t[2]) for t in next_candidates[:5]]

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
        "wall_s_per_puzzle": round(wall_s / max(1, len(puzzles)), 2),
    }


# ---------------------------------------------------------------------------
# 5x5 Mini Crosswords Exact-Oracle Search Runner
# ---------------------------------------------------------------------------


def run_crossword_shadow_and_enforced(
    puzzles: list[dict],
    explorer: ExplorerLLM,
    pruner_scores_lookup: dict[str, tuple[str, float, float]] | None,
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

        # Row-by-row tree search with candidate pruning per row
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

            scored = []
            for ci, word in enumerate(cands):
                viable = word == target[row_idx]
                bid = f"r{row_idx}_c{ci}"
                state_str = (
                    f"5x5 Crossword Row {row_idx+1}: clue='{h_clues[row_idx]}', "
                    f"prefix='{prefix_constraint}', candidate='{word}', prior_rows={filled}"
                )
                if condition == "U":
                    sj_ans, sj_pk, sj_pkeep, sj_tok = explorer.self_judge_branch(state_str)
                    ledger.record(
                        condition="U", task="crosswords", puzzle_id=pid, branch_id=bid, parent_id=f"r{row_idx-1}" if row_idx else "root",
                        state_str=state_str, question_id="cw_row_viable_v1", polarity="kill_is_dead",
                        pruner_name="self_judge_shadow", answer=sj_ans, p_kill=sj_pk, p_keep=sj_pkeep,
                        posture="EXECUTE", oracle_viable=viable, tokens_spent=prop_tok, outcome="shadow",
                    )
                    if shadow_collect is not None:
                        shadow_collect.append({
                            "puzzle_id": pid, "branch_id": bid, "depth": row_idx,
                            "state_str": state_str, "oracle_viable": viable,
                            "sj_ans": sj_ans, "sj_p_kill": sj_pk, "sj_p_keep": sj_pkeep, "sj_tok": sj_tok,
                            "prop_tok": prop_tok,
                        })
                    scored.append((word, 1.0))
                elif condition == "B":
                    sj_ans, sj_pk, sj_pkeep, sj_tok = explorer.self_judge_branch(state_str)
                    puz_tokens += sj_tok
                    posture = route_authority(sj_ans, sj_pk, sj_pkeep, kill_thresh)
                    ledger.record(
                        condition="B", task="crosswords", puzzle_id=pid, branch_id=bid, parent_id=f"r{row_idx-1}" if row_idx else "root",
                        state_str=state_str, question_id="cw_row_viable_v1", polarity="kill_is_dead",
                        pruner_name="self_judge", answer=sj_ans, p_kill=sj_pk, p_keep=sj_pkeep,
                        posture=posture, oracle_viable=viable, tokens_spent=prop_tok + sj_tok, outcome="enforced",
                    )
                    if posture != "STOP":
                        scored.append((word, sj_pkeep))
                elif condition == "C":
                    assert pruner_scores_lookup is not None
                    ans, pk, pkeep = pruner_scores_lookup.get(state_str, ("unsure", 0.33, 0.33))
                    posture = route_authority(ans, pk, pkeep, kill_thresh)
                    ledger.record(
                        condition="C", task="crosswords", puzzle_id=pid, branch_id=bid, parent_id=f"r{row_idx-1}" if row_idx else "root",
                        state_str=state_str, question_id="cw_row_viable_v1", polarity="kill_is_dead",
                        pruner_name="calibrated_mistral_pruner", answer=ans, p_kill=pk, p_keep=pkeep,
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


def summarize_shadow(
    shadow_items: list[dict],
    pruner_scores: dict[str, tuple[str, float, float]],
    kill_thresh_sj: float,
    kill_thresh_pruner: float,
) -> dict[str, dict[str, Any]]:
    """Compute Section 8.1 Shadow Metrics including recoverable vs fatal false kills & earliest-ancestor T."""
    out = {}
    for pname in ("self_judge", "calibrated_pruner"):
        p_kills = []
        is_dead = []
        kills = 0
        false_kills = 0
        by_puzzle_depth: dict[tuple[str, int], list[tuple[bool, bool]]] = {}
        subtree_toks = []

        for it in shadow_items:
            dead = not it["oracle_viable"]
            if pname == "self_judge":
                pk = it["sj_p_kill"]
                would_kill = pk >= kill_thresh_sj
            else:
                _, pk, _ = pruner_scores[it["state_str"]]
                would_kill = pk >= kill_thresh_pruner
            p_kills.append(pk)
            is_dead.append(dead)
            if would_kill:
                kills += 1
                if not dead:
                    false_kills += 1
                # Estimated subtree tokens removed (remaining depth * avg branch expansion tokens)
                rem_depth = max(1, 3 - it["depth"])
                subtree_toks.append(it["prop_tok"] * rem_depth)
            by_puzzle_depth.setdefault((it["puzzle_id"], it["depth"]), []).append((it["oracle_viable"], would_kill))

        # Fatal kill rate: states that HAD at least one viable branch, where ALL viable branches were killed!
        viable_states = 0
        fatal_states = 0
        for pairs in by_puzzle_depth.values():
            viables = [wk for v, wk in pairs if v]
            if viables:
                viable_states += 1
                if all(viables):
                    fatal_states += 1

        n = len(shadow_items)
        k_share = kills / max(1, n)
        f_branch = false_kills / max(1, kills)
        f_fatal = fatal_states / max(1, viable_states)
        T_mean = float(np.mean(subtree_toks)) if subtree_toks else 0.0
        ece = binary_ece(np.array(p_kills), np.array(is_dead, dtype=float))
        # Expected net saving S (in tokens, c_g = 1, c_d ~ 1 token equiv for typed pruner vs 24 tokens for 3-vote self-judge)
        c_d_tok = 24.0 if pname == "self_judge" else 1.0
        R_est = T_mean * 1.5
        S_tok = k_share * (T_mean - f_branch * R_est) - c_d_tok

        out[pname] = {
            "decisions": n,
            "would_be_kill_share_k": round(k_share, 4),
            "false_kill_rate_branch_f": round(f_branch, 4),
            "fatal_kill_rate_state_f_fatal": round(f_fatal, 4),
            "calibration_error_ece": round(ece, 4),
            "mean_subtree_tokens_T": round(T_mean, 1),
            "expected_saving_S_tokens": round(S_tok, 2),
        }
    return out


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Commit & hash pre-registration BEFORE any scored run (Doc 2 Section 7.9)
    prereg = {
        "protocol": "QT-3.14 PIE Tier 1 Exact-Oracle Protocol",
        "explorer_model": args.explorer_model,
        "pruner_model": args.pruner_model,
        "kill_criteria": {
            "H1_min_token_reduction_pct": 10.0,
            "H2_max_solve_rate_drop_pts": 2.0,
            "H3_pruner_ece_below": 0.10,
        },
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
    (out_dir / "preregistration.json").write_bytes(prereg_bytes)
    (out_dir / "preregistration.sha256").write_text(prereg_sha + "\n")
    print(f"[Pre-Reg] Frozen preregistration SHA-256: {prereg_sha}", flush=True)

    puzzles_24 = generate_game24_puzzles(args.n_24_cal + args.n_24_test, args.seed)
    g24_cal = puzzles_24[: args.n_24_cal]
    g24_test = puzzles_24[args.n_24_cal :]
    cw_cal = MINI_CROSSWORDS[: args.n_cw_cal]
    cw_test = MINI_CROSSWORDS[args.n_cw_cal : args.n_cw_cal + args.n_cw_test]

    ledger = Ledger(out_dir / "ledger.jsonl")

    # --- PHASE 1: Run Explorer (Qwen3-8B) for Direct A + Shadow U (cal + test) + Self-Judge B ---
    print(f"\n=== [Phase 1] Loading Explorer: {args.explorer_model} ===", flush=True)
    explorer = ExplorerLLM(args.explorer_model)

    g24_cal_shadow: list[dict] = []
    g24_test_shadow: list[dict] = []
    cw_cal_shadow: list[dict] = []
    cw_test_shadow: list[dict] = []

    print("[Phase 1a] Game of 24: Calibration Shadow U...", flush=True)
    run_game24_condition("U", g24_cal, explorer, None, 0.66, args.token_budget_24, ledger, g24_cal_shadow)
    print("[Phase 1b] Game of 24: Test Direct A, Shadow U, Self-Judge B...", flush=True)
    res_24_A = run_game24_condition("A", g24_test, explorer, None, 0.66, args.token_budget_24, ledger)
    res_24_U = run_game24_condition("U", g24_test, explorer, None, 0.66, args.token_budget_24, ledger, g24_test_shadow)
    res_24_B = run_game24_condition("B", g24_test, explorer, None, 0.66, args.token_budget_24, ledger)

    print("[Phase 1c] 5x5 Crosswords: Calibration Shadow U + Test A, U, B...", flush=True)
    run_crossword_shadow_and_enforced(cw_cal, explorer, None, "U", 0.66, args.token_budget_cw, ledger, cw_cal_shadow)
    res_cw_A = run_crossword_shadow_and_enforced(cw_test, explorer, None, "A", 0.66, args.token_budget_cw, ledger)
    res_cw_U = run_crossword_shadow_and_enforced(cw_test, explorer, None, "U", 0.66, args.token_budget_cw, ledger, cw_test_shadow)
    res_cw_B = run_crossword_shadow_and_enforced(cw_test, explorer, None, "B", 0.66, args.token_budget_cw, ledger)
    explorer.close()

    # --- PHASE 2: Load Separate Cross-Family Typed Pruner (Mistral-7B), Fit Calibration, Score Shadow ---
    print(f"\n=== [Phase 2] Loading Separate Typed Pruner: {args.pruner_model} ===", flush=True)
    pruner = CalibratedTypedPruner(args.pruner_model)

    cal_all = g24_cal_shadow + cw_cal_shadow
    cal_logits = [pruner.raw_logits(it["state_str"]) for it in cal_all]
    cal_viable = [it["oracle_viable"] for it in cal_all]
    cal_params = pruner.fit_calibration(cal_logits, cal_viable)
    print(f"[Calibration] Fitted temperature scaling on {len(cal_all)} oracle branches: {cal_params}", flush=True)

    # Freeze kill threshold on calibration split
    cal_pk = np.array([pruner.predict(it["state_str"])[1] for it in cal_all])
    cal_dead = np.array([not v for v in cal_viable], dtype=bool)
    kill_thresh_c = choose_kill_threshold(cal_pk, cal_dead, max_false_kill=0.15)
    print(f"[Threshold] Frozen calibrated kill_threshold = {kill_thresh_c}", flush=True)

    # Score all test shadow branches (plus cache scores for Condition C enforcement!)
    test_scores_24: dict[str, tuple[str, float, float]] = {}
    for it in g24_test_shadow:
        ans, pk, pkeep, _ = pruner.predict(it["state_str"])
        test_scores_24[it["state_str"]] = (ans, pk, pkeep)

    test_scores_cw: dict[str, tuple[str, float, float]] = {}
    for it in cw_test_shadow:
        ans, pk, pkeep, _ = pruner.predict(it["state_str"])
        test_scores_cw[it["state_str"]] = (ans, pk, pkeep)

    shadow_24 = summarize_shadow(g24_test_shadow, test_scores_24, 0.66, kill_thresh_c)
    shadow_cw = summarize_shadow(cw_test_shadow, test_scores_cw, 0.66, kill_thresh_c)

    # --- PHASE 3: Run Condition C (Explorer + Enforced Calibrated Pruner & Authority Router) ---
    # Keep both models lightweight? Re-load Explorer after closing Pruner (128 GB holds both easily,
    # or run Pruner live alongside Explorer — 8B+7B = ~30 GB total out of 114 GB!).
    print("\n=== [Phase 3] Loading Explorer alongside Calibrated Pruner for Enforced Condition C ===", flush=True)
    explorer = ExplorerLLM(args.explorer_model)

    class LiveLookup(dict):
        def get(self, key, default=None):
            if key not in self:
                ans, pk, pkeep, _ = pruner.predict(key)
                self[key] = (ans, pk, pkeep)
            return self[key]

    live_24 = LiveLookup(test_scores_24)
    live_cw = LiveLookup(test_scores_cw)
    res_24_C = run_game24_condition("C", g24_test, explorer, live_24, kill_thresh_c, args.token_budget_24, ledger)
    res_cw_C = run_crossword_shadow_and_enforced(cw_test, explorer, live_cw, "C", kill_thresh_c, args.token_budget_cw, ledger)

    explorer.close()
    pruner.close()
    ledger.close()

    # Evaluate pre-registered H1, H2, H3 verdicts
    h1_24_reduction = 100.0 * (1.0 - res_24_C["tokens_per_puzzle"] / max(1.0, res_24_U["tokens_per_puzzle"]))
    h2_24_drop = 100.0 * (res_24_U["solve_rate"] - res_24_C["solve_rate"])
    h3_ece_pruner = shadow_24["calibrated_pruner"]["calibration_error_ece"]
    h3_ece_sj = shadow_24["self_judge"]["calibration_error_ece"]

    report = {
        "preregistration_sha256": prereg_sha,
        "calibration_fit": cal_params,
        "frozen_kill_threshold_C": kill_thresh_c,
        "table_8_1_shadow_runs": {
            "game24": shadow_24,
            "mini_crosswords": shadow_cw,
        },
        "table_8_2_scored_runs": {
            "game24": {"A": res_24_A, "U": res_24_U, "B": res_24_B, "C": res_24_C},
            "mini_crosswords": {"A": res_cw_A, "U": res_cw_U, "B": res_cw_B, "C": res_cw_C},
        },
        "table_8_3_hypotheses": {
            "H1_token_reduction_pct_vs_U_game24": round(h1_24_reduction, 2),
            "H1_verdict": "PASS" if h1_24_reduction >= 10.0 else "FAIL_OR_INCONCLUSIVE",
            "H2_solve_rate_drop_pts_game24": round(h2_24_drop, 2),
            "H2_verdict": "PASS" if h2_24_drop <= 2.0 else "KILLED",
            "H3_pruner_ece": h3_ece_pruner,
            "H3_self_judge_ece": h3_ece_sj,
            "H3_verdict": "PASS" if (h3_ece_pruner < 0.10 and h3_ece_pruner < h3_ece_sj) else "FAIL_OR_INCONCLUSIVE",
        },
        "ledger_entries": len(ledger.entries),
    }

    out_path = out_dir / "pillar3_pie_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== Pillar 3A (PIE Tier 1) Summary ===")
    print(json.dumps(report["table_8_1_shadow_runs"], indent=2))
    print(json.dumps(report["table_8_2_scored_runs"], indent=2))
    print(json.dumps(report["table_8_3_hypotheses"], indent=2))
    print(f"[Saved] {out_path} and {out_dir / 'ledger.jsonl'}", flush=True)


if __name__ == "__main__":
    main()
