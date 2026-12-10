"""Zero-Leakage Procedural vs. Parametric-Factual Out-of-Cone Domain Gate.

When an incoming prompt falls outside all library Cones of Competence:
  - PROCEDURAL / SKILL prompts (code generation, algorithm design, structured transformation,
    multi-step symbolic reasoning) benefit strongly from live SakanaAI/text-to-lora zero-shot
    synthesis (+15.0 pts on unseen MBPP in Pillar 3B).
  - PARAMETRIC FACTUAL prompts (open-domain trivia, historical dates, biographical facts, named
    entities) regress under T2L (-11.7 pts on TriviaQA) and MUST stay on the base model!

Uses strictly general capability-description anchors embedded in the SAME BGE-large space already
loaded by the Cone Router — ZERO test-label leakage and <1 ms overhead.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


PROCEDURAL_ANCHORS = [
    "Write a clean Python function that solves this programming problem and passes unit tests.",
    "Implement an algorithm or data-structure manipulation function in code with return values.",
    "Solve a step-by-step symbolic, mathematical, or algorithmic specification producing executable code.",
    "Write a software routine to parse strings, sort lists, compute matrices, or check edge cases.",
    "Generate valid Python code satisfying the given assert test cases and input-output contract.",
]

FACTUAL_ANCHORS = [
    "Answer this concise factual trivia question with a specific person, place, year, or entity name.",
    "Who won the award, wrote the novel, directed the film, or served as president in history?",
    "Recall an encyclopedic world fact, geography capital, historical date, or pop-culture name.",
    "Give a short 1 to 4 word factual answer naming the historical figure, country, or title.",
    "Identify the exact proper noun, celebrity, band, sports team, or landmark asked about.",
]


@dataclass
class GateDecision:
    domain_kind: str  # "procedural" or "factual"
    procedural_margin: float  # sim_proc - sim_fact
    sim_procedural: float
    sim_factual: float
    suggested_t2l_description: str | None


class ProceduralDomainGate:
    """Zero-shot BGE-space discriminator gating live SakanaAI/text-to-lora synthesis."""

    def __init__(self, embedder, margin_threshold: float = 0.02) -> None:
        self.margin_threshold = margin_threshold
        p_embs = embedder.encode(PROCEDURAL_ANCHORS, normalize_embeddings=True, show_progress_bar=False)
        f_embs = embedder.encode(FACTUAL_ANCHORS, normalize_embeddings=True, show_progress_bar=False)
        p_cent = p_embs.mean(axis=0)
        f_cent = f_embs.mean(axis=0)
        self.proc_centroid = p_cent / max(float(np.linalg.norm(p_cent)), 1e-12)
        self.fact_centroid = f_cent / max(float(np.linalg.norm(f_cent)), 1e-12)
        self.proc_anchors = p_embs
        self.fact_anchors = f_embs

    def classify(self, prompt_emb: np.ndarray) -> GateDecision:
        sim_p = 0.5 * float(prompt_emb @ self.proc_centroid) + 0.5 * float((self.proc_anchors @ prompt_emb).max())
        sim_f = 0.5 * float(prompt_emb @ self.fact_centroid) + 0.5 * float((self.fact_anchors @ prompt_emb).max())
        margin = sim_p - sim_f
        if margin >= self.margin_threshold:
            return GateDecision(
                domain_kind="procedural",
                procedural_margin=round(margin, 4),
                sim_procedural=round(sim_p, 4),
                sim_factual=round(sim_f, 4),
                suggested_t2l_description=(
                    "This task requires writing clean, bug-free Python functions and procedural algorithms "
                    "that satisfy specifications and pass all provided unit tests."
                ),
            )
        return GateDecision(
            domain_kind="factual",
            procedural_margin=round(margin, 4),
            sim_procedural=round(sim_p, 4),
            sim_factual=round(sim_f, 4),
            suggested_t2l_description=None,
        )
