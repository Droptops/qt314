"""Fast O(r^2 d) Gauge-Invariant Grassmann & Exact DeltaW Weight-Space Adapter Indexer.

Avoids ever materializing d_out x d_in matrices by operating directly on LoRA low-rank factors
(A in R^{r x d_in}, B in R^{d_out x r}) via thin QR decompositions and trace identities:
  - Exact Frobenius inner product: <B_i A_i, B_j A_j>_F = tr((B_i^T B_j) (A_j A_i^T))
  - Grassmann subspace similarity: 0.5 * (||Q_{Bi}^T Q_{Bj}||_F^2 / r_eff + ||Q_{Ai}^T Q_{Aj}||_F^2 / r_eff)
Both metrics are strictly invariant to arbitrary GL(r) basis rotations (A, B) -> (R^{-1} A, B R)
and seamlessly compare adapters with different ranks (e.g. rank-16 PEFT vs rank-8 text-to-lora!).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file


@dataclass
class AdapterSubspaceEntry:
    name: str
    adapter_dir: Path
    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]]  # key -> (A: (r, d_in), B: (d_out, r))
    qr_cache: dict[str, tuple[torch.Tensor, torch.Tensor]]  # key -> (Q_A: (d_in, r), Q_B: (d_out, r))
    frob_norm_sq: float
    rank: int
    metadata: dict[str, Any]


def _normalize_module_key(key: str) -> str:
    """Normalize PEFT key prefixes so PEFT r=16 and Sakana T2L r=8 share canonical layer names."""
    k = key.split(".lora_A")[0].split(".lora_B")[0]
    for prefix in ("base_model.model.model.", "base_model.model.", "model."):
        if k.startswith(prefix):
            k = k[len(prefix) :]
    return k


def extract_lora_pairs(adapter_dir: Path) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    sd = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for k, v in sd.items():
        if "lora_A" in k:
            kb = k.replace("lora_A", "lora_B")
            if kb in sd:
                canon = _normalize_module_key(k)
                pairs[canon] = (v.float(), sd[kb].float())
    return pairs


class WeightSpaceLibraryIndex:
    """Live dynamic weight-space index over a LoRA library supporting O(r^2 d) queries & hot-insert."""

    def __init__(self) -> None:
        self.entries: dict[str, AdapterSubspaceEntry] = {}
        self._grassmann_cache: dict[tuple[str, str], float] = {}
        self._deltaw_cache: dict[tuple[str, str], float] = {}

    def register_adapter(self, name: str, adapter_dir: Path, metadata: dict[str, Any] | None = None) -> AdapterSubspaceEntry:
        pairs = extract_lora_pairs(adapter_dir)
        qr_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        norm_sq = 0.0
        rank = 0
        for key, (A, B) in pairs.items():
            rank = max(rank, int(A.shape[0]))
            QA, _ = torch.linalg.qr(A.T, mode="reduced")
            QB, _ = torch.linalg.qr(B, mode="reduced")
            qr_cache[key] = (QA, QB)
            norm_sq += float(torch.sum((B.T @ B) * (A @ A.T)).item())

        entry = AdapterSubspaceEntry(
            name=name,
            adapter_dir=adapter_dir,
            pairs=pairs,
            qr_cache=qr_cache,
            frob_norm_sq=max(norm_sq, 1e-12),
            rank=rank,
            metadata=metadata or {},
        )
        self.entries[name] = entry
        # Precompute similarities against existing entries
        for other in list(self.entries.keys()):
            if other == name:
                self._grassmann_cache[(name, name)] = 1.0
                self._deltaw_cache[(name, name)] = 1.0
            else:
                g = self._compute_grassmann(entry, self.entries[other])
                dw = self._compute_deltaw_cos(entry, self.entries[other])
                self._grassmann_cache[(name, other)] = g
                self._grassmann_cache[(other, name)] = g
                self._deltaw_cache[(name, other)] = dw
                self._deltaw_cache[(other, name)] = dw
        return entry

    @staticmethod
    def _compute_grassmann(e1: AdapterSubspaceEntry, e2: AdapterSubspaceEntry) -> float:
        shared = set(e1.qr_cache.keys()) & set(e2.qr_cache.keys())
        if not shared:
            return 0.0
        sims = []
        for k in shared:
            QA1, QB1 = e1.qr_cache[k]
            QA2, QB2 = e2.qr_cache[k]
            r_eff = min(QA1.shape[1], QA2.shape[1])
            sa = float((QA1.T @ QA2).pow(2).sum().item()) / max(1, r_eff)
            sb = float((QB1.T @ QB2).pow(2).sum().item()) / max(1, r_eff)
            sims.append(0.5 * (sa + sb))
        return float(np.mean(sims))

    @staticmethod
    def _compute_deltaw_cos(e1: AdapterSubspaceEntry, e2: AdapterSubspaceEntry) -> float:
        shared = set(e1.pairs.keys()) & set(e2.pairs.keys())
        if not shared:
            return 0.0
        dot = 0.0
        n1_sq = 0.0
        n2_sq = 0.0
        for k in shared:
            A1, B1 = e1.pairs[k]
            A2, B2 = e2.pairs[k]
            dot += float(torch.sum((B1.T @ B2) * (A1 @ A2.T)).item())
            n1_sq += float(torch.sum((B1.T @ B1) * (A1 @ A1.T)).item())
            n2_sq += float(torch.sum((B2.T @ B2) * (A2 @ A2.T)).item())
        return dot / max(math.sqrt(max(n1_sq, 1e-12) * max(n2_sq, 1e-12)), 1e-12)

    def grassmann_sim(self, a: str, b: str) -> float:
        return self._grassmann_cache.get((a, b), 0.0)

    def deltaw_cos(self, a: str, b: str) -> float:
        return self._deltaw_cache.get((a, b), 0.0)

    def nearest_adapters(self, query_name: str, top_k: int = 3, metric: str = "grassmann") -> list[dict[str, Any]]:
        scores = []
        for other in self.entries:
            if other == query_name:
                continue
            g = self.grassmann_sim(query_name, other)
            dw = self.deltaw_cos(query_name, other)
            primary = g if metric == "grassmann" else dw
            scores.append({"adapter": other, "grassmann": round(g, 5), "deltaW_cos": round(dw, 5), "_p": primary})
        scores.sort(key=lambda r: r["_p"], reverse=True)
        for s in scores:
            s.pop("_p", None)
        return scores[:top_k]

    def compatibility_weight(self, a1: str, a2: str) -> float:
        """Normalized subspace compatibility in [0.15, 0.50] for modulating Top-2 LoRA merge weight w2.

        Uses z-normalized Grassmann similarity across all off-diagonal pairs in the library so
        geometrically coherent adapters (e.g. arc_c+mmlu, hellaswag+csqa) receive balanced 0.45-0.50
        merge mass while nearly orthogonal adapters are damped toward safer top-1 dominance.
        """
        if a1 == a2:
            return 0.0
        offdiag = [v for (x, y), v in self._grassmann_cache.items() if x != y]
        if not offdiag:
            return 0.35
        mu = float(np.mean(offdiag))
        sd = max(float(np.std(offdiag)), 1e-4)
        z = (self.grassmann_sim(a1, a2) - mu) / sd
        # Map z smoothly into [0.20, 0.50]
        return float(0.20 + 0.30 / (1.0 + math.exp(-1.5 * z)))

    def export_summary(self) -> dict[str, Any]:
        names = list(self.entries.keys())
        g_mat = [[round(self.grassmann_sim(a, b), 5) for b in names] for a in names]
        dw_mat = [[round(self.deltaw_cos(a, b), 5) for b in names] for a in names]
        return {
            "adapters": names,
            "ranks": {n: self.entries[n].rank for n in names},
            "grassmann_matrix": g_mat,
            "deltaW_cos_matrix": dw_mat,
        }
