"""QT 3.14 Unified Serving Router Package.

Fuses:
  1. Gauge-invariant Grassmann + exact DeltaW weight-space adapter indexing
  2. Adaptive BGE Cone-of-Competence + Grassmann-modulated Top-2 LoRA merging
  3. Zero-leakage Procedural vs Factual gate with live SakanaAI/text-to-lora hot-insert
  4. PIE calibrated selective abstention verifier + Adapter-Grouped KV Prefix Cache scheduling
"""

from .procedural_gate import ProceduralDomainGate
from .weight_indexer import WeightSpaceLibraryIndex

__all__ = ["WeightSpaceLibraryIndex", "ProceduralDomainGate"]
