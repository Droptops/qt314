"""QT-Fusion: Cross-Family PIE-Verified Multi-Model Coding Agent Harness.

Designed to target all three pillars of the Artificial Analysis Coding Agent Index v2.1:
  1. FrontierCode-AA 2.0 / SWE-bench Pro V2 (PR-level coding + maintainer rubric auditing)
  2. Terminal-Bench 2.1 / 4.1 (autonomous Docker CLI execution + rollback + post-condition gating)
  3. SWE-Atlas-QnA-AA / LongBench-v2-Code (AST/call-graph grounded repository Q&A + abstain-and-dig)
"""

from qt_fusion.config import FusionConfig, ModelSpec, PIEThresholds, TaskMode, auto_select_config

__all__ = [
    "FusionConfig",
    "ModelSpec",
    "PIEThresholds",
    "TaskMode",
    "auto_select_config",
]
