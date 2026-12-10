from __future__ import annotations

from transformers import AutoConfig, AutoModel

from .config import Qwen4ThetaConfig
from .lape import (
    LAPE_CONFIG,
    LAYER_PROMPT,
    LAPEResolver,
    LAPEStore,
    LocalQwenLAPEEncoder,
    StructuralFallbackLAPE,
    layer_string,
)
from .model import AutoEncoderOutput, Qwen4ThetaAutoEncoder, Qwen4ThetaModel
from .optimizer import MuonAdamW, cosine_warmup_lr_multiplier
from .tokenizer import (
    ThetaTokenizer,
    Window,
    attach_signals,
    canonicalize_lora_state_dict,
    make_windows,
    stitch_windows,
    to_state_dict,
)

AutoConfig.register(Qwen4ThetaConfig.model_type, Qwen4ThetaConfig)
AutoModel.register(Qwen4ThetaConfig, Qwen4ThetaModel)

__all__ = [
    "AutoEncoderOutput",
    "LAPE_CONFIG",
    "LAYER_PROMPT",
    "LAPEResolver",
    "LAPEStore",
    "LocalQwenLAPEEncoder",
    "MuonAdamW",
    "Qwen4ThetaAutoEncoder",
    "Qwen4ThetaConfig",
    "Qwen4ThetaModel",
    "StructuralFallbackLAPE",
    "ThetaTokenizer",
    "Window",
    "attach_signals",
    "canonicalize_lora_state_dict",
    "cosine_warmup_lr_multiplier",
    "layer_string",
    "make_windows",
    "stitch_windows",
    "to_state_dict",
]
