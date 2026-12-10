from __future__ import annotations

import hashlib
import json
import re
from functools import cached_property
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

LAYER_PROMPT = (
    "Instruct: Represent the functional role of this PyTorch parameter tensor "
    "in its neural network (e.g. convolution weight, normalization bias, "
    "running statistic, attention projection, classifier) and its position in "
    "the architecture. Framework-specific wrapper names, naming-style "
    "differences and numeric indices are unimportant.\nQuery:"
)

LAPE_CONFIG = {
    "string_format": "lape-v1",
    "dim": 512,
    "producer_dim": 4096,
    "api_model": "qwen/qwen3-embedding-8b",
    "tokenizer_id": "Qwen/Qwen3-Embedding-8B",
    "layer_prompt": LAYER_PROMPT,
}


def layer_string(key: str, shape: tuple[int, ...]) -> str:
    """Exact Theta LAPE lookup string format."""
    return f"name: {key}, shape: {tuple(shape)}"


class LAPEStore:
    """Theta-compatible LAPE store (reads `lape_index.json` + `lape.safetensors`).

    Compatible directly with official Weight Space Labs checkpoints, e.g.:
        LAPEStore("/home/droptops/models/theta-200M/preprocessing")

    Uses memory-mapped `safetensors.safe_open` slicing by default (`lazy=True`) so looking up
    layers from the 1.59M-entry (1.63 GB) Theta store consumes almost zero extra RAM on
    memory-constrained systems.
    """

    def __init__(self, directory: str | Path, lazy: bool = True) -> None:
        self.directory = Path(directory)
        self.lazy = lazy
        self._eager_embeddings: torch.Tensor | None = None

    @property
    def index_path(self) -> Path:
        return self.directory / "lape_index.json"

    @property
    def tensor_path(self) -> Path:
        return self.directory / "lape.safetensors"

    def exists(self) -> bool:
        return self.index_path.is_file() and self.tensor_path.is_file()

    @cached_property
    def index(self) -> dict[str, int]:
        rows = json.loads(self.index_path.read_text(encoding="utf-8"))
        return {text: row for row, text in enumerate(rows)}

    def lookup(self, strings: list[str]) -> dict[str, torch.Tensor]:
        if not strings or not self.exists():
            return {}
        idx_map = self.index
        present = [text for text in strings if text in idx_map]
        if not present:
            return {}

        row_ids = [idx_map[text] for text in present]
        if not self.lazy:
            if self._eager_embeddings is None:
                with safe_open(str(self.tensor_path), framework="pt", device="cpu") as f:
                    self._eager_embeddings = f.get_tensor("embeddings")
            rows = torch.tensor(row_ids, dtype=torch.long)
            return dict(zip(present, self._eager_embeddings[rows].unbind(), strict=True))

        # Low-RAM memory-mapped slice lookup (avoids pinning the full 1.63 GB table)
        out: dict[str, torch.Tensor] = {}
        with safe_open(str(self.tensor_path), framework="pt", device="cpu") as f:
            sl = f.get_slice("embeddings")
            for text, row_id in zip(present, row_ids, strict=True):
                out[text] = sl[row_id].clone()
        return out

    @classmethod
    def save(
        cls,
        directory: str | Path,
        entries: dict[str, torch.Tensor],
        lape_dim: int = 512,
    ) -> "LAPEStore":
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        keys = sorted(entries.keys())
        vecs = []
        for k in keys:
            v = entries[k].detach().cpu().float()[:lape_dim]
            v = F.normalize(v, dim=0)
            vecs.append(v.half())
        mat = torch.stack(vecs, dim=0) if vecs else torch.empty(0, lape_dim, dtype=torch.float16)
        (directory / "lape_index.json").write_text(json.dumps(keys) + "\n", encoding="utf-8")
        (directory / "lape_config.json").write_text(
            json.dumps({**LAPE_CONFIG, "dim": lape_dim}, indent=2) + "\n",
            encoding="utf-8",
        )
        save_file({"embeddings": mat}, str(directory / "lape.safetensors"))
        return cls(directory)


class StructuralFallbackLAPE:
    """Deterministic zero-download 512-d structural layer/shape embedder.

    Useful for unit tests, local RTX 4070 dev, or custom synthetic architectures whose
    parameter names aren't in Theta's 1.59M-entry precomputed LAPE table.
    Hashes semantic tokens (conv, norm, attn, fc, weight, bias, running_mean, etc.),
    normalized parameter name n-grams, tensor ndim, and log-shapes into an L2-normalized
    512-d vector so semantically similar layers receive correlated embeddings.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    @staticmethod
    def _feature_tokens(key: str, shape: tuple[int, ...]) -> list[tuple[str, float]]:
        parts = [p for p in re.split(r"[._/\-]+", key.lower()) if p]
        feats: list[tuple[str, float]] = []
        # Strip pure numeric indices to mirror LAYER_PROMPT invariance
        for pos, p in enumerate(parts):
            if p.isdigit():
                feats.append((f"depth_bucket:{min(int(p) // 4, 8)}", 0.35))
            else:
                weight = 1.5 if pos == len(parts) - 1 else 1.0
                feats.append((f"tok:{p}", weight))
        feats.append((f"ndim:{len(shape)}", 1.2))
        for axis, s in enumerate(shape):
            bucket = int(torch.tensor(float(max(s, 1))).log2().round().item())
            feats.append((f"shape_ax{axis}_log2:{bucket}", 0.7))
        if len(shape) == 4:
            feats.append((f"kernel:{shape[2]}x{shape[3]}", 1.1))
        return feats

    def encode_one(self, key: str, shape: tuple[int, ...]) -> torch.Tensor:
        vec = torch.zeros(self.dim, dtype=torch.float32)
        for feat, weight in self._feature_tokens(key, shape):
            # Spread each feature across 8 deterministic signed projections
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=32).digest()
            for j in range(8):
                raw = int.from_bytes(digest[4 * j : 4 * j + 4], "little")
                idx = raw % self.dim
                sign = 1.0 if ((raw >> 16) & 1) == 0 else -1.0
                vec[idx] += sign * weight
        norm = vec.norm()
        if norm > 0:
            vec = vec / norm
        return vec.half()

    def encode_batch(self, items: Iterable[tuple[str, tuple[int, ...]]]) -> dict[str, torch.Tensor]:
        return {layer_string(k, s): self.encode_one(k, s) for k, s in items}


class LocalQwenLAPEEncoder:
    """Computes genuine Theta-compatible LAPE & description embeddings locally with Qwen3-Embedding-8B.

    Fits comfortably in DGX Spark's 128 GB unified memory (~16 GB in BF16).
    Follows Qwen3-Embedding's last-token pooling + 512-d Matryoshka truncation + L2 normalization.
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-Embedding-8B",
        lape_dim: int = 512,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.lape_dim = lape_dim
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        self.model = AutoModel.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()

    @torch.inference_mode()
    def encode_texts(self, texts: list[str], batch_size: int = 64) -> torch.Tensor:
        outputs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)
            hidden = self.model(**enc).last_hidden_state
            # Left-padded Qwen3-Embedding pools the final token
            pooled = hidden[:, -1, : self.lape_dim].float()
            pooled = F.normalize(pooled, p=2, dim=-1).cpu()
            outputs.append(pooled)
        return torch.cat(outputs, dim=0) if outputs else torch.empty(0, self.lape_dim)

    def encode_layer_strings(self, layer_strings: list[str], batch_size: int = 64) -> dict[str, torch.Tensor]:
        prompts = [f"{LAYER_PROMPT}{s}" for s in layer_strings]
        embs = self.encode_texts(prompts, batch_size=batch_size).half()
        return {s: embs[i] for i, s in enumerate(layer_strings)}


class LAPEResolver:
    """Resolves per-layer 512-d LAPE vectors in priority order:

    1. Explicit `supplied` dict (per-key override)
    2. In-memory cache
    3. Local Theta `LAPEStore` (e.g. `/home/droptops/models/theta-200M/preprocessing`)
    4. Optional live encoder (`LocalQwenLAPEEncoder`)
    5. Optional deterministic `StructuralFallbackLAPE` (if `allow_fallback=True`)
    """

    def __init__(
        self,
        store: LAPEStore | None = None,
        live_encoder: LocalQwenLAPEEncoder | None = None,
        allow_fallback: bool = True,
        lape_dim: int = 512,
    ) -> None:
        self.store = store
        self.live_encoder = live_encoder
        self.fallback = StructuralFallbackLAPE(dim=lape_dim) if allow_fallback else None
        self.cache: dict[str, torch.Tensor] = {}

    def resolve(
        self,
        state_dict: dict[str, torch.Tensor],
        supplied: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        supplied = supplied or {}
        key_shapes = {
            key: tuple(value.shape)
            for key, value in state_dict.items()
            if torch.is_tensor(value) and value.is_floating_point() and value.numel()
        }
        strings = {key: layer_string(key, shape) for key, shape in key_shapes.items()}
        vectors = dict(supplied)

        pending_keys = [key for key in strings if key not in vectors]
        pending_strings = sorted({strings[k] for k in pending_keys if strings[k] not in self.cache})

        if pending_strings and self.store is not None:
            found = self.store.lookup(pending_strings)
            self.cache.update(found)
            pending_strings = [s for s in pending_strings if s not in self.cache]

        if pending_strings and self.live_encoder is not None:
            computed = self.live_encoder.encode_layer_strings(pending_strings)
            self.cache.update(computed)
            pending_strings = [s for s in pending_strings if s not in self.cache]

        if pending_strings:
            if self.fallback is None:
                raise ValueError(
                    f"Missing LAPE embedding for {pending_strings[0]!r} "
                    f"({len(pending_strings)} missing). Provide a LAPEStore or enable fallback."
                )
            for key in pending_keys:
                s = strings[key]
                if s not in self.cache:
                    self.cache[s] = self.fallback.encode_one(key, key_shapes[key])

        for key in pending_keys:
            vectors[key] = self.cache[strings[key]]
        return vectors
