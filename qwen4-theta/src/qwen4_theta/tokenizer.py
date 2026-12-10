from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any

import torch
import torch.nn.functional as F

StateDict = dict[str, Any]
PACK_MAX_ROW_WIDTH = 2


class ThetaTokenizer:
    """Theta-compatible mixed weight-space tokenizer.

    Converts arbitrary PyTorch model state_dicts into sequences of 256-weight tokens
    with boolean validity masks and (layer, row, col) integer coordinates, and
    reconstructs the exact original tensor shapes losslessly on detokenize().

    Compatible bit-for-bit with Weight Space Labs' released Theta tokenizer:
      - Skips non-floating-point and empty tensors (e.g. num_batches_tracked).
      - Flattens each tensor to (1 if ndim <= 1 else shape[0], -1).
      - Wide tensors (width > 2): row-wise slicing into 256-weight tokens with per-row zero-padding.
      - Narrow tensors (width <= 2): packed flat slicing into 256-weight tokens.
    """

    tokensize: int = 256
    device: str = "cpu"
    dtype: torch.dtype = torch.float32
    position_names: tuple[str, ...] = ("layer", "row", "col")

    def __init__(self, tokensize: int = 256) -> None:
        self.tokensize = tokensize

    def position_column(self, name: str) -> int:
        return self.position_names.index(name)

    @staticmethod
    def floating_keys(statedict: StateDict) -> list[str]:
        return [
            key
            for key, tensor in statedict.items()
            if torch.is_tensor(tensor) and tensor.is_floating_point() and tensor.numel()
        ]

    def tokenize(
        self, statedict: StateDict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flattened = self._flatten(statedict)
        if not flattened:
            raise ValueError(
                "state dict produced no flattened weights; "
                "contains no nonempty floating tensors"
            )
        layers = self._slice_layers(flattened)
        tokens, masks, structures = zip(*layers)
        return (
            torch.cat(tokens, dim=0),
            torch.cat(masks, dim=0),
            torch.cat(structures, dim=0)[..., 1:],
        )

    def detokenize(
        self,
        tokens_input: torch.Tensor,
        mask: torch.Tensor,
        position: torch.Tensor,
        reference_statedict: StateDict,
    ) -> StateDict:
        structure = torch.cat(
            [
                structure
                for _, _, structure in self._slice_layers(
                    self._flatten(reference_statedict)
                )
            ],
            dim=0,
        )
        valid = mask.any(dim=-1)
        tokens_input = tokens_input[valid].cpu()
        mask = mask[valid].cpu()
        position_valid = position[valid].cpu()
        if not torch.equal(position_valid, structure[..., 1:]):
            raise ValueError(
                "positions do not follow the reference state dict's "
                "(layer, row, col) token order"
            )
        flattened = self._unslice(tokens_input, mask, structure)
        return self._rebuild_state_dict(flattened, reference_statedict)

    @staticmethod
    def _flatten(statedict: StateDict) -> list[torch.Tensor]:
        return [
            tensor.detach().cpu().reshape(1 if tensor.ndim <= 1 else tensor.shape[0], -1)
            for tensor in statedict.values()
            if torch.is_tensor(tensor) and tensor.is_floating_point() and tensor.numel()
        ]

    def _slice_layers(
        self, flattened: list[torch.Tensor]
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        layers = []
        global_token_idx = 0
        for layer_idx, w in enumerate(flattened):
            if w.dim() != 2:
                raise ValueError(f"Expected a 2D tensor, got {w.shape}")
            slice_layer = (
                self._slice_packed
                if w.shape[1] <= PACK_MAX_ROW_WIDTH
                else self._slice_wide
            )
            tokens, mask, structure = slice_layer(w, layer_idx, global_token_idx)
            global_token_idx += tokens.shape[0]
            layers.append((tokens, mask, structure))
        return layers

    def _slice_wide(
        self, w: torch.Tensor, layer_idx: int, global_token_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        channels, features = w.shape
        tokens_per_channel = math.ceil(features / self.tokensize)
        padded_width = tokens_per_channel * self.tokensize
        padded = F.pad(w.to(self.device), (0, padded_width - features))
        tokens = padded.view(-1, self.tokensize).to(dtype=self.dtype)

        mask = torch.zeros(
            (channels, padded_width), dtype=torch.bool, device=self.device
        )
        mask[:, :features] = True
        mask = mask.view(-1, self.tokensize)

        n_tokens = channels * tokens_per_channel
        channel = torch.arange(
            channels, dtype=torch.int32, device=self.device
        ).repeat_interleave(tokens_per_channel)
        structure = torch.stack(
            [
                torch.arange(
                    global_token_idx,
                    global_token_idx + n_tokens,
                    dtype=torch.int32,
                    device=self.device,
                ),
                channel.new_full((n_tokens,), layer_idx),
                channel,
                torch.arange(
                    tokens_per_channel, dtype=torch.int32, device=self.device
                ).repeat(channels),
            ],
            dim=1,
        )
        return tokens, mask, structure

    def _slice_packed(
        self, w: torch.Tensor, layer_idx: int, global_token_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = w.reshape(-1).to(self.device)
        numel = flat.numel()
        n_tokens = math.ceil(numel / self.tokensize)
        tokens = (
            F.pad(flat, (0, n_tokens * self.tokensize - numel))
            .reshape(n_tokens, self.tokensize)
            .to(dtype=self.dtype)
        )

        mask = torch.zeros(
            n_tokens * self.tokensize, dtype=torch.bool, device=self.device
        )
        mask[:numel] = True
        mask = mask.view(n_tokens, self.tokensize)
        structure = torch.tensor(
            [[global_token_idx + t, layer_idx, t, 0] for t in range(n_tokens)],
            dtype=torch.int32,
            device=self.device,
        )
        return tokens, mask, structure

    def _unslice(
        self,
        tokens_input: torch.Tensor,
        mask: torch.Tensor,
        structure: torch.Tensor,
    ) -> list[torch.Tensor]:
        layer = structure[:, 1]
        return [
            self._unslice_layer(
                tokens_input[layer == layer_idx],
                mask[layer == layer_idx],
                structure[layer == layer_idx],
            )
            for layer_idx in range(int(layer.max().item()) + 1)
        ]

    @staticmethod
    def _unslice_layer(
        tokens: torch.Tensor, mask: torch.Tensor, structure: torch.Tensor
    ) -> torch.Tensor:
        order = torch.arange(structure.shape[0], device=structure.device)
        for column in reversed(range(structure.shape[1])):
            order = order[torch.argsort(structure[order, column], stable=True)]
        return tokens[order].flatten()[mask[order].flatten()]

    @staticmethod
    def _rebuild_state_dict(
        flattened: list[torch.Tensor], reference_statedict: StateDict
    ) -> StateDict:
        checkpoint = deepcopy(reference_statedict)
        keys = [
            key
            for key, tensor in reference_statedict.items()
            if torch.is_tensor(tensor) and tensor.is_floating_point() and tensor.numel()
        ]
        for key, values in zip(keys, flattened, strict=True):
            reference = reference_statedict[key]
            checkpoint[key] = values.reshape(reference.shape).to(
                device=reference.device, dtype=reference.dtype
            )
        return checkpoint


@dataclass
class Window:
    tokens: torch.Tensor  # (T, token_size)
    mask: torch.Tensor  # (T, token_size) bool
    pos: torch.Tensor  # (T, 3) int32 -> (layer, row, col)
    signals: dict[str, torch.Tensor] = field(default_factory=dict)


def _pad_positions(
    pos: torch.Tensor,
    pad: int,
    position_names: tuple[str, ...],
) -> torch.Tensor:
    steps_by_name = {"layer": 0, "row": 1, "col": 0}
    step = torch.tensor(
        [steps_by_name[name] for name in position_names],
        dtype=pos.dtype,
        device=pos.device,
    )
    keep = step.new_tensor([name != "col" for name in position_names])
    offsets = torch.arange(1, pad + 1, dtype=pos.dtype, device=pos.device).unsqueeze(1)
    return pos[-1] * keep + step * offsets


def canonicalize_lora_state_dict(state_dict: StateDict, eps: float = 1e-12) -> StateDict:
    """GL(r)-gauge-invariant canonicalization for LoRA checkpoints (O(r^2 * d), zero d_out x d_in allocation).

    For every paired (lora_A in R^{r x d_in}, lora_B in R^{d_out x r}), arbitrary invertible
    basis rotations (A, B) -> (R^{-1} A, B R) leave DeltaW = B @ A unchanged but break raw
    factor autoencoders. Computing the exact thin QR + r x r SVD:
        B = Q_B R_B,  A^T = Q_A R_A,  R_B R_A^T = U_t Sigma V_t^T
        U = Q_B U_t * sgn,  V = Q_A V_t * sgn
        B_can = U sqrt(Sigma),  A_can = sqrt(Sigma) V^T
    where sgn fixes each column of U so its largest-magnitude entry is positive produces
    canonical tensors that are:
      1. Strictly invariant to any R in GL(r) (up to measure-zero degenerate singular values),
      2. Functionally exact: B_can @ A_can == B @ A to float32 precision,
      3. Shape-preserving: zero-cost no-op for non-LoRA checkpoints (ResNet/ViT/GPT-2).
    """
    lora_a_keys = [k for k in state_dict if "lora_A" in k and k.replace("lora_A", "lora_B") in state_dict]
    if not lora_a_keys:
        return state_dict

    out = dict(state_dict)
    for ka in lora_a_keys:
        kb = ka.replace("lora_A", "lora_B")
        A_orig = state_dict[ka]
        B_orig = state_dict[kb]
        if not (torch.is_tensor(A_orig) and torch.is_tensor(B_orig) and A_orig.ndim == 2 and B_orig.ndim == 2):
            continue
        A = A_orig.detach().cpu().float()  # (r, d_in)
        B = B_orig.detach().cpu().float()  # (d_out, r)
        r = A.shape[0]
        if B.shape[1] != r:
            continue

        QB, RB = torch.linalg.qr(B, mode="reduced")  # QB: (d_out, r), RB: (r, r)
        QA, RA = torch.linalg.qr(A.T, mode="reduced")  # QA: (d_in, r), RA: (r, r)
        Ut, S, Vt = torch.linalg.svd(RB @ RA.T, full_matrices=False)  # (r, r), (r,), (r, r)
        U = QB @ Ut  # (d_out, r)
        V = QA @ Vt.T  # (d_in, r)

        # Deterministic sign convention: largest-magnitude entry in each column of U is positive
        max_idx = U.abs().argmax(dim=0)  # (r,)
        col_signs = torch.where(
            U[max_idx, torch.arange(r)] >= 0.0,
            torch.ones(r, dtype=torch.float32),
            -torch.ones(r, dtype=torch.float32),
        )
        U = U * col_signs.unsqueeze(0)
        V = V * col_signs.unsqueeze(0)

        sqrt_s = S.clamp_min(0.0).sqrt()
        B_can = (U * sqrt_s.unsqueeze(0)).to(dtype=B_orig.dtype, device=B_orig.device).contiguous()
        A_can = (sqrt_s.unsqueeze(1) * V.T).to(dtype=A_orig.dtype, device=A_orig.device).contiguous()
        out[ka] = A_can
        out[kb] = B_can
    return out


def make_windows(
    state_dict: dict[str, torch.Tensor],
    tokenizer: ThetaTokenizer,
    window_size: int | None = 2048,
    pad_to_multiple: int = 64,
    canonicalize_lora: bool = True,
) -> list[Window]:
    """Slice a tokenized state_dict into windows (or 1 whole-network window if window_size is None).

    When `canonicalize_lora=True` (default), automatically converts any paired `(lora_A, lora_B)`
    tensors into their GL(r)-gauge-invariant balanced SVD representation before tokenization.
    """
    if canonicalize_lora:
        state_dict = canonicalize_lora_state_dict(state_dict)
    tokens, mask, positions = tokenizer.tokenize(state_dict)
    total_tokens = tokens.shape[0]

    if window_size is None:
        target = max(pad_to_multiple, math.ceil(total_tokens / pad_to_multiple) * pad_to_multiple)
        windows_raw = [(tokens, mask, positions, target)]
    else:
        windows_raw = [
            (
                tokens[start : start + window_size],
                mask[start : start + window_size],
                positions[start : start + window_size],
                window_size,
            )
            for start in range(0, total_tokens, window_size)
        ]

    windows: list[Window] = []
    for w_tok, w_mask, w_pos, target_len in windows_raw:
        pad = target_len - w_tok.shape[0]
        if pad > 0:
            w_tok = torch.cat(
                [w_tok, torch.zeros(pad, tokenizer.tokensize, dtype=w_tok.dtype)]
            )
            w_mask = torch.cat(
                [w_mask, torch.zeros(pad, tokenizer.tokensize, dtype=torch.bool)]
            )
            w_pos = torch.cat(
                [w_pos, _pad_positions(w_pos, pad, tokenizer.position_names)]
            )
        windows.append(Window(tokens=w_tok, mask=w_mask, pos=w_pos))
    return windows


def stitch_windows(windows: list[Window]) -> Window:
    if not windows:
        raise ValueError("Cannot stitch an empty list of windows")
    stitched = Window(
        tokens=torch.cat([window.tokens for window in windows], dim=0),
        mask=torch.cat([window.mask for window in windows], dim=0),
        pos=torch.cat([window.pos for window in windows], dim=0),
    )
    valid = stitched.mask.any(dim=-1)
    return replace(
        stitched,
        tokens=stitched.tokens[valid],
        mask=stitched.mask[valid],
        pos=stitched.pos[valid],
    )


def to_state_dict(
    windows: list[Window],
    reference_state_dict: dict[str, torch.Tensor],
    tokenizer: ThetaTokenizer,
) -> dict[str, torch.Tensor]:
    stitched = stitch_windows(windows)
    return tokenizer.detokenize(
        tokens_input=stitched.tokens,
        mask=stitched.mask,
        position=stitched.pos,
        reference_statedict=reference_state_dict,
    )


def normalize_signal(vector: torch.Tensor, dim: int) -> torch.Tensor:
    """Truncate to `dim` and L2-normalize (matching Theta's Matryoshka LAPE/description prefix)."""
    if vector.ndim != 1 or vector.numel() < dim:
        raise ValueError(f"Expected 1D signal with at least {dim} elements, got {tuple(vector.shape)}")
    prefix = vector[:dim].float()
    norm = prefix.norm()
    if norm > 0:
        prefix = prefix / norm
    return prefix


def attach_signals(
    windows: list[Window],
    lape_by_key: dict[str, torch.Tensor],
    state_dict: dict[str, torch.Tensor],
    tokenizer: ThetaTokenizer,
    lape_dim: int = 512,
    description: torch.Tensor | None = None,
    description_dim: int = 512,
) -> None:
    """Attach per-token LAPE vectors and per-window description vectors to each Window."""
    layer_keys = tokenizer.floating_keys(state_dict)
    norm_lape = {
        key: normalize_signal(vec, lape_dim).half() for key, vec in lape_by_key.items()
    }
    desc_vec = (
        torch.zeros(description_dim, dtype=torch.float32)
        if description is None
        else normalize_signal(description, description_dim)
    )
    layer_col = tokenizer.position_column("layer")
    for window in windows:
        token_layers = window.pos[..., layer_col].long()
        indices, inverse = token_layers.unique(return_inverse=True)
        keys = [layer_keys[idx] for idx in indices.tolist()]
        missing = sorted(set(keys) - norm_lape.keys())
        if missing:
            raise ValueError(f"Missing LAPE embeddings for keys: {missing[:5]}")
        stacked = torch.stack([norm_lape[k] for k in keys], dim=0)
        window.signals["lape"] = stacked[inverse]
        window.signals["description"] = desc_vec
