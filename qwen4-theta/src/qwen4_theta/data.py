from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.data import Dataset

from .lape import LAPEResolver
from .tokenizer import ThetaTokenizer, attach_signals, make_windows

EVAL_ZOO_REPOS: dict[str, str] = {
    "resnet18-cifar10": "weightspacelabs/eval-zoo-resnet18-cifar10",
    "resnet18-cifar100": "weightspacelabs/eval-zoo-resnet18-cifar100",
    "vit-cifar10": "weightspacelabs/eval-zoo-vit-cifar10",
    "gpt2-lm1b": "weightspacelabs/eval-zoo-gpt2-lm1b",
}


def batch_standardized_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Theta-style batch-standardized masked MSE loss + diagnostic weight R^2.

    Normalizes squared prediction error by the variance of valid target weights in each
    window (clamped away from zero), preventing small-variance layers from vanishing and
    large-scale buffers from dominating gradients.
    """
    m = mask.to(dtype=torch.float32)
    p = pred.float()
    t = target.float()

    # Per-window statistics over valid entries
    count = m.sum(dim=(1, 2)).clamp_min(1.0)
    mean = (t * m).sum(dim=(1, 2)) / count
    centered = (t - mean.view(-1, 1, 1)) * m
    var = (centered.pow(2).sum(dim=(1, 2)) / count).clamp_min(1e-4)

    sq_err = (p - t).pow(2) * m
    per_win_mse = sq_err.sum(dim=(1, 2)) / count
    std_mse = (per_win_mse / (var + eps)).mean()

    # Global diagnostics across the batch
    total_count = m.sum().clamp_min(1.0)
    raw_mse = sq_err.sum() / total_count
    global_mean = (t * m).sum() / total_count
    global_var = (((t - global_mean) * m).pow(2).sum() / total_count).clamp_min(1e-8)
    r2 = 1.0 - (raw_mse / global_var)

    return std_mse, {
        "std_mse": float(std_mse.detach().item()),
        "raw_mse": float(raw_mse.detach().item()),
        "weight_r2": float(r2.detach().item()),
    }


# ---------------------------------------------------------------------------
# Lightweight diverse synthetic architectures for rapid end-to-end validation
# ---------------------------------------------------------------------------


class TinyCNN(nn.Module):
    """Small CNN with Conv2d, BatchNorm2d (incl. running stats + num_batches_tracked), and Linear."""

    def __init__(self, width: int = 32, num_classes: int = 10) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width * 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(width * 2, width * 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Linear(width * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x).mean(dim=(-2, -1))
        return self.head(h)


class TinyMLP(nn.Module):
    """Small LayerNorm + GELU MLP with narrow & wide parameter tensors."""

    def __init__(self, in_dim: int = 128, hidden: int = 192, num_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TinyViT(nn.Module):
    """Compact Vision Transformer exercising attention QKV/out projections + LayerNorm + MLP."""

    def __init__(self, dim: int = 96, depth: int = 2, heads: int = 4, num_classes: int = 10) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=4, stride=4)
        self.pos_embed = nn.Parameter(torch.randn(1, 16, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * 2,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.patch_embed(x).flatten(2).transpose(1, 2)
        h = h + self.pos_embed[:, : h.shape[1]]
        h = self.norm(self.blocks(h)).mean(dim=1)
        return self.head(h)


def generate_synthetic_zoo(
    out_dir: str | Path,
    num_models: int = 24,
    seed: int = 42,
    train_steps: int = 12,
    device: str = "cpu",
    val_fraction: float = 0.2,
) -> Path:
    """Generate a diverse zoo of lightly trained CNN / MLP / TinyViT safetensors checkpoints.

    Training each model for a few steps on structured synthetic classification data gives
    realistic non-Gaussian weight correlations (unlike iid random initialization).
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    meta_path = out_path / "zoo_metadata.json"
    if meta_path.is_file():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        if len(existing.get("models", [])) >= num_models:
            return out_path

    rng = random.Random(seed)
    gen = torch.Generator(device=device).manual_seed(seed)

    # Fixed synthetic datasets for fast structured gradient updates
    img_x = torch.randn(64, 3, 16, 16, generator=gen, device=device)
    img_w = torch.randn(3 * 16 * 16, 10, generator=gen, device=device)
    img_y = (img_x.flatten(1) @ img_w).argmax(dim=-1)

    tab_x = torch.randn(64, 128, generator=gen, device=device)
    tab_w = torch.randn(128, 10, generator=gen, device=device)
    tab_y = (tab_x @ tab_w).argmax(dim=-1)

    records: list[dict] = []
    num_val = max(1, int(round(num_models * val_fraction)))

    for idx in range(num_models):
        torch.manual_seed(seed + idx * 97)
        arch = ["cnn", "mlp", "vit"][idx % 3]
        if arch == "cnn":
            width = rng.choice([24, 32, 48])
            model: nn.Module = TinyCNN(width=width, num_classes=10).to(device)
            x_data, y_data = img_x, img_y
        elif arch == "mlp":
            hidden = rng.choice([128, 192, 256])
            model = TinyMLP(in_dim=128, hidden=hidden, num_classes=10).to(device)
            x_data, y_data = tab_x, tab_y
        else:
            dim = rng.choice([64, 96])
            model = TinyViT(dim=dim, depth=2, heads=4, num_classes=10).to(device)
            x_data, y_data = img_x, img_y

        opt = torch.optim.AdamW(model.parameters(), lr=rng.choice([1e-3, 3e-3, 5e-3]))
        model.train()
        steps = max(1, train_steps + rng.randint(-3, 3))
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x_data), y_data)
            loss.backward()
            opt.step()

        model_id = f"{arch}_{idx:04d}"
        split = "val" if idx >= num_models - num_val else "train"
        ckpt_path = out_path / split / f"{model_id}.safetensors"
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        save_file(sd, str(ckpt_path))
        records.append(
            {
                "model_id": model_id,
                "arch": arch,
                "split": split,
                "path": str(ckpt_path.relative_to(out_path)).replace("\\", "/"),
                "num_params": sum(p.numel() for p in model.parameters()),
            }
        )

    meta_path.write_text(json.dumps({"models": records}, indent=2) + "\n", encoding="utf-8")
    return out_path


def download_eval_zoo(
    zoo_name_or_repo: str,
    out_dir: str | Path,
    max_files: int | None = None,
) -> Path:
    """Download checkpoints from one of Weight Space Labs' open HF eval zoos."""
    from huggingface_hub import HfApi, hf_hub_download

    repo_id = EVAL_ZOO_REPOS.get(zoo_name_or_repo, zoo_name_or_repo)
    dest = Path(out_dir) / repo_id.replace("/", "__")
    dest.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    files = [
        f
        for f in api.list_repo_files(repo_id=repo_id, repo_type="dataset")
        if f.endswith(".safetensors")
    ]
    files.sort()
    if max_files is not None:
        files = files[:max_files]

    for rel in files:
        target = dest / rel
        if not target.is_file():
            hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                filename=rel,
                local_dir=str(dest),
            )
    return dest


def load_checkpoint_state_dict(path: Path) -> dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        return load_file(str(path), device="cpu")
    obj = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        return obj["state_dict"]
    if isinstance(obj, dict):
        return {k: v for k, v in obj.items() if torch.is_tensor(v)}
    raise ValueError(f"Unsupported checkpoint payload in {path}")


def discover_checkpoints(
    root_dir: str | Path,
    split: str = "train",
    val_fraction: float = 0.15,
    max_checkpoints: int | None = None,
) -> list[Path]:
    """Discover `.safetensors` / `.pt` checkpoints with leakage-free model-level splitting.

    If `zoo_metadata.json` exists, honors its explicit split labels.
    Otherwise groups checkpoints by their parent trajectory folder (when nested) or stem
    prefix so checkpoints from the same training trajectory stay in the same split.
    """
    root = Path(root_dir)
    meta_path = root / "zoo_metadata.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        paths = [root / r["path"] for r in meta.get("models", []) if r.get("split") == split]
        return paths[:max_checkpoints] if max_checkpoints else paths

    all_files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix in {".safetensors", ".pt", ".pth"}
        and p.name != "lape.safetensors"
    )
    if not all_files:
        return []

    selected: list[Path] = []
    for p in all_files:
        rel = p.relative_to(root)
        # If explicitly inside train/ or val/ folder, honor it
        if rel.parts[0] in ("train", "val", "test"):
            file_split = "val" if rel.parts[0] in ("val", "test") else "train"
        else:
            # Group by parent directory if nested (e.g. model_001/step_100.safetensors), else file stem
            group_key = str(rel.parent) if len(rel.parts) > 1 else rel.stem
            bucket = int(hashlib.sha256(group_key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
            file_split = "val" if bucket < val_fraction else "train"
        if file_split == split:
            selected.append(p)

    # Ensure at least one item when datasets are tiny
    if not selected and all_files:
        selected = all_files[-1:] if split == "val" else all_files[:-1] or all_files
    return selected[:max_checkpoints] if max_checkpoints else selected


class WeightSpaceWindowDataset(Dataset):
    """On-demand PyTorch Dataset yielding tokenized weight-space windows with LAPE & masks.

    Memory-efficient by default (`cache_in_ram=False`): reads one checkpoint per sample so it
    scales seamlessly from a 24-model synthetic zoo to 144 GB HF eval zoos on a 22 GiB Spark.
    """

    def __init__(
        self,
        checkpoint_paths: list[Path],
        lape_resolver: LAPEResolver,
        token_size: int = 256,
        window_size: int | None = 2048,
        lape_dim: int = 512,
        description_dim: int = 512,
        random_window: bool = True,
        samples_per_epoch: int | None = None,
        cache_in_ram: bool = False,
        canonicalize_lora: bool = True,
        random_offset: bool = False,
    ) -> None:
        if not checkpoint_paths:
            raise ValueError("WeightSpaceWindowDataset received an empty list of checkpoints")
        self.paths = checkpoint_paths
        self.lape_resolver = lape_resolver
        self.tokenizer = ThetaTokenizer(tokensize=token_size)
        self.window_size = window_size
        self.lape_dim = lape_dim
        self.description_dim = description_dim
        self.random_window = random_window
        self.samples_per_epoch = samples_per_epoch
        self.cache_in_ram = cache_in_ram
        self.canonicalize_lora = canonicalize_lora
        self.random_offset = random_offset
        self._cache: dict[Path, list] = {}
        self._stream_cache: dict[Path, dict[str, torch.Tensor]] = {}

    def __len__(self) -> int:
        if self.samples_per_epoch is not None:
            return self.samples_per_epoch
        return len(self.paths)

    def _load_stream(self, path_idx: int) -> dict[str, torch.Tensor]:
        p = self.paths[path_idx]
        if self.cache_in_ram and p in self._stream_cache:
            return self._stream_cache[p]
        sd = load_checkpoint_state_dict(p)
        lape = self.lape_resolver.resolve(sd)
        full_win = make_windows(
            sd,
            self.tokenizer,
            window_size=None,
            canonicalize_lora=self.canonicalize_lora,
        )
        attach_signals(
            windows=full_win,
            lape_by_key=lape,
            state_dict=sd,
            tokenizer=self.tokenizer,
            lape_dim=self.lape_dim,
            description=None,
            description_dim=self.description_dim,
        )
        w = full_win[0]
        stream = {
            "tokens": w.tokens,  # (N_tok, token_size) float32
            "mask": w.mask,  # (N_tok, token_size) bool
            "pos": w.pos,  # (N_tok, 3) int32
            "lape": w.signals["lape"].half(),  # (N_tok, lape_dim) float16 for RAM efficiency
            "description": w.signals["description"].float(),  # (description_dim,) float32
        }
        if self.cache_in_ram:
            self._stream_cache[p] = stream
        return stream

    def _load_windows(self, path_idx: int):
        p = self.paths[path_idx]
        if self.cache_in_ram and p in self._cache:
            return self._cache[p]
        sd = load_checkpoint_state_dict(p)
        lape = self.lape_resolver.resolve(sd)
        windows = make_windows(
            sd,
            self.tokenizer,
            window_size=self.window_size,
            canonicalize_lora=self.canonicalize_lora,
        )
        attach_signals(
            windows=windows,
            lape_by_key=lape,
            state_dict=sd,
            tokenizer=self.tokenizer,
            lape_dim=self.lape_dim,
            description=None,
            description_dim=self.description_dim,
        )
        if self.cache_in_ram:
            self._cache[p] = windows
        return windows

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        path_idx = index % len(self.paths)
        if self.random_offset and self.window_size is not None:
            stream = self._load_stream(path_idx)
            n_tok = stream["tokens"].shape[0]
            ws = self.window_size
            if n_tok >= ws:
                start = random.randint(0, n_tok - ws) if self.random_window else 0
                end = start + ws
                return {
                    "tokens": stream["tokens"][start:end].clone(),
                    "mask": stream["mask"][start:end].clone(),
                    "pos": stream["pos"][start:end].clone(),
                    "lape": stream["lape"][start:end].float(),
                    "description": stream["description"].clone(),
                }
            # Pad short stream to window_size
            pad = ws - n_tok
            toks = torch.cat([stream["tokens"], torch.zeros(pad, stream["tokens"].shape[1], dtype=stream["tokens"].dtype)], dim=0)
            mask = torch.cat([stream["mask"], torch.zeros(pad, stream["mask"].shape[1], dtype=torch.bool)], dim=0)
            pos = torch.cat([stream["pos"], torch.zeros(pad, 3, dtype=stream["pos"].dtype)], dim=0)
            lape = torch.cat([stream["lape"].float(), torch.zeros(pad, self.lape_dim, dtype=torch.float32)], dim=0)
            return {
                "tokens": toks,
                "mask": mask,
                "pos": pos,
                "lape": lape,
                "description": stream["description"].clone(),
            }
        windows = self._load_windows(path_idx)
        win = random.choice(windows) if self.random_window else windows[0]
        return {
            "tokens": win.tokens,  # (T, 256) float32
            "mask": win.mask,  # (T, 256) bool
            "pos": win.pos,  # (T, 3) int32
            "lape": win.signals["lape"].float(),  # (T, 512) float32
            "description": win.signals["description"].float(),  # (512,) float32
        }


@torch.no_grad()
def recalibrate_batchnorm(
    model: nn.Module,
    data_iter: Iterable,
    device: torch.device | str = "cuda",
    max_batches: int = 16,
) -> None:
    """Theta's required BatchNorm running-stat recalibration pass after weight decoding."""
    has_bn = any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)) for m in model.modules())
    if not has_bn:
        return
    was_training = model.training
    model.train()
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.reset_running_stats()
            m.momentum = None  # exact cumulative moving average

    for step, batch in enumerate(data_iter):
        if step >= max_batches:
            break
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        model(x.to(device))
    model.train(was_training)


def generate_synthetic_lora_zoo(
    out_dir: str | Path,
    num_adapters: int = 64,
    num_clusters: int = 8,
    num_layers: int = 4,
    hidden_dim: int = 512,
    rank: int = 16,
    seed: int = 123,
) -> tuple[Path, torch.Tensor]:
    """Generate a synthetic multi-cluster LoRA zoo with random GL(r) gauge rotations and
    exact analytical Grassmann similarity matrix G[i, j] for geometry-preserving co-training.

    Strictly independent from real LLM evaluation LoRAs (smaller hidden_dim=512, 4 layers,
    synthetic Gaussian/hierarchical subspaces) so zero-shot transfer to real 7B LoRAs has
    zero data leakage.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    meta_file = out_path / "lora_zoo_meta.json"
    sim_file = out_path / "grassmann_matrix.pt"
    if meta_file.is_file() and sim_file.is_file():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if len(meta.get("adapters", [])) >= num_adapters:
            return out_path, torch.load(str(sim_file), map_location="cpu", weights_only=True)

    g = torch.Generator().manual_seed(seed)
    projs = ("q_proj", "k_proj", "v_proj", "o_proj")
    keys = [f"model.layers.{li}.self_attn.{p}" for li in range(num_layers) for p in projs]

    # Hierarchical cluster subspaces: global basis + cluster basis + adapter perturbation
    cluster_bases: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
    for c in range(num_clusters):
        cluster_bases[c] = {}
        for k in keys:
            # Orthonormal cluster bases in R^{hidden_dim x rank}
            u_c, _ = torch.linalg.qr(torch.randn(hidden_dim, rank, generator=g), mode="reduced")
            v_c, _ = torch.linalg.qr(torch.randn(hidden_dim, rank, generator=g), mode="reduced")
            cluster_bases[c][k] = (u_c, v_c)

    # Also build graded inter-cluster mixtures so pairwise Grassmann spans the full [0.03, 0.95] range!
    records = []
    qr_entries: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []

    for i in range(num_adapters):
        c1 = i % num_clusters
        c2 = (c1 + 1) % num_clusters
        # Varying mix ratio + noise level per adapter
        mix = 0.0 if (i // num_clusters) % 2 == 0 else 0.35
        noise = 0.15 + 0.35 * ((i // num_clusters) / max(1, (num_adapters // num_clusters) - 1))
        sd: dict[str, torch.Tensor] = {}
        qrs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        for k in keys:
            u1, v1 = cluster_bases[c1][k]
            u2, v2 = cluster_bases[c2][k]
            U_raw = (1.0 - mix) * u1 + mix * u2 + noise * torch.randn(hidden_dim, rank, generator=g) / math.sqrt(hidden_dim)
            V_raw = (1.0 - mix) * v1 + mix * v2 + noise * torch.randn(hidden_dim, rank, generator=g) / math.sqrt(hidden_dim)
            # Non-uniform singular spectrum + random invertible GL(r) gauge rotation R!
            sig = torch.linspace(0.08, 0.015, rank)
            B_true = U_raw * sig.sqrt().unsqueeze(0)
            A_true = sig.sqrt().unsqueeze(1) * V_raw.T
            R = torch.randn(rank, rank, generator=g) * 0.5 + torch.eye(rank) * 1.5
            R_inv = torch.linalg.inv(R)
            B_rot = (B_true @ R).contiguous()
            A_rot = (R_inv @ A_true).contiguous()
            sd[f"{k}.lora_A.weight"] = A_rot.to(torch.float32)
            sd[f"{k}.lora_B.weight"] = B_rot.to(torch.float32)
            QA, _ = torch.linalg.qr(A_rot.T, mode="reduced")
            QB, _ = torch.linalg.qr(B_rot, mode="reduced")
            qrs[k] = (QA, QB)

        fname = f"synth_lora_{i:04d}.safetensors"
        save_file(sd, str(out_path / fname))
        records.append({"adapter_id": f"synth_lora_{i:04d}", "cluster": c1, "path": fname})
        qr_entries.append(qrs)

    # Compute exact Grassmann subspace similarity matrix across all num_adapters
    G = torch.eye(num_adapters, dtype=torch.float32)
    for i in range(num_adapters):
        for j in range(i + 1, num_adapters):
            sims = []
            for k in keys:
                QA1, QB1 = qr_entries[i][k]
                QA2, QB2 = qr_entries[j][k]
                sa = float((QA1.T @ QA2).pow(2).sum().item()) / rank
                sb = float((QB1.T @ QB2).pow(2).sum().item()) / rank
                sims.append(0.5 * (sa + sb))
            val = float(sum(sims) / len(sims))
            G[i, j] = val
            G[j, i] = val

    torch.save(G, str(sim_file))
    meta_file.write_text(json.dumps({"adapters": records}, indent=2) + "\n", encoding="utf-8")
    return out_path, G


def sample_procedural_lora_batch(
    batch_size: int,
    tokenizer: ThetaTokenizer,
    lape_resolver: LAPEResolver,
    window_size: int = 2048,
    lape_dim: int = 512,
    description_dim: int = 512,
    rng: torch.Generator | None = None,
    fixed_hidden_dim: int | None = None,
    fixed_rank: int | None = None,
    canonicalize: bool = True,
) -> dict[str, torch.Tensor]:
    """Generate a fresh, never-before-seen batch of hierarchical LoRA adapters on the fly
    with exact window-aligned Grassmann & DeltaW similarity targets.

    Eliminates static-zoo memorization by sampling new subspaces, dimensions
    (512..4096 matching real 7B LLMs), ranks (8..16), layer indices, and random GL(r) gauge
    rotations on every call so the entire window's exact Grassmann similarity matrix is
    100% observable from the encoder's input tokens.
    """
    g = rng if rng is not None else torch.Generator()
    dims = (512, 1024, 2048, 4096)
    ranks = (8, 16)
    hidden_dim = fixed_hidden_dim or dims[int(torch.randint(0, len(dims), (1,), generator=g).item())]
    rank = fixed_rank or ranks[int(torch.randint(0, len(ranks), (1,), generator=g).item())]
    layer_offset = int(torch.randint(0, 28, (1,), generator=g).item())

    # Pick exact number of projections to fill ~1 full window (window_size * token_size floats)
    floats_per_proj = 2 * hidden_dim * rank
    target_floats = window_size * tokenizer.tokensize
    n_projs = max(2, min(16, target_floats // max(1, floats_per_proj)))
    proj_names = ("q_proj", "k_proj", "v_proj", "o_proj")
    keys = [
        f"base_model.model.model.layers.{layer_offset + (idx // 4)}.self_attn.{proj_names[idx % 4]}"
        for idx in range(n_projs)
    ]

    # Hierarchical shared + cluster bases so pairwise Grassmann spans [0.05, 0.95] cleanly!
    n_clusters = max(2, min(4, batch_size // 2))
    cluster_bases: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []
    for _ in range(n_clusters):
        cb = {}
        for k in keys:
            u_c, _ = torch.linalg.qr(torch.randn(hidden_dim, rank, generator=g), mode="reduced")
            v_c, _ = torch.linalg.qr(torch.randn(hidden_dim, rank, generator=g), mode="reduced")
            cb[k] = (u_c, v_c)
        cluster_bases.append(cb)

    # Varying singular scales across adapters (like real task-specific LoRAs!)
    toks_list, masks_list, pos_list, lape_list, desc_list = [], [], [], [], []
    qrs_list: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []
    ab_list: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []
    lape_map_shared = None

    for i in range(batch_size):
        c1 = i % n_clusters
        c2 = (c1 + 1) % n_clusters
        # Create rich spectrum of overlaps: pure cluster members, interpolations, and noisy variants
        mode = i // n_clusters
        mix = 0.0 if mode == 0 else (0.35 if mode == 1 else 0.15)
        noise = 0.08 + 0.30 * float(torch.rand(1, generator=g).item())
        scale_mult = 0.6 + 0.9 * float(torch.rand(1, generator=g).item())
        sd: dict[str, torch.Tensor] = {}
        qrs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        abs_d: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for k in keys:
            u1, v1 = cluster_bases[c1][k]
            u2, v2 = cluster_bases[c2][k]
            U_raw = (1.0 - mix) * u1 + mix * u2 + noise * torch.randn(hidden_dim, rank, generator=g) / math.sqrt(hidden_dim)
            V_raw = (1.0 - mix) * v1 + mix * v2 + noise * torch.randn(hidden_dim, rank, generator=g) / math.sqrt(hidden_dim)
            sig = torch.linspace(0.06, 0.012, rank) * scale_mult
            B_true = U_raw * sig.sqrt().unsqueeze(0)
            A_true = sig.sqrt().unsqueeze(1) * V_raw.T
            # Random invertible GL(r) gauge rotation
            R = torch.randn(rank, rank, generator=g) * 0.4 + torch.eye(rank) * 1.5
            R_inv = torch.linalg.inv(R)
            B_rot = (B_true @ R).contiguous()
            A_rot = (R_inv @ A_true).contiguous()
            sd[f"{k}.lora_A.weight"] = A_rot.float()
            sd[f"{k}.lora_B.weight"] = B_rot.float()
            QA, _ = torch.linalg.qr(A_rot.T, mode="reduced")
            QB, _ = torch.linalg.qr(B_rot, mode="reduced")
            qrs[k] = (QA, QB)
            abs_d[k] = (A_rot.float(), B_rot.float())

        if lape_map_shared is None:
            lape_map_shared = lape_resolver.resolve(sd)
        win = make_windows(sd, tokenizer, window_size=window_size, canonicalize_lora=canonicalize)[0]
        attach_signals(
            [win],
            lape_by_key=lape_map_shared,
            state_dict=sd,
            tokenizer=tokenizer,
            lape_dim=lape_dim,
            description=None,
            description_dim=description_dim,
        )
        toks_list.append(win.tokens)
        masks_list.append(win.mask)
        pos_list.append(win.pos)
        lape_list.append(win.signals["lape"].float())
        desc_list.append(win.signals["description"].float())
        qrs_list.append(qrs)
        ab_list.append(abs_d)

    # Exact window-matched Grassmann & |DeltaW_cos| ground truth matrices
    G = torch.eye(batch_size, dtype=torch.float32)
    D = torch.eye(batch_size, dtype=torch.float32)
    for i in range(batch_size):
        for j in range(i + 1, batch_size):
            gs, ds = [], []
            for k in keys:
                QA1, QB1 = qrs_list[i][k]
                QA2, QB2 = qrs_list[j][k]
                sa = float((QA1.T @ QA2).pow(2).sum().item()) / rank
                sb = float((QB1.T @ QB2).pow(2).sum().item()) / rank
                gs.append(0.5 * (sa + sb))
                A1, B1 = ab_list[i][k]
                A2, B2 = ab_list[j][k]
                num = float(((B1.T @ B2) * (A1 @ A2.T)).sum().item())
                n1 = float(((B1.T @ B1) * (A1 @ A1.T)).sum().clamp_min(1e-12).sqrt().item())
                n2 = float(((B2.T @ B2) * (A2 @ A2.T)).sum().clamp_min(1e-12).sqrt().item())
                ds.append(num / (n1 * n2))
            G[i, j] = G[j, i] = sum(gs) / len(gs)
            D[i, j] = D[j, i] = sum(ds) / len(ds)

    return {
        "tokens": torch.stack(toks_list),
        "mask": torch.stack(masks_list),
        "pos": torch.stack(pos_list),
        "lape": torch.stack(lape_list),
        "description": torch.stack(desc_list),
        "grassmann": G,
        "deltaw_cos": D,
    }
