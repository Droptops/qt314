#!/usr/bin/env python3
"""Train Qwen4-Theta (single GPU or 2x NVIDIA DGX Spark multi-node DDP via torchrun).

Examples:
  # Local RTX 4070 SUPER / quick Spark smoke test (~65M tiny preset on synthetic zoo)
  python scripts/train.py --preset tiny --dataset synthetic --steps 50 --bf16

  # Spark-FE coexistence preset (~440M total / ~150M active, ~10-14 GB RAM) reusing local Theta LAPE
  python scripts/train.py --preset spark-450m --dataset local-dir --data-dir /data/eval-zoo \\
      --lape-dir /home/droptops/models/theta-200M/preprocessing --bf16 --grad-checkpointing

  # 2x DGX Spark DDP (launch via scripts/launch_2x_spark.sh)
  torchrun --nnodes=2 --nproc_per_node=1 ... scripts/train.py --preset spark-1.5b ...
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from qwen4_theta import (
    LAPEResolver,
    LAPEStore,
    MuonAdamW,
    Qwen4ThetaConfig,
    Qwen4ThetaModel,
    ThetaTokenizer,
    attach_signals,
    cosine_warmup_lr_multiplier,
    make_windows,
)
from qwen4_theta.data import (
    WeightSpaceWindowDataset,
    batch_standardized_mse_loss,
    discover_checkpoints,
    download_eval_zoo,
    generate_synthetic_lora_zoo,
    generate_synthetic_zoo,
    load_checkpoint_state_dict,
    sample_procedural_lora_batch,
)
from qwen4_theta.model.conditioning import NormalGaussianSampler
import torch.nn.functional as F


EXACT_16_4ZOO_VAL = [
    ("gpt2-lm1b", "models/model_08/step_00200.safetensors"),
    ("gpt2-lm1b", "models/model_08/step_06600.safetensors"),
    ("gpt2-lm1b", "models/model_09/step_02200.safetensors"),
    ("gpt2-lm1b", "models/model_09/step_10000.safetensors"),
    ("resnet18-cifar10", "models/model_08/epoch_000.safetensors"),
    ("resnet18-cifar10", "models/model_08/epoch_033.safetensors"),
    ("resnet18-cifar10", "models/model_09/epoch_011.safetensors"),
    ("resnet18-cifar10", "models/model_09/epoch_050.safetensors"),
    ("resnet18-cifar100", "models/model_08/epoch_000.safetensors"),
    ("resnet18-cifar100", "models/model_08/epoch_040.safetensors"),
    ("resnet18-cifar100", "models/model_09/epoch_013.safetensors"),
    ("resnet18-cifar100", "models/model_09/epoch_060.safetensors"),
    ("vit-cifar10", "models/model_08/epoch_000.safetensors"),
    ("vit-cifar10", "models/model_08/epoch_066.safetensors"),
    ("vit-cifar10", "models/model_09/epoch_022.safetensors"),
    ("vit-cifar10", "models/model_09/epoch_100.safetensors"),
]


def _pearson_corr_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = pred.float() - pred.float().mean()
    t = target.float() - target.float().mean()
    denom = (p.norm() * t.norm()).clamp_min(1e-6)
    return 1.0 - (p * t).sum() / denom


def _spearman_corr_np(x: torch.Tensor, y: torch.Tensor) -> float:
    xf = x.detach().float().cpu()
    yf = y.detach().float().cpu()
    rx = torch.argsort(torch.argsort(xf)).float()
    ry = torch.argsort(torch.argsort(yf)).float()
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float((rx.norm() * ry.norm()).clamp_min(1e-8).item())
    return float(((rx * ry).sum() / denom).item())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Qwen4-Theta weight-space foundation model")
    p.add_argument(
        "--preset",
        type=str,
        default="tiny",
        choices=["tiny", "spark-450m", "spark-1.5b", "spark-3b"],
        help="Architecture size preset",
    )
    p.add_argument("--config", type=str, default=None, help="Optional JSON config overriding --preset")
    p.add_argument(
        "--dataset",
        type=str,
        default="synthetic",
        choices=["synthetic", "local-dir", "eval-zoo"],
    )
    p.add_argument("--data-dir", type=str, default="data/synthetic_zoo", help="Checkpoint zoo directory")
    p.add_argument(
        "--eval-zoo-repo",
        type=str,
        default="resnet18-cifar10",
        help="Short name or HF dataset id (e.g. resnet18-cifar10, vit-cifar10, gpt2-lm1b)",
    )
    p.add_argument("--max-checkpoints", type=int, default=None, help="Optional cap on checkpoint files")
    p.add_argument("--synthetic-count", type=int, default=24, help="Synthetic models to generate")
    p.add_argument(
        "--lape-dir",
        type=str,
        default=None,
        help="Path to Theta-compatible LAPE store (e.g. /home/droptops/models/theta-200M/preprocessing)",
    )
    p.add_argument("--eager-lape", action="store_true", help="Load entire lape.safetensors into RAM")
    p.add_argument(
        "--strict-lape",
        action="store_true",
        help="Error if a layer string is missing from --lape-dir (disables structural fallback)",
    )
    p.add_argument("--window-size", type=int, default=2048, help="Weight token window length (e.g. 2048 or 4096)")
    p.add_argument("--batch-size", type=int, default=2, help="Per-GPU micro-batch size")
    p.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps")
    p.add_argument("--steps", type=int, default=100, help="Total optimizer steps")
    p.add_argument("--warmup-steps", type=int, default=10, help="LR linear warmup steps")
    p.add_argument("--muon-lr", type=float, default=2e-3, help="Muon LR for 2D/3D hidden matrices")
    p.add_argument("--adamw-lr", type=float, default=3e-4, help="AdamW LR for norms/heads/routers/HC")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--kl-beta", type=float, default=1e-4, help="Final KL divergence weight")
    p.add_argument("--kl-warmup-steps", type=int, default=50, help="Linear warmup steps for KL beta")
    p.add_argument("--bf16", action="store_true", help="Use BF16 mixed precision")
    p.add_argument("--grad-checkpointing", action="store_true", help="Enable activation checkpointing")
    p.add_argument("--compile", action="store_true", help="Wrap model with torch.compile")
    p.add_argument("--num-workers", type=int, default=0, help="DataLoader workers")
    p.add_argument("--cache-in-ram", action="store_true", help="Cache tokenized windows in CPU RAM")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--output-dir", type=str, default="runs/qwen4-theta")
    p.add_argument("--resume", type=str, default=None, help="Path to saved model directory to resume")
    p.add_argument(
        "--lora-geom-weight",
        type=float,
        default=0.0,
        help="Weight for GL(r)-canonicalized LoRA delta-latent Grassmann geometry alignment loss (0 disables)",
    )
    p.add_argument("--lora-geom-every", type=int, default=4, help="Run LoRA geometry co-training every N steps")
    p.add_argument("--lora-geom-batch", type=int, default=4, help="LoRAs sampled per rank on geometry steps")
    p.add_argument("--lora-zoo-dir", type=str, default=None, help="Directory for synthetic GL(r) LoRA co-training zoo")
    p.add_argument("--lora-zoo-count", type=int, default=64, help="Number of synthetic co-training LoRAs")
    p.add_argument(
        "--lora-procedural",
        action="store_true",
        help="Generate fresh never-before-seen procedural LoRA batches on-the-fly (512..4096 dims, zero memorization)",
    )
    p.add_argument(
        "--random-offset",
        action="store_true",
        help="Sample random contiguous start offsets per checkpoint stream (~2000x more unique training windows)",
    )
    p.add_argument(
        "--weight-aug",
        action="store_true",
        help="Apply exact weight-space symmetry augmentations (random sign flip + scale jitter + mild denoising noise)",
    )
    p.add_argument("--denoise-std", type=float, default=0.025, help="Input denoising noise std relative to window std")
    p.add_argument(
        "--gpt2-upsample",
        type=int,
        default=1,
        help="Upsampling factor for large gpt2-lm1b checkpoints in train split (balances token coverage across zoos)",
    )
    p.add_argument(
        "--eval-4zoo-dir",
        type=str,
        default=None,
        help="Optional root containing exact 16 held-out 4-zoo checkpoints for live apples-to-apples strided-8 tracking",
    )
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def setup_distributed() -> tuple[bool, int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1

    if is_ddp:
        backend = "nccl" if (torch.cuda.is_available() and os.name != "nt") else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    return is_ddp, rank, local_rank, world_size, device


@torch.no_grad()
def run_eval(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
    max_batches: int = 8,
) -> dict[str, float]:
    model.eval()
    totals = {"std_mse": 0.0, "raw_mse": 0.0, "weight_r2": 0.0, "kl": 0.0}
    n = 0
    for idx, batch in enumerate(val_loader):
        if idx >= max_batches:
            break
        tokens = batch["tokens"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        pos = batch["pos"].to(device, non_blocking=True)
        lape = batch["lape"].to(device, non_blocking=True)
        desc = batch["description"].to(device, non_blocking=True)

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
            out = model(tokens=tokens, pos=pos, lape=lape, description=desc, sample=False)
            _, metrics = batch_standardized_mse_loss(out.reconstructed, tokens, mask)
            token_mask = mask.any(dim=-1)
            kl = NormalGaussianSampler.kl_divergence(out.mean, out.logvar, token_mask=token_mask)

        for k in ("std_mse", "raw_mse", "weight_r2"):
            totals[k] += metrics[k]
        totals["kl"] += float(kl.item())
        n += 1

    model.train()
    if n == 0:
        return totals
    return {k: v / n for k, v in totals.items()}


@torch.no_grad()
def run_strided_4zoo_eval(
    model: Qwen4ThetaModel,
    eval_4zoo_dir: Path,
    lape_resolver: LAPEResolver,
    tokenizer: ThetaTokenizer,
    device: torch.device,
    use_bf16: bool,
    cache: list[tuple[str, str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> dict[str, float]:
    model.eval()
    if not cache:
        for zoo, rel in EXACT_16_4ZOO_VAL:
            p = eval_4zoo_dir / zoo / rel
            if not p.is_file():
                continue
            sd = load_checkpoint_state_dict(p)
            lmap = lape_resolver.resolve(sd)
            wins = make_windows(sd, tokenizer, window_size=model.config.window_size, canonicalize_lora=True)
            attach_signals(
                wins,
                lape_by_key=lmap,
                state_dict=sd,
                tokenizer=tokenizer,
                lape_dim=model.config.lape_dim,
                description=None,
                description_dim=model.config.description_dim,
            )
            n = min(8, len(wins))
            idx = [int(round(i * (len(wins) - 1) / max(1, n - 1))) for i in range(n)] if len(wins) > n else list(range(len(wins)))
            sel = [wins[i] for i in idx]
            cache.append((
                zoo,
                rel,
                torch.stack([w.tokens for w in sel]),
                torch.stack([w.mask for w in sel]),
                torch.stack([w.pos for w in sel]),
                torch.stack([w.signals["lape"].float() for w in sel]),
                torch.stack([w.signals["description"].float() for w in sel]),
            ))
    by_zoo: dict[str, list[float]] = {}
    for zoo, _, toks, masks, pos, lape, desc in cache:
        toks_d = toks.to(device, non_blocking=True)
        masks_d = masks.to(device, non_blocking=True)
        pos_d = pos.to(device, non_blocking=True)
        lape_d = lape.to(device, non_blocking=True)
        desc_d = desc.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
            out = model(tokens=toks_d, pos=pos_d, lape=lape_d, description=desc_d, sample=False)
        _, met = batch_standardized_mse_loss(out.reconstructed, toks_d, masks_d)
        by_zoo.setdefault(zoo, []).append(met["weight_r2"])
    model.train()
    all_r2 = [v for vs in by_zoo.values() for v in vs]
    if not all_r2:
        return {}
    res = {"overall_r2": sum(all_r2) / len(all_r2)}
    for z, vs in sorted(by_zoo.items()):
        res[z] = sum(vs) / len(vs)
    return res


@torch.no_grad()
def run_ood_lora_eval(
    model: Qwen4ThetaModel,
    ood_batch: dict[str, torch.Tensor],
    device: torch.device,
    use_bf16: bool,
) -> dict[str, float]:
    model.eval()
    toks = ood_batch["tokens"].to(device)
    masks = ood_batch["mask"].to(device)
    pos = ood_batch["pos"].to(device)
    lape = ood_batch["lape"].to(device)
    G = ood_batch["grassmann"].to(device)
    k = toks.shape[0]
    tri = torch.triu(torch.ones((k, k), dtype=torch.bool, device=device), diagonal=1)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
        z0 = model.encode(torch.zeros_like(toks[:1]), pos[:1], lape[:1], sample=False).float()
        zw = model.encode(toks, pos, lape, sample=False).float()
    vm = masks.any(dim=-1).float().unsqueeze(-1)
    denom = vm.sum(dim=1).clamp_min(1.0)
    dz = (zw - z0) * vm
    z_flat = F.normalize(dz.reshape(k, -1), dim=-1)
    rms = (dz.pow(2).sum(dim=1) / denom).clamp_min(1e-12).sqrt()
    abs_m = dz.abs().sum(dim=1) / denom
    z_eng = F.normalize(torch.cat([rms, abs_m], dim=-1), dim=-1)
    gram = torch.bmm(dz.transpose(1, 2), dz) / denom.unsqueeze(-1)
    z_gram = F.normalize(gram.reshape(k, -1), dim=-1)
    s_flat = (z_flat @ z_flat.T)[tri]
    s_eng = (z_eng @ z_eng.T)[tri]
    s_gram = (z_gram @ z_gram.T)[tri]
    g_tri = G[tri]
    model.train()
    return {
        "ood_flat_rho": _spearman_corr_np(s_flat, g_tri),
        "ood_energy_rho": _spearman_corr_np(s_eng, g_tri),
        "ood_gram_rho": _spearman_corr_np(s_gram, g_tri),
    }


def main() -> None:
    args = parse_args()
    is_ddp, rank, local_rank, world_size, device = setup_distributed()
    is_main = rank == 0

    torch.manual_seed(args.seed + rank)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Prepare data on rank 0 first
    data_dir = Path(args.data_dir)
    if is_main:
        if args.dataset == "synthetic":
            generate_synthetic_zoo(
                data_dir,
                num_models=args.synthetic_count,
                seed=args.seed,
                device=str(device),
            )
        elif args.dataset == "eval-zoo":
            data_dir = download_eval_zoo(
                args.eval_zoo_repo,
                out_dir=data_dir,
                max_files=args.max_checkpoints,
            )
    if is_ddp:
        dist.barrier()
        if args.dataset == "eval-zoo":
            from qwen4_theta.data import EVAL_ZOO_REPOS

            repo_id = EVAL_ZOO_REPOS.get(args.eval_zoo_repo, args.eval_zoo_repo)
            data_dir = Path(args.data_dir) / repo_id.replace("/", "__")

    # Configure LAPE resolver (compatible with /home/droptops/models/theta-200M/preprocessing)
    lape_store = LAPEStore(args.lape_dir, lazy=not args.eager_lape) if args.lape_dir else None
    if lape_store is not None and is_main:
        print(f"[LAPE] Using store at {lape_store.directory} (exists={lape_store.exists()}, lazy={lape_store.lazy})")

    lape_resolver = LAPEResolver(
        store=lape_store,
        allow_fallback=not args.strict_lape,
        lape_dim=512,
    )

    train_paths = discover_checkpoints(data_dir, split="train", max_checkpoints=args.max_checkpoints)
    val_paths = discover_checkpoints(data_dir, split="val", max_checkpoints=args.max_checkpoints)
    if args.gpt2_upsample > 1:
        gpt2_extra = [p for p in train_paths if "gpt2" in str(p).lower()] * (args.gpt2_upsample - 1)
        train_paths = train_paths + gpt2_extra
    if is_main:
        print(f"[Data] {len(train_paths)} train checkpoints (gpt2_upsample={args.gpt2_upsample}), {len(val_paths)} val checkpoints from {data_dir}")

    # Build or resume model — ALWAYS enforce FP32 master weights for Muon/AdamW stability!
    if args.resume:
        model = Qwen4ThetaModel.from_pretrained(args.resume).float()
        config = model.config
    else:
        if args.config:
            config = Qwen4ThetaConfig.from_json_file(args.config)
        else:
            config = Qwen4ThetaConfig.from_preset(args.preset)
        config.window_size = args.window_size
        config.gradient_checkpointing = args.grad_checkpointing
        model = Qwen4ThetaModel(config).float()

    if args.grad_checkpointing:
        model.enable_gradient_checkpointing()

    model = model.to(device)
    param_info = model.parameter_summary()
    if is_main:
        master_dtype = next(model.parameters()).dtype
        print(
            f"[Model] preset={args.preset} | total={param_info['total_M']}M | "
            f"active={param_info['active_M']}M ({param_info['active_ratio']*100:.1f}%) | "
            f"master_dtype={master_dtype} | device={device} | world_size={world_size}"
        )

    raw_model = model
    if args.compile:
        model = torch.compile(model)

    if is_ddp:
        model = DDP(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            find_unused_parameters=False,
            broadcast_buffers=False,
        )

    # Datasets & loaders
    total_microbatches = args.steps * args.grad_accum * args.batch_size * world_size
    train_ds = WeightSpaceWindowDataset(
        checkpoint_paths=train_paths,
        lape_resolver=lape_resolver,
        token_size=config.token_size,
        window_size=args.window_size,
        lape_dim=config.lape_dim,
        description_dim=config.description_dim,
        random_window=True,
        samples_per_epoch=max(len(train_paths), total_microbatches),
        cache_in_ram=args.cache_in_ram,
        canonicalize_lora=True,
        random_offset=args.random_offset,
    )
    val_ds = WeightSpaceWindowDataset(
        checkpoint_paths=val_paths,
        lape_resolver=lape_resolver,
        token_size=config.token_size,
        window_size=args.window_size,
        lape_dim=config.lape_dim,
        description_dim=config.description_dim,
        random_window=False,
        cache_in_ram=args.cache_in_ram,
        canonicalize_lora=True,
    )

    # Optional GL(r)-canonicalized LoRA geometry co-training (procedural infinite stream OR static bank)
    lora_bank: list[dict[str, torch.Tensor]] | None = None
    lora_grassmann: torch.Tensor | None = None
    lora_tokenizer = ThetaTokenizer(tokensize=config.token_size)
    ood_lora_batch: dict[str, torch.Tensor] | None = None
    if args.lora_geom_weight > 0.0:
        if args.lora_procedural:
            if is_main:
                ood_rng = torch.Generator().manual_seed(99999)
                ood_lora_batch = sample_procedural_lora_batch(
                    batch_size=12,
                    tokenizer=lora_tokenizer,
                    lape_resolver=lape_resolver,
                    window_size=args.window_size,
                    lape_dim=config.lape_dim,
                    description_dim=config.description_dim,
                    rng=ood_rng,
                    fixed_hidden_dim=4096,
                    fixed_rank=16,
                    canonicalize=True,
                )
                print(
                    f"[LoRA Co-Train] Procedural infinite stream enabled (dims=512..4096, ranks=8..16, "
                    f"weight={args.lora_geom_weight}, every={args.lora_geom_every}, batch={args.lora_geom_batch})",
                    flush=True,
                )
        else:
            lora_dir = Path(args.lora_zoo_dir) if args.lora_zoo_dir else (Path(args.output_dir) / "synth_lora_zoo")
            if is_main:
                generate_synthetic_lora_zoo(lora_dir, num_adapters=args.lora_zoo_count, seed=args.seed + 77)
            if is_ddp:
                dist.barrier()
            _, lora_grassmann = generate_synthetic_lora_zoo(lora_dir, num_adapters=args.lora_zoo_count, seed=args.seed + 77)
            lora_meta = json.loads((lora_dir / "lora_zoo_meta.json").read_text(encoding="utf-8"))
            lora_paths = [lora_dir / r["path"] for r in lora_meta["adapters"]]
            lora_ds = WeightSpaceWindowDataset(
                checkpoint_paths=lora_paths,
                lape_resolver=lape_resolver,
                token_size=config.token_size,
                window_size=args.window_size,
                lape_dim=config.lape_dim,
                description_dim=config.description_dim,
                random_window=False,
                cache_in_ram=True,
                canonicalize_lora=True,
            )
            lora_bank = [lora_ds[i] for i in range(len(lora_paths))]
            if is_main:
                print(
                    f"[LoRA Co-Train] Loaded {len(lora_bank)} GL(r)-canonicalized synthetic LoRAs "
                    f"(weight={args.lora_geom_weight}, every={args.lora_geom_every} steps)",
                    flush=True,
                )

    train_sampler = DistributedSampler(train_ds, shuffle=True, seed=args.seed) if is_ddp else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    optimizer = MuonAdamW.from_model(
        raw_model,
        muon_lr=args.muon_lr,
        adamw_lr=args.adamw_lr,
        weight_decay=args.weight_decay,
    )
    base_lrs = [g["lr"] for g in optimizer.param_groups]

    out_dir = Path(args.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "train_args.json").write_text(
            json.dumps(vars(args), indent=2) + "\n", encoding="utf-8"
        )

    model.train()
    data_iter = iter(train_loader)
    history: list[dict] = []
    val_history: list[dict] = []
    t0 = time.perf_counter()
    tokens_processed = 0
    lora_rng = torch.Generator().manual_seed(args.seed + rank * 997)
    eval_4zoo_cache: list = []
    best_4zoo_r2 = -1e9

    for step in range(1, args.steps + 1):
        lr_mult = cosine_warmup_lr_multiplier(step - 1, args.warmup_steps, args.steps)
        for g, base_lr in zip(optimizer.param_groups, base_lrs, strict=True):
            g["lr"] = base_lr * lr_mult

        kl_beta = args.kl_beta * min(1.0, step / float(max(1, args.kl_warmup_steps)))
        optimizer.zero_grad(set_to_none=True)

        step_loss = 0.0
        step_std_mse = 0.0
        step_raw_mse = 0.0
        step_r2 = 0.0
        step_kl = 0.0
        step_aux = 0.0
        step_lora_geom = 0.0
        has_lora_cotrain = args.lora_procedural or (lora_bank is not None and lora_grassmann is not None)
        do_lora_geom = (
            has_lora_cotrain
            and args.lora_geom_weight > 0.0
            and (step % max(1, args.lora_geom_every) == 0)
        )

        for micro in range(args.grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                if train_sampler is not None:
                    train_sampler.set_epoch(step)
                data_iter = iter(train_loader)
                batch = next(data_iter)

            tokens = batch["tokens"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            pos = batch["pos"].to(device, non_blocking=True)
            lape = batch["lape"].to(device, non_blocking=True)
            desc = batch["description"].to(device, non_blocking=True)

            # Exact weight-space symmetry augmentations (sign flip + scale jitter + mild denoising noise)
            tokens_target = tokens
            tokens_in = tokens
            if args.weight_aug:
                B_cur = tokens.shape[0]
                sign = torch.where(
                    torch.rand((B_cur, 1, 1), device=device) < 0.5,
                    torch.ones((B_cur, 1, 1), device=device, dtype=tokens.dtype),
                    -torch.ones((B_cur, 1, 1), device=device, dtype=tokens.dtype),
                )
                scale = torch.exp(
                    torch.empty((B_cur, 1, 1), device=device, dtype=tokens.dtype).uniform_(-0.35, 0.35)
                )
                tokens_target = tokens * sign * scale
                if args.denoise_std > 0.0:
                    m_f = mask.to(tokens.dtype)
                    cnt = m_f.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
                    mu = (tokens_target * m_f).sum(dim=(1, 2), keepdim=True) / cnt
                    std = (((tokens_target - mu) * m_f).pow(2).sum(dim=(1, 2), keepdim=True) / cnt).clamp_min(1e-6).sqrt()
                    tokens_in = tokens_target + torch.randn_like(tokens_target) * (args.denoise_std * std) * m_f
                else:
                    tokens_in = tokens_target

            is_last_micro = micro == args.grad_accum - 1
            sync_ctx = (
                model.no_sync()
                if (is_ddp and (not is_last_micro or do_lora_geom))
                else torch.enable_grad()
            )
            with sync_ctx:
                with torch.autocast(
                    device.type,
                    dtype=torch.bfloat16,
                    enabled=args.bf16 and device.type == "cuda",
                ):
                    out = model(tokens=tokens_in, pos=pos, lape=lape, description=desc)
                    recon_loss, metrics = batch_standardized_mse_loss(
                        out.reconstructed, tokens_target, mask
                    )
                    token_mask = mask.any(dim=-1)
                    kl_loss = NormalGaussianSampler.kl_divergence(
                        out.mean, out.logvar, token_mask=token_mask
                    )
                    loss = (recon_loss + kl_beta * kl_loss + out.aux_loss) / args.grad_accum

                loss.backward()

            step_loss += float(loss.detach().item())
            step_std_mse += metrics["std_mse"] / args.grad_accum
            step_raw_mse += metrics["raw_mse"] / args.grad_accum
            step_r2 += metrics["weight_r2"] / args.grad_accum
            step_kl += float(kl_loss.detach().item()) / args.grad_accum
            step_aux += float(out.aux_loss.detach().item()) / args.grad_accum
            tokens_processed += tokens.shape[0] * tokens.shape[1] * world_size

        # DDP-synchronized GL(r)-canonicalized LoRA non-cancelling delta-latent Grassmann geometry alignment
        if do_lora_geom:
            k_lora = max(4, args.lora_geom_batch)
            if args.lora_procedural:
                pb = sample_procedural_lora_batch(
                    batch_size=k_lora,
                    tokenizer=lora_tokenizer,
                    lape_resolver=lape_resolver,
                    window_size=args.window_size,
                    lape_dim=config.lape_dim,
                    description_dim=config.description_dim,
                    rng=lora_rng,
                    canonicalize=True,
                )
                l_toks = pb["tokens"].to(device, non_blocking=True)
                l_mask = pb["mask"].to(device, non_blocking=True)
                l_pos = pb["pos"].to(device, non_blocking=True)
                l_lape = pb["lape"].to(device, non_blocking=True)
                l_desc = pb["description"].to(device, non_blocking=True)
                tgt_sim = pb["grassmann"].to(device, non_blocking=True)
            else:
                assert lora_bank is not None and lora_grassmann is not None
                k_lora = min(k_lora, len(lora_bank))
                idxs = torch.randperm(len(lora_bank), generator=lora_rng)[:k_lora].tolist()
                l_toks = torch.stack([lora_bank[i]["tokens"] for i in idxs]).to(device, non_blocking=True)
                l_mask = torch.stack([lora_bank[i]["mask"] for i in idxs]).to(device, non_blocking=True)
                l_pos = torch.stack([lora_bank[i]["pos"] for i in idxs]).to(device, non_blocking=True)
                l_lape = torch.stack([lora_bank[i]["lape"] for i in idxs]).to(device, non_blocking=True)
                l_desc = torch.stack([lora_bank[i]["description"] for i in idxs]).to(device, non_blocking=True)
                idx_t = torch.tensor(idxs, dtype=torch.long)
                tgt_sim = lora_grassmann[idx_t][:, idx_t].to(device, non_blocking=True)

            # Zero-reference architectural baseline z_0 computed once under no_grad (shared across k_lora)
            with torch.no_grad():
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16 and device.type == "cuda"):
                    z0 = raw_model.encode(
                        torch.zeros_like(l_toks[:1]), l_pos[:1], l_lape[:1], sample=False
                    ).float()

            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16 and device.type == "cuda"):
                l_out = model(tokens=l_toks, pos=l_pos, lape=l_lape, description=l_desc, sample=False)
                l_recon, _ = batch_standardized_mse_loss(l_out.reconstructed, l_toks, l_mask)
                vm = l_mask.any(dim=-1).float().unsqueeze(-1)
                denom = vm.sum(dim=1).clamp_min(1.0)
                dz = (l_out.mean.float() - z0) * vm  # (k_lora, T, latent_dim)
                tri = torch.triu(torch.ones((k_lora, k_lora), dtype=torch.bool, device=device), diagonal=1)
                tgt_u = tgt_sim[tri]

                # 1) Token-aligned flattened residual (preserves canonicalized coordinates, zero cancellation!)
                z_flat = F.normalize(dz.reshape(k_lora, -1), p=2, dim=-1)
                sim_flat = (z_flat @ z_flat.T)[tri]
                loss_flat = _pearson_corr_loss(sim_flat, tgt_u) + 0.5 * F.mse_loss(sim_flat, tgt_u)

                # 2) Sign-invariant energy profile (RMS + |ΔZ|, zero cancellation!)
                rms = (dz.pow(2).sum(dim=1) / denom).clamp_min(1e-12).sqrt()
                abs_m = dz.abs().sum(dim=1) / denom
                z_eng = F.normalize(torch.cat([rms, abs_m], dim=-1), p=2, dim=-1)
                sim_eng = (z_eng @ z_eng.T)[tri]
                loss_eng = _pearson_corr_loss(sim_eng, tgt_u)

                # 3) Sign-invariant second-order channel Gram (128x128)
                gram = torch.bmm(dz.transpose(1, 2), dz) / denom.unsqueeze(-1)
                z_gram = F.normalize(gram.reshape(k_lora, -1), p=2, dim=-1)
                sim_gram = (z_gram @ z_gram.T)[tri]
                loss_gram = _pearson_corr_loss(sim_gram, tgt_u)

                geom_loss = 0.50 * loss_flat + 0.25 * loss_eng + 0.25 * loss_gram
                l_kl = NormalGaussianSampler.kl_divergence(
                    l_out.mean, l_out.logvar, token_mask=l_mask.any(dim=-1)
                )
                lora_total = args.lora_geom_weight * (
                    geom_loss + 0.20 * l_recon + kl_beta * l_kl + 0.05 * l_out.aux_loss
                ) + 0.0 * l_out.logvar.sum()

            lora_total.backward()
            step_lora_geom = float(geom_loss.detach().item())
            step_loss += float(lora_total.detach().item())

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.max_grad_norm)
        optimizer.step()

        if is_main and (step == 1 or step % args.log_every == 0 or step == args.steps):
            elapsed = max(time.perf_counter() - t0, 1e-6)
            tok_s = tokens_processed / elapsed
            mem_gb = (
                torch.cuda.max_memory_allocated(device) / (1024**3)
                if device.type == "cuda"
                else 0.0
            )
            rec = {
                "step": step,
                "loss": round(step_loss, 5),
                "std_mse": round(step_std_mse, 5),
                "raw_mse": round(step_raw_mse, 6),
                "weight_r2": round(step_r2, 4),
                "kl": round(step_kl, 5),
                "aux": round(step_aux, 5),
                "lora_geom_mse": round(step_lora_geom, 5),
                "kl_beta": kl_beta,
                "lr_mult": round(lr_mult, 4),
                "tok_per_s": round(tok_s, 1),
                "peak_vram_gb": round(mem_gb, 2),
            }
            history.append(rec)
            geom_str = f" | geom={rec['lora_geom_mse']:.4f}" if args.lora_geom_weight > 0 else ""
            print(
                f"step {step:4d}/{args.steps} | loss={rec['loss']:.4f} | "
                f"std_mse={rec['std_mse']:.4f} | R2={rec['weight_r2']:+.4f} | "
                f"kl={rec['kl']:.4f} | aux={rec['aux']:.4f}{geom_str} | "
                f"{rec['tok_per_s']:.0f} tok/s | peak={rec['peak_vram_gb']:.2f} GB",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            if is_main:
                val_metrics = run_eval(raw_model, val_loader, device, args.bf16)
                val_rec = {"step": step, **{k: round(v, 6) for k, v in val_metrics.items()}}
                extra_msg = ""
                if args.eval_4zoo_dir:
                    z4 = run_strided_4zoo_eval(
                        raw_model, Path(args.eval_4zoo_dir), lape_resolver, lora_tokenizer, device, args.bf16, eval_4zoo_cache
                    )
                    if z4:
                        val_rec["strided_4zoo"] = {k: round(v, 4) for k, v in z4.items()}
                        extra_msg += (
                            f" | 4zoo_R2={z4['overall_r2']:+.4f} "
                            f"(gpt2={z4.get('gpt2-lm1b', 0):+.4f}, r18c10={z4.get('resnet18-cifar10', 0):+.4f}, "
                            f"r18c100={z4.get('resnet18-cifar100', 0):+.4f}, vit={z4.get('vit-cifar10', 0):+.4f})"
                        )
                        if z4["overall_r2"] > best_4zoo_r2:
                            best_4zoo_r2 = z4["overall_r2"]
                            best_dir = out_dir / "best_4zoo"
                            raw_model.save_pretrained(str(best_dir))
                            extra_msg += " [NEW BEST]"
                if ood_lora_batch is not None:
                    ood_m = run_ood_lora_eval(raw_model, ood_lora_batch, device, args.bf16)
                    val_rec["ood_lora"] = {k: round(v, 4) for k, v in ood_m.items()}
                    extra_msg += (
                        f" | OOD_LoRA_rho(flat={ood_m['ood_flat_rho']:+.3f}, "
                        f"eng={ood_m['ood_energy_rho']:+.3f}, gram={ood_m['ood_gram_rho']:+.3f})"
                    )
                val_history.append(val_rec)
                print(
                    f"  [val @ {step}] std_mse={val_metrics['std_mse']:.4f} | "
                    f"raw_mse={val_metrics['raw_mse']:.6f} | R2={val_metrics['weight_r2']:+.4f} | "
                    f"kl={val_metrics['kl']:.4f}{extra_msg}",
                    flush=True,
                )
            if is_ddp:
                dist.barrier()

        if is_main and (step % args.save_every == 0 or step == args.steps):
            ckpt_dir = out_dir / f"checkpoint-{step}"
            raw_model.save_pretrained(str(ckpt_dir))
            (out_dir / "metrics.json").write_text(
                json.dumps({"params": param_info, "history": history, "val_history": val_history}, indent=2) + "\n",
                encoding="utf-8",
            )

    if is_main:
        final_dir = out_dir / "final"
        raw_model.save_pretrained(str(final_dir))
        (out_dir / "metrics.json").write_text(
            json.dumps({"params": param_info, "history": history, "val_history": val_history}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[Done] Saved final Qwen4-Theta checkpoint to {final_dir}", flush=True)

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
