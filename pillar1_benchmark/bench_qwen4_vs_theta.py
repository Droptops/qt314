#!/usr/bin/env python3
"""Pillar 1B: Head-to-head benchmark of Qwen4-Theta (2x Spark DDP) vs Official Theta-200M & Theta-1B.

Evaluates on the exact same held-out validation checkpoints from Weight Space Labs' eval zoos:
  1. Direct encode -> decode weight reconstruction (masked MSE, standardized MSE, weight R^2)
  2. Differentiable latent refinement (10 and 20 Adam steps through frozen decoder)
  3. Throughput (tokens/s, ms/window) and peak VRAM
  4. Extracts pooled weight-space embeddings for ALL eval-zoo checkpoints from BOTH official
     Theta (200M & 1B) AND Qwen4-Theta (spark-1.5b) for Pillar 2's cross-family swap test!
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from qwen4_theta import (
    LAPEResolver,
    LAPEStore,
    Qwen4ThetaModel,
    ThetaTokenizer,
    attach_signals,
    make_windows,
)
from qwen4_theta.data import batch_standardized_mse_loss, load_checkpoint_state_dict


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Head-to-head Qwen4-Theta vs Official Theta benchmark")
    p.add_argument("--qwen4-ckpt", type=str, required=True)
    p.add_argument("--theta-200m", type=str, default="/home/droptops/models/theta-200M")
    p.add_argument("--theta-1b", type=str, default="/home/droptops/models/theta-1B")
    p.add_argument("--lape-dir", type=str, default="/home/droptops/models/theta-200M/preprocessing")
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--max-val-windows", type=int, default=8, help="Max windows per val model for timed refine")
    p.add_argument("--max-embed-windows", type=int, default=8, help="Max windows per model for pooled embeddings")
    p.add_argument("--refine-steps", type=int, default=20)
    p.add_argument("--refine-lr", type=float, default=5e-2)
    return p.parse_args()


def prepare_windows_tensors(
    ckpt_path: Path,
    tokenizer: ThetaTokenizer,
    lape_resolver: LAPEResolver,
    window_size: int = 2048,
    max_windows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    sd = load_checkpoint_state_dict(ckpt_path)
    lape_dict = lape_resolver.resolve(sd)
    windows = make_windows(sd, tokenizer, window_size=window_size)
    if max_windows is not None and len(windows) > max_windows:
        # Evenly sample across the full depth of the network
        idx = np.linspace(0, len(windows) - 1, max_windows, dtype=int).tolist()
        windows = [windows[i] for i in idx]
    attach_signals(
        windows=windows,
        lape_by_key=lape_dict,
        state_dict=sd,
        tokenizer=tokenizer,
        lape_dim=512,
        description=None,
        description_dim=512,
    )
    tokens = torch.stack([w.tokens for w in windows])
    mask = torch.stack([w.mask for w in windows])
    pos = torch.stack([w.pos for w in windows])
    lape = torch.stack([w.signals["lape"].float() for w in windows])
    desc = torch.stack([w.signals["description"].float() for w in windows])
    return tokens, mask, pos, lape, desc


def eval_qwen4_model(
    model: Qwen4ThetaModel,
    val_records: list[dict],
    all_records: list[dict],
    data_root: Path,
    tokenizer: ThetaTokenizer,
    lape_resolver: LAPEResolver,
    max_val_windows: int,
    max_embed_windows: int,
    refine_steps: int,
    refine_lr: float,
    device: torch.device,
) -> tuple[list[dict], np.ndarray]:
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    torch.cuda.reset_peak_memory_stats(device)
    rows: list[dict] = []

    for rec in val_records:
        tokens, mask, pos, lape, desc = prepare_windows_tensors(
            data_root / rec["path"], tokenizer, lape_resolver, 2048, max_val_windows
        )
        tokens = tokens.to(device)
        mask = mask.to(device)
        pos = pos.to(device)
        lape = lape.to(device)
        desc = desc.to(device)

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            z0 = model.encode(tokens, pos, lape, sample=False)
            recon0 = model.decode(z0, pos, lape, description=desc)
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        _, m0 = batch_standardized_mse_loss(recon0, tokens, mask)

        # Differentiable latent refinement (track step 10 & step 20)
        z = z0.detach().float().clone().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=refine_lr)
        m10 = m0
        m20 = m0
        for st in range(1, refine_steps + 1):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model.decode(z.to(tokens.dtype), pos, lape, description=desc)
                loss, metrics = batch_standardized_mse_loss(pred, tokens, mask)
            loss.backward()
            opt.step()
            if st == 10:
                m10 = metrics
            if st == refine_steps:
                m20 = metrics

        n_win = tokens.shape[0]
        rows.append(
            {
                "model": "qwen4-theta-1.5b",
                "model_id": rec["model_id"],
                "zoo": rec["zoo"],
                "windows": n_win,
                "ms_per_window": round(1000.0 * dt / n_win, 2),
                "raw_std_mse": round(m0["std_mse"], 5),
                "raw_mse": round(m0["raw_mse"], 6),
                "raw_r2": round(m0["weight_r2"], 4),
                "ref10_r2": round(m10["weight_r2"], 4),
                "ref20_r2": round(m20["weight_r2"], 4),
                "ref20_mse": round(m20["raw_mse"], 6),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2),
            }
        )

    # Extract pooled embeddings across ALL 64 checkpoints for Pillar 2 swap test
    embs = []
    with torch.no_grad():
        for rec in all_records:
            tokens, mask, pos, lape, _ = prepare_windows_tensors(
                data_root / rec["path"], tokenizer, lape_resolver, 2048, max_embed_windows
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model.encode(tokens.to(device), pos.to(device), lape.to(device), sample=False)
            # Mask-weighted mean pool across windows & tokens -> 128-d model embedding
            tok_valid = mask.any(dim=-1).to(device).float().unsqueeze(-1)
            pooled = (z.float() * tok_valid).sum(dim=(0, 1)) / tok_valid.sum().clamp_min(1.0)
            embs.append(pooled.cpu().numpy())

    return rows, np.stack(embs, axis=0)


def eval_official_theta(
    theta_dir: str,
    tag: str,
    val_records: list[dict],
    all_records: list[dict],
    data_root: Path,
    tokenizer: ThetaTokenizer,
    lape_resolver: LAPEResolver,
    max_val_windows: int,
    max_embed_windows: int,
    refine_steps: int,
    refine_lr: float,
    device: torch.device,
) -> tuple[list[dict], np.ndarray]:
    from theta import ThetaModel

    model = ThetaModel.from_pretrained(theta_dir).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    torch.cuda.reset_peak_memory_stats(device)
    rows: list[dict] = []

    ae = model.autoencoder
    ae_dtype = ae.encoder.output_layer.weight.dtype

    def encode_batch(tokens, pos, lape, desc):
        sig_map = {"lape": lape, "description": desc}
        enc_sigs = {k: sig_map[k] for k in ae._signal_names("encoder") if k in sig_map}
        prepared = ae._prepare_signals(enc_sigs, "encoder", tokens.shape[0])
        z = ae.encoder(tokens.to(ae_dtype), pos, ae._conditions("encoder", prepared))
        if ae.sampler is not None:
            z = ae.sampler(z)
        return z

    def decode_batch(z, pos, lape, desc):
        sig_map = {"lape": lape, "description": desc}
        dec_sigs = {k: sig_map[k] for k in ae._signal_names("decoder") if k in sig_map}
        prepared = ae._prepare_signals(dec_sigs, "decoder", z.shape[0])
        return ae.decoder(z.to(ae_dtype), pos, ae._conditions("decoder", prepared))

    for rec in val_records:
        tokens, mask, pos, lape, desc = prepare_windows_tensors(
            data_root / rec["path"], tokenizer, lape_resolver, 2048, max_val_windows
        )
        tokens = tokens.to(device)
        mask = mask.to(device)
        pos = pos.to(device)
        lape = lape.to(device)
        desc = desc.to(device)

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            z0 = encode_batch(tokens, pos, lape, desc)
            recon0 = decode_batch(z0, pos, lape, desc)
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        _, m0 = batch_standardized_mse_loss(recon0, tokens, mask)

        z = z0.detach().float().clone().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=refine_lr)
        m10 = m0
        m20 = m0
        for st in range(1, refine_steps + 1):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = decode_batch(z.to(tokens.dtype), pos, lape, desc)
                loss, metrics = batch_standardized_mse_loss(pred, tokens, mask)
            loss.backward()
            opt.step()
            if st == 10:
                m10 = metrics
            if st == refine_steps:
                m20 = metrics

        n_win = tokens.shape[0]
        rows.append(
            {
                "model": tag,
                "model_id": rec["model_id"],
                "zoo": rec["zoo"],
                "windows": n_win,
                "ms_per_window": round(1000.0 * dt / n_win, 2),
                "raw_std_mse": round(m0["std_mse"], 5),
                "raw_mse": round(m0["raw_mse"], 6),
                "raw_r2": round(m0["weight_r2"], 4),
                "ref10_r2": round(m10["weight_r2"], 4),
                "ref20_r2": round(m20["weight_r2"], 4),
                "ref20_mse": round(m20["raw_mse"], 6),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2),
            }
        )

    embs = []
    with torch.no_grad():
        for rec in all_records:
            tokens, mask, pos, lape, desc = prepare_windows_tensors(
                data_root / rec["path"], tokenizer, lape_resolver, 2048, max_embed_windows
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = encode_batch(tokens.to(device), pos.to(device), lape.to(device), desc.to(device))
            tok_valid = mask.any(dim=-1).to(device).float().unsqueeze(-1)
            pooled = (z.float() * tok_valid).sum(dim=(0, 1)) / tok_valid.sum().clamp_min(1.0)
            embs.append(pooled.cpu().numpy())

    del model
    torch.cuda.empty_cache()
    return rows, np.stack(embs, axis=0)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda")
    data_root = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((data_root / "zoo_metadata.json").read_text())
    all_records = meta["models"]
    val_records = [r for r in all_records if r["split"] == "val"]

    tokenizer = ThetaTokenizer(tokensize=256)
    lape_resolver = LAPEResolver(store=LAPEStore(args.lape_dir, lazy=True), allow_fallback=True)

    all_rows: list[dict] = []
    emb_dict: dict[str, np.ndarray] = {
        "model_ids": np.array([r["model_id"] for r in all_records]),
        "zoos": np.array([r["zoo"] for r in all_records]),
        "splits": np.array([r["split"] for r in all_records]),
    }

    print(f"[1/3] Evaluating Qwen4-Theta from {args.qwen4_ckpt} on {len(val_records)} held-out models...", flush=True)
    q4 = Qwen4ThetaModel.from_pretrained(args.qwen4_ckpt).to(device)
    q4_params = q4.parameter_summary()
    rows_q4, emb_q4 = eval_qwen4_model(
        q4, val_records, all_records, data_root, tokenizer, lape_resolver,
        args.max_val_windows, args.max_embed_windows, args.refine_steps, args.refine_lr, device,
    )
    all_rows.extend(rows_q4)
    emb_dict["qwen4_theta_1.5b"] = emb_q4
    del q4
    torch.cuda.empty_cache()

    for tag, path in [("theta-200M", args.theta_200m), ("theta-1B", args.theta_1b)]:
        if Path(path).is_dir():
            print(f"[Bench] Evaluating official {tag} from {path}...", flush=True)
            rows_t, emb_t = eval_official_theta(
                path, tag, val_records, all_records, data_root, tokenizer, lape_resolver,
                args.max_val_windows, args.max_embed_windows, args.refine_steps, args.refine_lr, device,
            )
            all_rows.extend(rows_t)
            emb_dict[tag.replace("-", "_")] = emb_t

    # Aggregate summary per model
    summary = {}
    for m_name in sorted({r["model"] for r in all_rows}):
        sub = [r for r in all_rows if r["model"] == m_name]
        summary[m_name] = {
            "n_val_models": len(sub),
            "mean_raw_r2": round(float(np.mean([r["raw_r2"] for r in sub])), 4),
            "mean_ref10_r2": round(float(np.mean([r["ref10_r2"] for r in sub])), 4),
            "mean_ref20_r2": round(float(np.mean([r["ref20_r2"] for r in sub])), 4),
            "mean_raw_mse": round(float(np.mean([r["raw_mse"] for r in sub])), 6),
            "mean_ref20_mse": round(float(np.mean([r["ref20_mse"] for r in sub])), 6),
            "mean_ms_per_window": round(float(np.mean([r["ms_per_window"] for r in sub])), 2),
            "peak_vram_gb": max(r["peak_vram_gb"] for r in sub),
        }

    print("\n=== Pillar 1 Head-to-Head Summary (Held-Out Unseen Models) ===")
    for k, v in summary.items():
        print(f"  {k:18s} | raw R2={v['mean_raw_r2']:+.4f} -> ref10={v['mean_ref10_r2']:+.4f} -> ref20={v['mean_ref20_r2']:+.4f} | {v['mean_ms_per_window']:.1f} ms/win | peak={v['peak_vram_gb']:.2f} GB")

    (out_dir / "pillar1_head_to_head.json").write_text(
        json.dumps({"qwen4_params": q4_params, "summary": summary, "per_model": all_rows}, indent=2) + "\n"
    )
    with (out_dir / "pillar1_head_to_head.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    np.savez_compressed(out_dir / "pillar1_weight_embeddings.npz", **emb_dict)
    print(f"[Saved] {out_dir / 'pillar1_head_to_head.json'} & pillar1_weight_embeddings.npz")


if __name__ == "__main__":
    main()
