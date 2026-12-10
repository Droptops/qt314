#!/usr/bin/env python3
"""Comprehensive 6-Task Practical Utility Benchmark for Qwen4-Theta-1.5B-v2.1.

Tests whether Qwen4-Theta-1.5B-v2.1 is genuinely useful on real downstream weight-space
tasks compared against BOTH simple analytical weight-stats baselines AND official
Weight Space Labs reference models (theta-200M, theta-1B):

  1. Blind Backbone-Only Task Fingerprinting (ResNet-18 CIFAR-10 vs CIFAR-100, fc stripped!)
  2. Zero-Data Real CIFAR-10 Accuracy & Epoch Prediction (strict unseen trajectories + LOTO CV)
  3. Model Provenance / Training Trajectory Lineage Retrieval (Recall@1, MRR)
  4. Supply-Chain Weight Tampering / Backdoor / Pruning Detection (ROC-AUC)
  5. Real CIFAR-10 Functional Evaluation: Full-Model Reconstruction, Denoising & Latent Merging
  6. Long-Context Weight-Window Scaling (T = 1024..8192 ms & Peak VRAM vs dense theta-1B)
"""

from __future__ import annotations

import copy
import gc
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from safetensors.torch import load_file
from scipy.stats import kurtosis, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torchvision import transforms

from qwen4_theta import (
    LAPEResolver,
    LAPEStore,
    Qwen4ThetaModel,
    ThetaTokenizer,
    attach_signals,
    make_windows,
)
from qwen4_theta.data import batch_standardized_mse_loss

# ---------------------------------------------------------------------------
# Helpers: CIFAR-10 ResNet-18 Evaluator & Analytical Weight-Stats Baseline
# ---------------------------------------------------------------------------


def build_cifar_resnet18(sd: dict[str, torch.Tensor]) -> nn.Module:
    m = torchvision.models.resnet18(num_classes=10)
    if sd["conv1.weight"].shape[-1] == 3:
        m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()
    m.load_state_dict(sd, strict=True)
    return m


def make_cifar10_loader(data_dir: Path, n_samples: int = 2000, batch_size: int = 256):
    tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )
    ds = torchvision.datasets.CIFAR10(root=str(data_dir), train=False, download=True, transform=tf)
    if n_samples < len(ds):
        ds = torch.utils.data.Subset(ds, range(n_samples))
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)


@torch.inference_mode()
def eval_resnet18_cifar10(
    sd: dict[str, torch.Tensor],
    loader,
    device: torch.device,
    ref_logits: torch.Tensor | None = None,
) -> dict[str, Any]:
    m = build_cifar_resnet18(sd).to(device).eval()
    correct = 0
    total = 0
    all_logits = []
    for x, y in loader:
        logits = m(x.to(device))
        all_logits.append(logits.cpu())
        correct += (logits.argmax(dim=1).cpu() == y).sum().item()
        total += len(y)
    logits_cat = torch.cat(all_logits, dim=0)
    out: dict[str, Any] = {"acc_pct": round(100.0 * correct / max(total, 1), 2)}
    if ref_logits is not None:
        p = F.softmax(ref_logits.float(), dim=-1)
        log_q = F.log_softmax(logits_cat.float(), dim=-1)
        kl = F.kl_div(log_q, p, reduction="batchmean").item()
        agree = (logits_cat.argmax(dim=1) == ref_logits.argmax(dim=1)).float().mean().item()
        out["kl_to_clean"] = round(float(kl), 4)
        out["pred_agreement_pct"] = round(100.0 * float(agree), 2)
    return out, logits_cat


def extract_epoch(path_str: str) -> int:
    m = re.search(r"epoch_(\d+)", path_str)
    return int(m.group(1)) if m else 0


def weight_stats_features(sd: dict[str, torch.Tensor], strip_head: bool = False) -> np.ndarray:
    """Simple zero-ML 18-dim analytical feature vector of parameter statistics."""
    vals = []
    layer_stds = []
    layer_l2s = []
    bn_means = []
    bn_vars = []
    for k, t in sd.items():
        if strip_head and (k.startswith("fc.") or k.startswith("head.")):
            continue
        if not torch.is_tensor(t) or not t.is_floating_point() or t.numel() == 0:
            continue
        arr = t.detach().float().cpu().numpy().ravel()
        if "running_mean" in k:
            bn_means.append(float(np.abs(arr).mean()))
            continue
        if "running_var" in k:
            bn_vars.append(float(arr.mean()))
            continue
        if t.ndim >= 2:
            layer_stds.append(float(arr.std()))
            layer_l2s.append(float(np.linalg.norm(arr)))
            # Subsample deterministically for global distribution stats
            step = max(1, len(arr) // 4096)
            vals.append(arr[::step])
    flat = np.concatenate(vals) if vals else np.zeros(1, dtype=np.float32)
    zero_frac = float((np.abs(flat) < 1e-6).mean())
    q = np.quantile(np.abs(flat), [0.25, 0.5, 0.75, 0.90, 0.99])
    ls = np.array(layer_stds or [0.0], dtype=np.float64)
    ll = np.array(layer_l2s or [0.0], dtype=np.float64)
    return np.array(
        [
            float(flat.mean()),
            float(flat.std()),
            float(np.abs(flat).mean()),
            float(kurtosis(flat, fisher=True)) if len(flat) > 10 else 0.0,
            zero_frac,
            float(q[0]),
            float(q[1]),
            float(q[2]),
            float(q[3]),
            float(q[4]),
            float(ls.mean()),
            float(ls.std()),
            float(ls[0]) if len(ls) else 0.0,
            float(ls[-1]) if len(ls) else 0.0,
            float(ll.mean()),
            float(ll.max()),
            float(np.mean(bn_means)) if bn_means else 0.0,
            float(np.mean(bn_vars)) if bn_vars else 0.0,
        ],
        dtype=np.float64,
    )


def flat_weight_vector(sd: dict[str, torch.Tensor], max_elems: int = 200_000, strip_head: bool = False) -> np.ndarray:
    """Deterministic strided raw-weight fingerprint for raw cosine baseline."""
    parts = []
    for k in sorted(sd.keys()):
        if strip_head and (k.startswith("fc.") or k.startswith("head.")):
            continue
        t = sd[k]
        if not torch.is_tensor(t) or not t.is_floating_point() or t.numel() == 0:
            continue
        if "running_" in k:
            continue
        parts.append(t.detach().float().cpu().reshape(-1))
    cat = torch.cat(parts)
    stride = max(1, cat.numel() // max_elems)
    v = cat[::stride].numpy().astype(np.float32)
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-12)


# ---------------------------------------------------------------------------
# Unified Autoencoder Wrapper (Supports Qwen4-Theta & Official Theta)
# ---------------------------------------------------------------------------


class AEWrapper:
    def __init__(self, kind: str, model_dir: str, device: torch.device) -> None:
        self.kind = kind  # "qwen4" or "theta"
        self.device = device
        if kind == "qwen4":
            self.model = Qwen4ThetaModel.from_pretrained(model_dir).to(device=device, dtype=torch.bfloat16).eval()
        else:
            from theta import ThetaModel

            self.model = ThetaModel.from_pretrained(model_dir).to(device).eval()
            self.ae = self.model.autoencoder
            self.ae_dtype = self.ae.encoder.output_layer.weight.dtype
        for p in self.model.parameters():
            p.requires_grad_(False)

    def encode(self, tokens, pos, lape, desc) -> torch.Tensor:
        if self.kind == "qwen4":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self.model.encode(tokens, pos, lape, sample=False)
        sig_map = {"lape": lape, "description": desc}
        enc_sigs = {k: sig_map[k] for k in self.ae._signal_names("encoder") if k in sig_map}
        prepared = self.ae._prepare_signals(enc_sigs, "encoder", tokens.shape[0])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.ae.encoder(tokens.to(self.ae_dtype), pos, self.ae._conditions("encoder", prepared))
            if self.ae.sampler is not None:
                z = self.ae.sampler(z)
            return z

    def decode(self, z, pos, lape, desc) -> torch.Tensor:
        if self.kind == "qwen4":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self.model.decode(z.to(torch.bfloat16), pos, lape, description=desc)
        sig_map = {"lape": lape, "description": desc}
        dec_sigs = {k: sig_map[k] for k in self.ae._signal_names("decoder") if k in sig_map}
        prepared = self.ae._prepare_signals(dec_sigs, "decoder", z.shape[0])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.ae.decoder(z.to(self.ae_dtype), pos, self.ae._conditions("decoder", prepared))

    def prep_windows(
        self,
        sd: dict[str, torch.Tensor],
        tokenizer: ThetaTokenizer,
        lape_resolver: LAPEResolver,
        window_size: int = 2048,
        max_windows: int | None = None,
    ):
        lape_dict = lape_resolver.resolve(sd)
        windows = make_windows(sd, tokenizer, window_size=window_size)
        if max_windows is not None and len(windows) > max_windows:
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

    @torch.no_grad()
    def embed_and_recon_metrics(
        self,
        sd: dict[str, torch.Tensor],
        tokenizer: ThetaTokenizer,
        lape_resolver: LAPEResolver,
        max_windows: int = 8,
    ) -> tuple[np.ndarray, dict[str, float]]:
        tokens, mask, pos, lape, desc = self.prep_windows(sd, tokenizer, lape_resolver, 2048, max_windows)
        t_dev = tokens.to(self.device)
        m_dev = mask.to(self.device)
        p_dev = pos.to(self.device)
        l_dev = lape.to(self.device)
        d_dev = desc.to(self.device)
        z = self.encode(t_dev, p_dev, l_dev, d_dev)
        recon = self.decode(z, p_dev, l_dev, d_dev)
        _, metrics = batch_standardized_mse_loss(recon, t_dev, m_dev)
        tok_valid = m_dev.any(dim=-1).float().unsqueeze(-1)
        pooled = (z.float() * tok_valid).sum(dim=(0, 1)) / tok_valid.sum().clamp_min(1.0)
        return pooled.cpu().numpy(), {
            "raw_mse": float(metrics["raw_mse"]),
            "std_mse": float(metrics["std_mse"]),
            "weight_r2": float(metrics["weight_r2"]),
        }

    def reconstruct_full_state_dict(
        self,
        sd: dict[str, torch.Tensor],
        tokenizer: ThetaTokenizer,
        lape_resolver: LAPEResolver,
        refine_steps: int = 0,
        refine_lr: float = 5e-2,
        batch_size: int = 6,
        preserve_bn_buffers: bool = True,
        z_override: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, float]]:
        """Encode + decode 100% of windows in sd and detokenize back into a runnable PyTorch state_dict."""
        tokens, mask, pos, lape, desc = self.prep_windows(sd, tokenizer, lape_resolver, 2048, max_windows=None)
        n_win = tokens.shape[0]
        zs_out = []
        recons_out = []
        for s in range(0, n_win, batch_size):
            e = min(n_win, s + batch_size)
            tb = tokens[s:e].to(self.device)
            mb = mask[s:e].to(self.device)
            pb = pos[s:e].to(self.device)
            lb = lape[s:e].to(self.device)
            db = desc[s:e].to(self.device)
            if z_override is not None:
                zb = z_override[s:e].to(self.device)
            else:
                with torch.no_grad():
                    zb = self.encode(tb, pb, lb, db)
            if refine_steps > 0 and z_override is None:
                z_opt = zb.detach().float().clone().requires_grad_(True)
                opt = torch.optim.Adam([z_opt], lr=refine_lr)
                for _ in range(refine_steps):
                    opt.zero_grad(set_to_none=True)
                    pred = self.decode(z_opt, pb, lb, db)
                    loss, _ = batch_standardized_mse_loss(pred, tb, mb)
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    zb = z_opt.detach()
                    rb = self.decode(zb, pb, lb, db)
            else:
                with torch.no_grad():
                    rb = self.decode(zb, pb, lb, db)
            zs_out.append(zb.detach().cpu())
            recons_out.append(rb.detach().float().cpu())

        z_all = torch.cat(zs_out, dim=0)
        recon_all = torch.cat(recons_out, dim=0)
        _, metrics = batch_standardized_mse_loss(recon_all, tokens, mask)

        # Flatten windows back to full token stream and detokenize losslessly
        flat_tokens = recon_all.reshape(-1, recon_all.shape[-1])
        flat_mask = mask.reshape(-1, mask.shape[-1])
        flat_pos = pos.reshape(-1, pos.shape[-1])
        sd_recon = tokenizer.detokenize(flat_tokens, flat_mask, flat_pos, sd)
        if preserve_bn_buffers:
            for k, v in sd.items():
                if "running_mean" in k or "running_var" in k or "num_batches_tracked" in k:
                    sd_recon[k] = v.clone()
        return sd_recon, z_all, {
            "full_weight_r2": round(float(metrics["weight_r2"]), 4),
            "full_raw_mse": round(float(metrics["raw_mse"]), 6),
            "num_windows": int(n_win),
        }

    def unload(self) -> None:
        del self.model
        if hasattr(self, "ae"):
            del self.ae
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Benchmark Runners
# ---------------------------------------------------------------------------


def loto_classification(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    """Leave-One-Trajectory-Out logistic regression & 1-NN cosine classification."""
    unique_g = sorted(set(groups.tolist()))
    lr_preds = np.zeros_like(y)
    lr_probs = np.zeros(len(y), dtype=np.float64)
    knn_preds = np.zeros_like(y)
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    for g in unique_g:
        te = groups == g
        tr = ~te
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X[tr])
        Xte = scaler.transform(X[te])
        clf = LogisticRegression(C=1.0, max_iter=1000)
        clf.fit(Xtr, y[tr])
        lr_preds[te] = clf.predict(Xte)
        lr_probs[te] = clf.predict_proba(Xte)[:, 1]
        # 1-NN cosine
        sims = Xn[te] @ Xn[tr].T
        knn_preds[te] = y[tr][sims.argmax(axis=1)]
    return {
        "loto_linear_acc_pct": round(100.0 * float(accuracy_score(y, lr_preds)), 2),
        "loto_linear_auc": round(float(roc_auc_score(y, lr_probs)), 4),
        "loto_1nn_cos_acc_pct": round(100.0 * float(accuracy_score(y, knn_preds)), 2),
    }


def loto_regression(X: np.ndarray, y: np.ndarray, groups: np.ndarray, alpha: float = 10.0) -> dict[str, float]:
    """Leave-One-Trajectory-Out Ridge regression (zero trajectory leakage)."""
    unique_g = sorted(set(groups.tolist()))
    preds = np.zeros(len(y), dtype=np.float64)
    for g in unique_g:
        te = groups == g
        tr = ~te
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X[tr])
        Xte = scaler.transform(X[te])
        reg = Ridge(alpha=alpha)
        reg.fit(Xtr, y[tr])
        preds[te] = reg.predict(Xte)
    rho = float(spearmanr(y, preds).statistic)
    mae = float(np.abs(y - preds).mean())
    ss_res = float(((y - preds) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return {"spearman_rho": round(rho, 4), "mae": round(mae, 3), "r2": round(r2, 4)}


def trajectory_lineage_retrieval(X: np.ndarray, trajectories: list[str], zoos: list[str]) -> dict[str, Any]:
    """Within each zoo, query each checkpoint and retrieve nearest other checkpoint from SAME trajectory."""
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    by_zoo: dict[str, dict[str, float]] = {}
    all_r1 = []
    all_mrr = []
    for zoo in sorted(set(zoos)):
        idx = [i for i, z in enumerate(zoos) if z == zoo]
        r1s = []
        mrrs = []
        for qi in idx:
            others = [j for j in idx if j != qi]
            if not any(trajectories[j] == trajectories[qi] for j in others):
                continue
            sims = [(float(Xn[qi] @ Xn[j]), j) for j in others]
            sims.sort(key=lambda x: x[0], reverse=True)
            hit1 = 1.0 if trajectories[sims[0][1]] == trajectories[qi] else 0.0
            rank = next(r + 1 for r, (_, j) in enumerate(sims) if trajectories[j] == trajectories[qi])
            r1s.append(hit1)
            mrrs.append(1.0 / rank)
            all_r1.append(hit1)
            all_mrr.append(1.0 / rank)
        by_zoo[zoo] = {
            "recall_at_1_pct": round(100.0 * float(np.mean(r1s)), 2),
            "mrr": round(float(np.mean(mrrs)), 4),
            "n_queries": len(r1s),
        }
    return {
        "overall_recall_at_1_pct": round(100.0 * float(np.mean(all_r1)), 2),
        "overall_mrr": round(float(np.mean(all_mrr)), 4),
        "by_zoo": by_zoo,
    }


def apply_tampering(sd: dict[str, torch.Tensor], attack: str, seed: int = 42) -> dict[str, torch.Tensor]:
    rng = torch.Generator().manual_seed(seed)
    out = {k: v.clone() for k, v in sd.items()}
    weight_keys = [k for k, v in out.items() if torch.is_tensor(v) and v.is_floating_point() and v.ndim >= 2]
    if attack == "gauss_0.005":
        for k in weight_keys:
            out[k] = out[k] + torch.randn(out[k].shape, generator=rng, dtype=out[k].dtype) * 0.005
    elif attack == "gauss_0.02":
        for k in weight_keys:
            out[k] = out[k] + torch.randn(out[k].shape, generator=rng, dtype=out[k].dtype) * 0.02
    elif attack == "rank1_trojan":
        # Localized rank-1 weight delta on late layers (mimics stealthy trojan patch)
        target_keys = weight_keys[-min(4, len(weight_keys)) :]
        for k in target_keys:
            w = out[k]
            flat = w.reshape(w.shape[0], -1)
            u = torch.randn((flat.shape[0], 1), generator=rng, dtype=w.dtype)
            v = torch.randn((1, flat.shape[1]), generator=rng, dtype=w.dtype)
            u = u / u.norm().clamp_min(1e-8)
            v = v / v.norm().clamp_min(1e-8)
            delta = (u @ v) * (flat.norm() * 0.35)
            out[k] = (flat + delta).reshape(w.shape)
    elif attack == "prune_30pct":
        for k in weight_keys:
            w = out[k]
            thr = torch.quantile(w.abs().float(), 0.30)
            out[k] = torch.where(w.abs() >= thr, w, torch.zeros_like(w))
    elif attack == "scale_1.05x":
        for k in weight_keys:
            out[k] = out[k] * 1.05
    else:
        raise ValueError(attack)
    return out


def benchmark_long_context(
    qwen4_dir: str,
    theta200_dir: str,
    theta1b_dir: str,
    device: torch.device,
) -> dict[str, Any]:
    """Measure encode+decode latency & VRAM across sequence lengths T=1024..8192."""
    lengths = [1024, 2048, 4096, 8192]
    results: dict[str, Any] = {}
    specs = [
        ("qwen4_theta_1.5b_v21", "qwen4", qwen4_dir),
        ("theta_200M", "theta", theta200_dir),
        ("theta_1B", "theta", theta1b_dir),
    ]
    for name, kind, mdir in specs:
        wrapper = AEWrapper(kind, mdir, device)
        row: dict[str, Any] = {}
        for T in lengths:
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                tokens = torch.randn(1, T, 256, device=device, dtype=torch.bfloat16) * 0.05
                pos = torch.zeros(1, T, 3, device=device, dtype=torch.int32)
                pos[0, :, 1] = torch.arange(T, device=device, dtype=torch.int32)
                lape = torch.randn(1, T, 512, device=device, dtype=torch.bfloat16) * 0.1
                desc = torch.zeros(1, 512, device=device, dtype=torch.bfloat16)
                # Warmup
                with torch.no_grad():
                    z = wrapper.encode(tokens, pos, lape, desc)
                    _ = wrapper.decode(z, pos, lape, desc)
                torch.cuda.synchronize(device)
                times = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        z = wrapper.encode(tokens, pos, lape, desc)
                        _ = wrapper.decode(z, pos, lape, desc)
                    torch.cuda.synchronize(device)
                    times.append((time.perf_counter() - t0) * 1000.0)
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                row[str(T)] = {
                    "ms": round(float(np.median(times)), 2),
                    "tok_per_s": round(float(T / (np.median(times) / 1000.0)), 1),
                    "peak_vram_gb": round(float(peak_gb), 2),
                }
            except Exception as exc:
                row[str(T)] = {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}
        results[name] = row
        wrapper.unload()
    return results


# ---------------------------------------------------------------------------
# Main Suite
# ---------------------------------------------------------------------------


def main() -> None:
    t_suite = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    home = Path.home()
    data_root = home / "qt314/data/eval_zoo"
    cifar_dir = home / "qt314/data/cifar10"
    qwen4_dir = str(home / "qt314/runs/qwen4_theta_1.5b_h100_v21/final")
    theta200_dir = str(home / "models/theta-200M")
    theta1b_dir = str(home / "models/theta-1B")
    lape_dir = home / "models/theta-200M/preprocessing"
    out_path = home / "qt314/results/qwen4_theta_v21_utility_bench.json"

    meta = json.loads((data_root / "zoo_metadata.json").read_text())["models"]
    tokenizer = ThetaTokenizer(tokensize=256)
    lape_resolver = LAPEResolver(store=LAPEStore(lape_dir, lazy=True), allow_fallback=True)

    # Load precomputed 64-model embeddings from Pillar 1
    p1 = np.load(home / "qt314/results/pillar1_weight_embeddings.npz", allow_pickle=True)
    p1_v21 = np.load(home / "qt314/results/pillar1_weight_embeddings_v21.npz", allow_pickle=True)
    emb_64 = {
        "qwen4_theta_1.5b_v21": p1_v21["qwen4_theta_1_5b_v21"].astype(np.float64),
        "theta_200M": p1["theta_200M"].astype(np.float64),
        "theta_1B": p1["theta_1B"].astype(np.float64),
    }

    report: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "num_checkpoints": len(meta),
    }

    # -----------------------------------------------------------------------
    # Pre-pass: Analytical weight stats + raw cosine vectors + REAL CIFAR-10 accuracies
    # -----------------------------------------------------------------------
    print("[0/6] Computing analytical weight stats, raw weight vectors & real CIFAR-10 accuracies...", flush=True)
    cifar_loader = make_cifar10_loader(cifar_dir, n_samples=2000, batch_size=256)
    stats_all = []
    raw_vecs_all = []
    epochs_all = []
    zoos_all = []
    trajs_all = []
    r10_idx = []
    r10_accs = []
    r18_both_idx = []
    r18_both_y = []
    r18_both_trajs = []
    r18_stripped_stats = []
    r18_stripped_raw = []

    for i, rec in enumerate(meta):
        sd = load_file(str(data_root / rec["path"]))
        stats_all.append(weight_stats_features(sd, strip_head=False))
        raw_vecs_all.append(flat_weight_vector(sd, strip_head=False))
        epochs_all.append(extract_epoch(rec["path"]))
        zoos_all.append(rec["zoo"])
        trajs_all.append(rec["trajectory"])
        if rec["zoo"] == "resnet18-cifar10":
            res_acc, _ = eval_resnet18_cifar10(sd, cifar_loader, device)
            r10_idx.append(i)
            r10_accs.append(res_acc["acc_pct"])
        if rec["zoo"] in ("resnet18-cifar10", "resnet18-cifar100"):
            r18_both_idx.append(i)
            r18_both_y.append(0 if rec["zoo"] == "resnet18-cifar10" else 1)
            r18_both_trajs.append(rec["trajectory"])
            r18_stripped_stats.append(weight_stats_features(sd, strip_head=True))
            r18_stripped_raw.append(flat_weight_vector(sd, strip_head=True))

    stats_64 = np.stack(stats_all, axis=0)
    epochs_64 = np.array(epochs_all, dtype=np.float64)
    trajs_64 = np.array(trajs_all)
    r10_accs_arr = np.array(r10_accs, dtype=np.float64)
    print(f"  Real CIFAR-10 acc range across 24 ResNet-18 checkpoints: {r10_accs_arr.min():.1f}% .. {r10_accs_arr.max():.1f}%", flush=True)

    # -----------------------------------------------------------------------
    # BENCHMARK 1: Blind Backbone-Only Task Fingerprinting (fc STRIPPED!)
    # -----------------------------------------------------------------------
    print("[1/6] Running Benchmark 1: Blind Backbone-Only Task Fingerprinting (ResNet-18 C10 vs C100, fc stripped)...", flush=True)
    y_r18 = np.array(r18_both_y, dtype=np.int64)
    g_r18 = np.array(r18_both_trajs)
    b1: dict[str, Any] = {
        "n_models": len(r18_both_idx),
        "n_trajectories": len(set(r18_both_trajs)),
        "analytical_weight_stats_18d": loto_classification(np.stack(r18_stripped_stats), y_r18, g_r18),
        "raw_weight_cosine_200k": loto_classification(np.stack(r18_stripped_raw), y_r18, g_r18),
    }

    # Encode stripped backbones with Qwen4-Theta-1.5B-v2.1 and Theta-200M
    qwen4 = AEWrapper("qwen4", qwen4_dir, device)
    q4_strip_embs = []
    for idx in r18_both_idx:
        sd = load_file(str(data_root / meta[idx]["path"]))
        sd_bb = {k: v for k, v in sd.items() if not k.startswith("fc.")}
        e, _ = qwen4.embed_and_recon_metrics(sd_bb, tokenizer, lape_resolver, max_windows=8)
        q4_strip_embs.append(e)
    b1["qwen4_theta_1.5b_v21_backbone_only"] = loto_classification(np.stack(q4_strip_embs), y_r18, g_r18)

    # Also evaluate Benchmark 4 (Tampering) & Benchmark 5 (Functional CIFAR-10) while Qwen4 is loaded!
    print("[4/6] Running Benchmark 4 (Qwen4-Theta): Supply-Chain Tampering / Backdoor / Pruning Detection...", flush=True)
    val_records = [m for m in meta if m["split"] == "val"]
    attacks = ["gauss_0.005", "gauss_0.02", "rank1_trojan", "prune_30pct", "scale_1.05x"]
    clean_q4 = {}
    clean_stats = {}
    for rec in val_records:
        sd = load_file(str(data_root / rec["path"]))
        e, met = qwen4.embed_and_recon_metrics(sd, tokenizer, lape_resolver, max_windows=8)
        clean_q4[rec["model_id"]] = (e, met)
        clean_stats[rec["model_id"]] = weight_stats_features(sd)

    b4_q4: dict[str, Any] = {}
    b4_stats: dict[str, Any] = {}
    for atk in attacks:
        y_true = []
        mse_scores = []
        r2_scores = []
        lat_shift_scores = []
        stat_l2_scores = []
        for idx_r, rec in enumerate(val_records):
            sd = load_file(str(data_root / rec["path"]))
            e_c, met_c = clean_q4[rec["model_id"]]
            st_c = clean_stats[rec["model_id"]]
            # Clean entry (score relative to clean distribution)
            y_true.append(0)
            mse_scores.append(met_c["raw_mse"])
            r2_scores.append(-met_c["weight_r2"])
            # Tampered entry
            sd_t = apply_tampering(sd, atk, seed=100 + idx_r)
            e_t, met_t = qwen4.embed_and_recon_metrics(sd_t, tokenizer, lape_resolver, max_windows=8)
            st_t = weight_stats_features(sd_t)
            y_true.append(1)
            mse_scores.append(met_t["raw_mse"])
            r2_scores.append(-met_t["weight_r2"])
            # Paired delta (paired detection & unpaired raw error)
            cos_shift = 1.0 - float(np.dot(e_c, e_t) / max(np.linalg.norm(e_c) * np.linalg.norm(e_t), 1e-12))
            lat_shift_scores.append(cos_shift)
            stat_l2_scores.append(float(np.linalg.norm(st_t - st_c)))
        # Compute paired mean delta MSE & unpaired ROC-AUC across all 11 val models
        clean_mses = mse_scores[0::2]
        tamp_mses = mse_scores[1::2]
        paired_win = float(np.mean([t > c for c, t in zip(clean_mses, tamp_mses)]))
        b4_q4[atk] = {
            "unpaired_mse_auc": round(float(roc_auc_score(y_true, mse_scores)), 4),
            "unpaired_r2_auc": round(float(roc_auc_score(y_true, r2_scores)), 4),
            "paired_mse_detect_rate_pct": round(100.0 * paired_win, 1),
            "mean_clean_r2": round(float(-np.mean(r2_scores[0::2])), 4),
            "mean_tampered_r2": round(float(-np.mean(r2_scores[1::2])), 4),
            "mean_latent_cos_shift": round(float(np.mean(lat_shift_scores)), 6),
        }
        # Analytical baseline: z-scored deviation of 18-d stats from clean val mean
        clean_st_mat = np.stack([clean_stats[r["model_id"]] for r in val_records])
        mu_st = clean_st_mat.mean(axis=0)
        sd_st = clean_st_mat.std(axis=0) + 1e-6
        y_st = []
        s_st = []
        for idx_r, rec in enumerate(val_records):
            sd = load_file(str(data_root / rec["path"]))
            st_c = clean_stats[rec["model_id"]]
            st_t = weight_stats_features(apply_tampering(sd, atk, seed=100 + idx_r))
            y_st.extend([0, 1])
            s_st.append(float(np.linalg.norm((st_c - mu_st) / sd_st)))
            s_st.append(float(np.linalg.norm((st_t - mu_st) / sd_st)))
        b4_stats[atk] = {
            "unpaired_stats_z_auc": round(float(roc_auc_score(y_st, s_st)), 4),
            "mean_stat_l2_delta": round(float(np.mean(stat_l2_scores)), 5),
        }

    # -----------------------------------------------------------------------
    # BENCHMARK 5 (Qwen4-Theta): Real CIFAR-10 Functional Reconstruction, Denoising & Merging
    # -----------------------------------------------------------------------
    print("[5/6] Running Benchmark 5 (Qwen4-Theta): Real CIFAR-10 Reconstruction, Denoising & Latent Merging...", flush=True)
    # Use held-out val checkpoints model_08/epoch_033 and model_09/epoch_024
    val_r10_recs = [m for m in meta if m["zoo"] == "resnet18-cifar10" and m["split"] == "val"]
    rec_a = [m for m in val_r10_recs if "model_08" in m["path"]][-1]
    rec_b = [m for m in val_r10_recs if "model_09" in m["path"]][-1]
    sd_a = load_file(str(data_root / rec_a["path"]))
    sd_b = load_file(str(data_root / rec_b["path"]))
    full_cifar_loader = make_cifar10_loader(cifar_dir, n_samples=5000, batch_size=256)

    clean_a_eval, logits_a = eval_resnet18_cifar10(sd_a, full_cifar_loader, device)
    clean_b_eval, logits_b = eval_resnet18_cifar10(sd_b, full_cifar_loader, device)

    # Full-model Qwen4-Theta reconstruction (raw & ref20) on model B
    sd_b_q4_raw, z_b_q4, met_b_q4_raw = qwen4.reconstruct_full_state_dict(
        sd_b, tokenizer, lape_resolver, refine_steps=0, preserve_bn_buffers=True
    )
    eval_b_q4_raw, _ = eval_resnet18_cifar10(sd_b_q4_raw, full_cifar_loader, device, ref_logits=logits_b)

    sd_b_q4_ref20, _, met_b_q4_ref20 = qwen4.reconstruct_full_state_dict(
        sd_b, tokenizer, lape_resolver, refine_steps=20, refine_lr=5e-2, preserve_bn_buffers=True
    )
    eval_b_q4_ref20, _ = eval_resnet18_cifar10(sd_b_q4_ref20, full_cifar_loader, device, ref_logits=logits_b)

    # Functional denoising at sigma=0.02 and sigma=0.05
    denoise_q4 = {}
    for sigma in [0.02, 0.05]:
        rng = torch.Generator().manual_seed(777)
        sd_noisy = {k: v.clone() for k, v in sd_b.items()}
        for k, v in sd_noisy.items():
            if v.is_floating_point() and v.ndim >= 2:
                sd_noisy[k] = v + torch.randn(v.shape, generator=rng, dtype=v.dtype) * sigma
        noisy_eval, _ = eval_resnet18_cifar10(sd_noisy, full_cifar_loader, device, ref_logits=logits_b)
        # Weight MSE of noisy vs clean
        w_mse_noisy = float(
            np.mean([(sd_noisy[k].float() - sd_b[k].float()).pow(2).mean().item() for k in sd_b if sd_b[k].ndim >= 2])
        )
        sd_den_raw, _, _ = qwen4.reconstruct_full_state_dict(
            sd_noisy, tokenizer, lape_resolver, refine_steps=0, preserve_bn_buffers=True
        )
        den_eval, _ = eval_resnet18_cifar10(sd_den_raw, full_cifar_loader, device, ref_logits=logits_b)
        w_mse_den = float(
            np.mean([(sd_den_raw[k].float() - sd_b[k].float()).pow(2).mean().item() for k in sd_b if sd_b[k].ndim >= 2])
        )
        denoise_q4[f"sigma_{sigma}"] = {
            "noisy_cifar10_acc_pct": noisy_eval["acc_pct"],
            "noisy_weight_mse": round(w_mse_noisy, 6),
            "qwen4_denoised_cifar10_acc_pct": den_eval["acc_pct"],
            "qwen4_denoised_weight_mse": round(w_mse_den, 6),
        }

    # Latent midpoint merge vs naive weight averaging (model A + model B)
    sd_naive_avg = {
        k: (0.5 * sd_a[k].float() + 0.5 * sd_b[k].float()).to(sd_a[k].dtype) if sd_a[k].is_floating_point() else sd_a[k].clone()
        for k in sd_a
    }
    naive_avg_eval, _ = eval_resnet18_cifar10(sd_naive_avg, full_cifar_loader, device)
    _, z_a_q4, _ = qwen4.reconstruct_full_state_dict(sd_a, tokenizer, lape_resolver, refine_steps=0, preserve_bn_buffers=True)
    z_mid_q4 = 0.5 * (z_a_q4 + z_b_q4)
    sd_mid_q4, _, _ = qwen4.reconstruct_full_state_dict(
        sd_naive_avg, tokenizer, lape_resolver, refine_steps=0, preserve_bn_buffers=True, z_override=z_mid_q4
    )
    mid_q4_eval, _ = eval_resnet18_cifar10(sd_mid_q4, full_cifar_loader, device)

    qwen4.unload()

    # -----------------------------------------------------------------------
    # Now run Theta-200M comparison on Benchmarks 1, 4, and 5!
    # -----------------------------------------------------------------------
    print("[Ref] Running Official Theta-200M comparison on Benchmarks 1, 4 & 5...", flush=True)
    t200 = AEWrapper("theta", theta200_dir, device)

    # Benchmark 1 (Theta-200M stripped backbone)
    t200_strip_embs = []
    for idx in r18_both_idx:
        sd = load_file(str(data_root / meta[idx]["path"]))
        sd_bb = {k: v for k, v in sd.items() if not k.startswith("fc.")}
        e, _ = t200.embed_and_recon_metrics(sd_bb, tokenizer, lape_resolver, max_windows=8)
        t200_strip_embs.append(e)
    b1["theta_200M_backbone_only"] = loto_classification(np.stack(t200_strip_embs), y_r18, g_r18)

    # Benchmark 4 (Theta-200M tampering)
    clean_t200 = {}
    for rec in val_records:
        sd = load_file(str(data_root / rec["path"]))
        clean_t200[rec["model_id"]] = t200.embed_and_recon_metrics(sd, tokenizer, lape_resolver, max_windows=8)
    b4_t200: dict[str, Any] = {}
    for atk in attacks:
        y_true = []
        mse_scores = []
        r2_scores = []
        for idx_r, rec in enumerate(val_records):
            sd = load_file(str(data_root / rec["path"]))
            _, met_c = clean_t200[rec["model_id"]]
            y_true.append(0)
            mse_scores.append(met_c["raw_mse"])
            r2_scores.append(-met_c["weight_r2"])
            sd_t = apply_tampering(sd, atk, seed=100 + idx_r)
            _, met_t = t200.embed_and_recon_metrics(sd_t, tokenizer, lape_resolver, max_windows=8)
            y_true.append(1)
            mse_scores.append(met_t["raw_mse"])
            r2_scores.append(-met_t["weight_r2"])
        paired_win = float(np.mean([t > c for c, t in zip(mse_scores[0::2], mse_scores[1::2])]))
        b4_t200[atk] = {
            "unpaired_mse_auc": round(float(roc_auc_score(y_true, mse_scores)), 4),
            "unpaired_r2_auc": round(float(roc_auc_score(y_true, r2_scores)), 4),
            "paired_mse_detect_rate_pct": round(100.0 * paired_win, 1),
        }

    # Benchmark 5 (Theta-200M full-model CIFAR-10 reconstruction & denoising)
    sd_b_t200_raw, z_b_t200, met_b_t200_raw = t200.reconstruct_full_state_dict(
        sd_b, tokenizer, lape_resolver, refine_steps=0, preserve_bn_buffers=True
    )
    eval_b_t200_raw, _ = eval_resnet18_cifar10(sd_b_t200_raw, full_cifar_loader, device, ref_logits=logits_b)
    sd_b_t200_ref20, _, met_b_t200_ref20 = t200.reconstruct_full_state_dict(
        sd_b, tokenizer, lape_resolver, refine_steps=20, refine_lr=5e-2, preserve_bn_buffers=True
    )
    eval_b_t200_ref20, _ = eval_resnet18_cifar10(sd_b_t200_ref20, full_cifar_loader, device, ref_logits=logits_b)

    for sigma in [0.02, 0.05]:
        rng = torch.Generator().manual_seed(777)
        sd_noisy = {k: v.clone() for k, v in sd_b.items()}
        for k, v in sd_noisy.items():
            if v.is_floating_point() and v.ndim >= 2:
                sd_noisy[k] = v + torch.randn(v.shape, generator=rng, dtype=v.dtype) * sigma
        sd_den_t200, _, _ = t200.reconstruct_full_state_dict(
            sd_noisy, tokenizer, lape_resolver, refine_steps=0, preserve_bn_buffers=True
        )
        den_eval_t200, _ = eval_resnet18_cifar10(sd_den_t200, full_cifar_loader, device, ref_logits=logits_b)
        w_mse_den_t200 = float(
            np.mean([(sd_den_t200[k].float() - sd_b[k].float()).pow(2).mean().item() for k in sd_b if sd_b[k].ndim >= 2])
        )
        denoise_q4[f"sigma_{sigma}"]["theta_200M_denoised_cifar10_acc_pct"] = den_eval_t200["acc_pct"]
        denoise_q4[f"sigma_{sigma}"]["theta_200M_denoised_weight_mse"] = round(w_mse_den_t200, 6)

    _, z_a_t200, _ = t200.reconstruct_full_state_dict(sd_a, tokenizer, lape_resolver, refine_steps=0, preserve_bn_buffers=True)
    sd_mid_t200, _, _ = t200.reconstruct_full_state_dict(
        sd_naive_avg, tokenizer, lape_resolver, refine_steps=0, preserve_bn_buffers=True, z_override=0.5 * (z_a_t200 + z_b_t200)
    )
    mid_t200_eval, _ = eval_resnet18_cifar10(sd_mid_t200, full_cifar_loader, device)
    t200.unload()

    # -----------------------------------------------------------------------
    # BENCHMARK 2: Zero-Data Real CIFAR-10 Accuracy & Training Epoch Prediction
    # -----------------------------------------------------------------------
    print("[2/6] Running Benchmark 2: Zero-Data CIFAR-10 Accuracy & Epoch Prediction...", flush=True)
    r10_trajs = trajs_64[r10_idx]
    b2_cifar10_acc = {
        "n_checkpoints": len(r10_idx),
        "acc_range_pct": [round(float(r10_accs_arr.min()), 2), round(float(r10_accs_arr.max()), 2)],
        "analytical_weight_stats_18d": loto_regression(stats_64[r10_idx], r10_accs_arr, r10_trajs),
        "qwen4_theta_1.5b_v21": loto_regression(emb_64["qwen4_theta_1.5b_v21"][r10_idx], r10_accs_arr, r10_trajs),
        "theta_200M": loto_regression(emb_64["theta_200M"][r10_idx], r10_accs_arr, r10_trajs),
        "theta_1B": loto_regression(emb_64["theta_1B"][r10_idx], r10_accs_arr, r10_trajs),
    }
    b2_epoch = {}
    for zoo in sorted(set(zoos_all)):
        z_idx = [i for i, z in enumerate(zoos_all) if z == zoo]
        b2_epoch[zoo] = {
            "analytical_weight_stats_18d": loto_regression(stats_64[z_idx], epochs_64[z_idx], trajs_64[z_idx]),
            "qwen4_theta_1.5b_v21": loto_regression(emb_64["qwen4_theta_1.5b_v21"][z_idx], epochs_64[z_idx], trajs_64[z_idx]),
            "theta_200M": loto_regression(emb_64["theta_200M"][z_idx], epochs_64[z_idx], trajs_64[z_idx]),
            "theta_1B": loto_regression(emb_64["theta_1B"][z_idx], epochs_64[z_idx], trajs_64[z_idx]),
        }

    # -----------------------------------------------------------------------
    # BENCHMARK 3: Model Provenance / Lineage Attribution (Same-Trajectory Retrieval)
    # -----------------------------------------------------------------------
    print("[3/6] Running Benchmark 3: Model Provenance / Lineage Attribution...", flush=True)
    # Note: raw_weight_cosine must be computed per-zoo since dims differ across architectures
    raw_by_zoo = {}
    all_raw_r1, all_raw_mrr = [], []
    for zoo in sorted(set(zoos_all)):
        z_idx = [i for i, z in enumerate(zoos_all) if z == zoo]
        min_d = min(len(raw_vecs_all[i]) for i in z_idx)
        mat = np.stack([raw_vecs_all[i][:min_d] for i in z_idx])
        res_z = trajectory_lineage_retrieval(mat, [trajs_all[i] for i in z_idx], [zoo] * len(z_idx))
        raw_by_zoo[zoo] = res_z["by_zoo"][zoo]
        all_raw_r1.extend([res_z["overall_recall_at_1_pct"]] * res_z["by_zoo"][zoo]["n_queries"])
        all_raw_mrr.extend([res_z["overall_mrr"]] * res_z["by_zoo"][zoo]["n_queries"])

    b3 = {
        "raw_weight_cosine": {
            "overall_recall_at_1_pct": round(float(np.mean(all_raw_r1)), 2),
            "overall_mrr": round(float(np.mean(all_raw_mrr)), 4),
            "by_zoo": raw_by_zoo,
        },
        "analytical_weight_stats_18d": trajectory_lineage_retrieval(
            StandardScaler().fit_transform(stats_64), trajs_all, zoos_all
        ),
        "qwen4_theta_1.5b_v21": trajectory_lineage_retrieval(emb_64["qwen4_theta_1.5b_v21"], trajs_all, zoos_all),
        "theta_200M": trajectory_lineage_retrieval(emb_64["theta_200M"], trajs_all, zoos_all),
        "theta_1B": trajectory_lineage_retrieval(emb_64["theta_1B"], trajs_all, zoos_all),
    }

    # -----------------------------------------------------------------------
    # BENCHMARK 6: Long-Context Weight-Window Scaling (T = 1024..8192)
    # -----------------------------------------------------------------------
    print("[6/6] Running Benchmark 6: Long-Context Scaling (T=1024..8192 vs theta-200M & theta-1B)...", flush=True)
    b6 = benchmark_long_context(qwen4_dir, theta200_dir, theta1b_dir, device)

    report["benchmark_1_backbone_task_fingerprinting"] = b1
    report["benchmark_2_zero_data_accuracy_and_epoch"] = {
        "cifar10_real_accuracy_prediction": b2_cifar10_acc,
        "epoch_regression_by_zoo": b2_epoch,
    }
    report["benchmark_3_trajectory_lineage_retrieval"] = b3
    report["benchmark_4_tampering_detection"] = {
        "qwen4_theta_1.5b_v21": b4_q4,
        "theta_200M": b4_t200,
        "analytical_weight_stats_18d": b4_stats,
    }
    report["benchmark_5_real_cifar10_functional"] = {
        "eval_images": 5000,
        "model_a": {"path": rec_a["path"], **clean_a_eval},
        "model_b_clean": {"path": rec_b["path"], **clean_b_eval},
        "full_reconstruction_model_b": {
            "qwen4_theta_raw": {**met_b_q4_raw, **eval_b_q4_raw},
            "qwen4_theta_ref20": {**met_b_q4_ref20, **eval_b_q4_ref20},
            "theta_200M_raw": {**met_b_t200_raw, **eval_b_t200_raw},
            "theta_200M_ref20": {**met_b_t200_ref20, **eval_b_t200_ref20},
        },
        "denoising_model_b": denoise_q4,
        "model_merging_a_plus_b": {
            "naive_weight_average": naive_avg_eval,
            "qwen4_theta_latent_midpoint": mid_q4_eval,
            "theta_200M_latent_midpoint": mid_t200_eval,
        },
    }
    report["benchmark_6_long_context_scaling"] = b6
    report["total_runtime_s"] = round(time.perf_counter() - t_suite, 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== ALL 6 BENCHMARKS COMPLETE IN {report['total_runtime_s']}s ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
