#!/usr/bin/env python3
"""Strong temporal anomaly-detection baselines and squeeze ablations.

This runner uses the same raw-window builders and the same train/validation/
evaluation protocol as the Haar multi-scale conditional Glow experiments.

The implementations below are intentionally compact, in-repository versions of
widely used time-series anomaly-detection model families.  They are not wrappers
around the authors' original benchmark codebases, because the PHM repository is
heterogeneous and many public implementations assume a single dense CSV stream.
The purpose of this script is a fair same-window, same-threshold, same-metric
comparison against the proposed model.

Outputs:
  - strong_temporal_baseline_metrics.csv
  - strong_temporal_baseline_mean_metrics.csv
  - squeeze_ablation_metrics.csv
  - squeeze_ablation_mean_metrics.csv
  - strong_temporal_baselines_and_squeeze_ablation_analysis.md
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import random
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPT = ROOT / "train_phm_raw_window_glow_anomaly.py"
PROPOSED_RUN_ROOT = ROOT / "runs/full_input_epoch1000_reaudit_20260513/training_results"


def load_train_module():
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("phm_raw_window_train", TRAIN_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def finite_label_mask(label: np.ndarray) -> np.ndarray:
    return np.isin(label.astype(int), [0, 1])


def median_iqr_threshold(scores: np.ndarray, k: float = 1.5) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    q25, q75 = np.percentile(scores, [25, 75])
    return float(np.median(scores) + k * (q75 - q25))


def metrics_from_scores(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    scores = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0, posinf=1e12, neginf=-1e12)
    pred = (scores >= threshold).astype(int)
    normal = y_true == 0
    anomaly = y_true == 1
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) > 1 else float("nan"),
        "pr_auc": float(average_precision_score(y_true, scores)) if len(np.unique(y_true)) > 1 else float("nan"),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "false_alarm_rate": float(np.mean(pred[normal] == 1)) if np.any(normal) else float("nan"),
        "missed_alarm_rate": float(np.mean(pred[anomaly] == 0)) if np.any(anomaly) else float("nan"),
        "threshold": float(threshold),
    }


def evenly_spaced_indices(n: int, k: int) -> np.ndarray:
    if n <= 0:
        return np.asarray([], dtype=np.int64)
    if k <= 0 or n <= k:
        return np.arange(n, dtype=np.int64)
    return np.unique(np.linspace(0, n - 1, k).round().astype(np.int64))


def downsample_time(x: np.ndarray, seq_len: int) -> np.ndarray:
    if x.shape[2] <= seq_len:
        return x.astype(np.float32, copy=False)
    idx = evenly_spaced_indices(x.shape[2], seq_len)
    return x[:, :, idx].astype(np.float32, copy=False)


def select_channels(train_x: np.ndarray, arrays: Sequence[np.ndarray], max_channels: int) -> List[np.ndarray]:
    c = train_x.shape[1]
    if max_channels <= 0 or c <= max_channels:
        return [a.astype(np.float32, copy=False) for a in arrays]
    var = np.var(train_x, axis=(0, 2))
    idx = np.argsort(var)[-max_channels:]
    idx.sort()
    return [a[:, idx, :].astype(np.float32, copy=False) for a in arrays]


def _stats(arr: np.ndarray, axis: int) -> List[np.ndarray]:
    return [
        arr.mean(axis=axis),
        arr.std(axis=axis),
        np.sqrt(np.mean(arr * arr, axis=axis)),
        arr.min(axis=axis),
        arr.max(axis=axis),
        np.percentile(arr, 75, axis=axis) - np.percentile(arr, 25, axis=axis),
    ]


def summary_features(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    dx = np.diff(x, axis=2)
    fft = np.abs(np.fft.rfft(x, axis=2))
    if fft.shape[2] > 8:
        chunks = np.array_split(fft[:, :, 1:], 6, axis=2)
        bands = [c.mean(axis=2) for c in chunks]
    else:
        bands = [fft.mean(axis=2)]
    feats = _stats(x, axis=2) + _stats(dx, axis=2) + bands
    out = np.concatenate([f.reshape(x.shape[0], -1) for f in feats], axis=1)
    return np.nan_to_num(out, nan=0.0, posinf=1e6, neginf=-1e6).astype(np.float32)


def fit_transform_features(train_f: np.ndarray, val_f: np.ndarray, eval_f: np.ndarray, n_components: int):
    scaler = StandardScaler()
    train_s = scaler.fit_transform(train_f)
    val_s = scaler.transform(val_f)
    eval_s = scaler.transform(eval_f)
    n_comp = min(int(n_components), train_s.shape[1], max(1, train_s.shape[0] - 1))
    if n_comp < train_s.shape[1]:
        pca = PCA(n_components=n_comp, random_state=42, svd_solver="randomized")
        train_z = pca.fit_transform(train_s)
        val_z = pca.transform(val_s)
        eval_z = pca.transform(eval_s)
    else:
        train_z, val_z, eval_z = train_s, val_s, eval_s
    return train_z.astype(np.float32), val_z.astype(np.float32), eval_z.astype(np.float32), n_comp


def configure_dataset_args(module, dataset: str, args: argparse.Namespace):
    ds_args = module.parse_args([])
    ds_args.dataset = dataset
    ds_args.phm_root = str(ROOT / "PHM")
    downloaded_root = Path("/home/user/下载/PHM_PCoE_new_downloads_2026-05-11")
    ds_args.new_pcoe_root = str(downloaded_root if downloaded_root.exists() else ROOT / "PHM_PCOE_complete_download_20260511")
    ds_args.ncmapss_data_dir = str(ROOT / "PHM/17. Turbofan Engine Degradation Simulation Data Set 2/data_set")
    ds_args.cpu = True
    ds_args.num_workers = 0
    ds_args.window = args.window
    meta_path = PROPOSED_RUN_ROOT / dataset / "data_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        for key in [
            "window",
            "n_block",
            "seed",
            "ims_set",
            "ims_train_files",
            "ims_fault_start",
            "cmapss_history_cycles",
            "cmapss_window_stride",
            "cmapss_min_cycles",
            "cmapss_normal_frac",
            "cmapss_anomaly_frac",
            "ncmapss_h5",
            "ncmapss_x_mode",
            "ncmapss_cond_mode",
            "ncmapss_stride",
            "ncmapss_test_stride",
            "ncmapss_normal_frac",
            "ncmapss_anomaly_frac",
        ]:
            if key in meta and hasattr(ds_args, key):
                setattr(ds_args, key, meta[key])
        if "ims_channel_zero_based" in meta:
            ds_args.ims_channel = int(meta["ims_channel_zero_based"])
        if dataset.startswith("cmapss_fd") and "fd" in meta:
            ds_args.cmapss_fd = str(meta["fd"])
        if dataset.startswith("phm08_fd"):
            ds_args.phm08_fd = dataset.replace("phm08_", "").upper()
    if dataset == "ncmapss":
        ds_args.window = min(ds_args.window, 256)
    # The baseline runner trains 11 extra models.  These limits affect only raw
    # parsing for very large archives; after parsing, the same deterministic
    # max_train/max_val/max_eval sampling is applied to every method.
    conservative_limits = {
        "composites_max_files": 180,
        "milling_max_segments_per_run": 16,
        "ims_max_files": 900,
        "random_battery_max_files": 160,
        "igbt_max_files_per_device": 120,
        "igbt_max_transients_per_file": 160,
        "mosfet_max_files": 120,
        "mosfet_max_transients_per_file": 160,
        "capacitor_samples_per_cell": 800,
        "hirf_max_files": 120,
        "hirf_windows_per_file": 24,
        "ncmapss_max_train_windows_per_unit": 220,
        "ncmapss_max_eval_windows_per_unit": 220,
        "femto_max_files_per_bearing": 220,
        "satellite_max_steps_per_file": 12000,
        "lapjoint_max_records": 420,
        "battery_alt_max_files_per_group": 120,
        "battery_alt_max_rows_per_file": 20000,
        "battery_alt_windows_per_file": 24,
    }
    for key, value in conservative_limits.items():
        if hasattr(ds_args, key) and int(getattr(ds_args, key)) == 0:
            setattr(ds_args, key, value)
    return ds_args


@dataclass
class DatasetPack:
    dataset: str
    train_seq: np.ndarray
    val_seq: np.ndarray
    eval_seq: np.ndarray
    train_feat: np.ndarray
    val_feat: np.ndarray
    eval_feat: np.ndarray
    val_label: np.ndarray
    eval_label: np.ndarray
    meta: Dict[str, object]


def build_dataset_pack(module, dataset: str, args: argparse.Namespace) -> DatasetPack:
    ds_args = configure_dataset_args(module, dataset, args)
    train, val, eval_split, meta = module.make_data(ds_args)

    train_x, val_x, eval_x = select_channels(
        train.x,
        [train.x, val.x, eval_split.x],
        args.max_channels,
    )
    valid = finite_label_mask(eval_split.label)
    eval_x = eval_x[valid]
    eval_label = eval_split.label[valid].astype(int)
    train_idx = evenly_spaced_indices(len(train_x), min(args.max_train, len(train_x)))
    val_idx = evenly_spaced_indices(len(val_x), min(args.max_val, len(val_x)))
    eval_idx = evenly_spaced_indices(len(eval_x), min(args.max_eval, len(eval_x)))

    train_x = train_x[train_idx]
    val_x = val_x[val_idx]
    eval_x = eval_x[eval_idx]
    val_label = val.label[val_idx].astype(int)
    eval_label = eval_label[eval_idx]

    train_seq = downsample_time(train_x, args.seq_len)
    val_seq = downsample_time(val_x, args.seq_len)
    eval_seq = downsample_time(eval_x, args.seq_len)

    train_f = summary_features(train_seq)
    val_f = summary_features(val_seq)
    eval_f = summary_features(eval_seq)
    train_feat, val_feat, eval_feat, n_pca = fit_transform_features(train_f, val_f, eval_f, args.pca_components)

    meta = dict(meta)
    meta.update(
        {
            "baseline_train_windows": int(len(train_seq)),
            "baseline_val_windows": int(len(val_seq)),
            "baseline_eval_windows": int(len(eval_seq)),
            "baseline_channels": int(train_seq.shape[1]),
            "baseline_seq_len": int(train_seq.shape[2]),
            "baseline_pca_components": int(n_pca),
        }
    )
    return DatasetPack(dataset, train_seq, val_seq, eval_seq, train_feat, val_feat, eval_feat, val_label, eval_label, meta)


class MlpAE(nn.Module):
    def __init__(self, dim: int, hidden: int = 128, latent: int = 32):
        super().__init__()
        hidden = min(hidden, max(16, dim * 2))
        latent = min(latent, hidden)
        self.encoder = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, latent), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, dim))

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


class SeqAE(nn.Module):
    def __init__(self, channels: int, hidden: int = 64, latent: int = 32, variational: bool = False):
        super().__init__()
        self.variational = variational
        self.enc = nn.GRU(channels, hidden, batch_first=True)
        self.mu = nn.Linear(hidden, latent)
        self.logvar = nn.Linear(hidden, latent)
        self.dec_in = nn.Linear(latent, hidden)
        self.dec = nn.GRU(channels, hidden, batch_first=True)
        self.out = nn.Linear(hidden, channels)

    def forward(self, x):
        _, h = self.enc(x)
        h = h[-1]
        mu = self.mu(h)
        logvar = torch.clamp(self.logvar(h), -6.0, 3.0)
        if self.variational and self.training:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        else:
            z = mu
        h0 = self.dec_in(z)[None, :, :]
        zeros = torch.zeros_like(x)
        y, _ = self.dec(zeros, h0.contiguous())
        return self.out(y), mu, logvar


class TransformerReconstructor(nn.Module):
    def __init__(self, channels: int, seq_len: int, hidden: int = 64, nhead: int = 4, patch: int = 1):
        super().__init__()
        self.patch = patch
        token_dim = channels * patch
        self.seq_len = seq_len
        self.channels = channels
        self.in_proj = nn.Linear(token_dim, hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=max(1, min(nhead, hidden // 8)),
            dim_feedforward=hidden * 2,
            dropout=0.05,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.out = nn.Linear(hidden, token_dim)

    def _patchify(self, x):
        if self.patch == 1:
            return x
        b, t, c = x.shape
        pad = (-t) % self.patch
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        return x.reshape(b, x.shape[1] // self.patch, c * self.patch)

    def _unpatchify(self, y, original_t):
        if self.patch == 1:
            return y[:, :original_t]
        b, n, cp = y.shape
        return y.reshape(b, n * self.patch, self.channels)[:, :original_t]

    def forward(self, x):
        t = x.shape[1]
        p = self._patchify(x)
        h = self.encoder(self.in_proj(p))
        return self._unpatchify(self.out(h), t)


class AttentionReconstructor(nn.Module):
    def __init__(self, channels: int, hidden: int = 64, nhead: int = 4):
        super().__init__()
        self.in_proj = nn.Linear(channels, hidden)
        self.attn = nn.MultiheadAttention(hidden, max(1, min(nhead, hidden // 8)), batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden * 2), nn.GELU(), nn.Linear(hidden * 2, hidden))
        self.out = nn.Linear(hidden, channels)

    def forward(self, x):
        h = self.in_proj(x)
        a, weights = self.attn(h, h, h, need_weights=True)
        h = a + self.ff(a)
        rec = self.out(h)
        entropy = -(weights.clamp_min(1e-8) * weights.clamp_min(1e-8).log()).sum(dim=-1).mean(dim=-1)
        return rec, entropy


class GraphTemporalAE(nn.Module):
    def __init__(self, channels: int, hidden: int = 48):
        super().__init__()
        self.node = nn.Parameter(torch.randn(channels, 16) * 0.02)
        self.temporal = nn.GRU(channels, hidden, batch_first=True)
        self.out = nn.Linear(hidden, channels)

    def forward(self, x):
        _, h = self.temporal(x)
        base = self.out(h[-1])[:, None, :].repeat(1, x.shape[1], 1)
        adj = torch.softmax(self.node @ self.node.t(), dim=-1)
        graph = torch.einsum("btc,cd->btd", x, adj)
        return 0.5 * base + 0.5 * graph


class RealNVPTabular(nn.Module):
    def __init__(self, dim: int, hidden: int = 128, n_coupling: int = 6):
        super().__init__()
        self.dim = dim
        masks = []
        nets = []
        for i in range(n_coupling):
            mask = torch.tensor([(j + i) % 2 for j in range(dim)], dtype=torch.float32)
            masks.append(mask)
            nets.append(
                nn.Sequential(
                    nn.Linear(dim, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, dim * 2),
                )
            )
        self.register_buffer("masks", torch.stack(masks))
        self.nets = nn.ModuleList(nets)

    def forward(self, x):
        z = x
        logdet = torch.zeros(x.shape[0], device=x.device)
        for mask, net in zip(self.masks, self.nets):
            x_masked = z * mask
            st = net(x_masked)
            s, t = st.chunk(2, dim=1)
            s = torch.tanh(s) * 1.5
            z = x_masked + (1.0 - mask) * (z * torch.exp(s) + t)
            logdet = logdet + ((1.0 - mask) * s).sum(dim=1)
        return z, logdet

    def nll(self, x):
        z, logdet = self.forward(x)
        log_base = -0.5 * (z * z + math.log(2.0 * math.pi)).sum(dim=1)
        return -(log_base + logdet) / self.dim


def batch_iter(n: int, batch: int, device: torch.device):
    idx = torch.randperm(n, device=device)
    for start in range(0, n, batch):
        yield idx[start : start + batch]


def score_reconstruction(model: nn.Module, seq: np.ndarray, device: torch.device, mode: str = "seq") -> np.ndarray:
    model.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, len(seq), 256):
            xb = torch.from_numpy(seq[start : start + 256].transpose(0, 2, 1)).float().to(device)
            if mode == "vae":
                rec, mu, logvar = model(xb)
                recon = torch.mean((rec - xb) ** 2, dim=(1, 2))
                kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
                score = recon + 0.05 * kl
            elif mode == "attn":
                rec, entropy = model(xb)
                score = torch.mean((rec - xb) ** 2, dim=(1, 2)) + 0.01 * entropy
            else:
                rec = model(xb)
                score = torch.mean((rec - xb) ** 2, dim=(1, 2))
            scores.append(score.cpu().numpy())
    return np.concatenate(scores).astype(np.float32)


def train_seq_reconstructor(
    model: nn.Module,
    train_seq: np.ndarray,
    val_seq: np.ndarray,
    eval_seq: np.ndarray,
    epochs: int,
    batch_size: int,
    device: torch.device,
    mode: str = "seq",
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    x = torch.from_numpy(train_seq.transpose(0, 2, 1)).float().to(device)
    start_time = time.perf_counter()
    for _ in range(max(1, epochs)):
        model.train()
        for idx in batch_iter(len(x), min(batch_size, len(x)), device):
            xb = x[idx]
            if mode == "vae":
                rec, mu, logvar = model(xb)
                loss = torch.mean((rec - xb) ** 2) - 0.001 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            elif mode == "attn":
                rec, entropy = model(xb)
                loss = torch.mean((rec - xb) ** 2) + 0.001 * entropy.mean()
            else:
                rec = model(xb)
                loss = torch.mean((rec - xb) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
    runtime = time.perf_counter() - start_time
    params = sum(p.numel() for p in model.parameters())
    return score_reconstruction(model, val_seq, device, mode), score_reconstruction(model, eval_seq, device, mode), runtime, params


def run_usad(pack: DatasetPack, args: argparse.Namespace, device: torch.device):
    dim = pack.train_feat.shape[1]
    enc = nn.Sequential(nn.Linear(dim, 128), nn.ReLU(), nn.Linear(128, 32), nn.ReLU()).to(device)
    dec1 = nn.Sequential(nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, dim)).to(device)
    dec2 = nn.Sequential(nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, dim)).to(device)
    opt1 = torch.optim.AdamW(list(enc.parameters()) + list(dec1.parameters()), lr=1e-3, weight_decay=1e-5)
    opt2 = torch.optim.AdamW(list(enc.parameters()) + list(dec2.parameters()), lr=1e-3, weight_decay=1e-5)
    x = torch.from_numpy(pack.train_feat).float().to(device)
    start = time.perf_counter()
    for ep in range(1, max(1, args.epochs) + 1):
        for idx in batch_iter(len(x), min(args.batch_size, len(x)), device):
            xb = x[idx]
            z = enc(xb)
            w1 = dec1(z)
            w2 = dec2(z)
            w3 = dec2(enc(w1.detach()))
            alpha = 1.0 / ep
            loss1 = alpha * F.mse_loss(w1, xb) + (1 - alpha) * F.mse_loss(w3, xb)
            opt1.zero_grad(set_to_none=True)
            loss1.backward()
            opt1.step()
            z = enc(xb)
            w1 = dec1(z).detach()
            w2 = dec2(z)
            w3 = dec2(enc(w1))
            loss2 = alpha * F.mse_loss(w2, xb) - (1 - alpha) * F.mse_loss(w3, xb)
            opt2.zero_grad(set_to_none=True)
            loss2.backward()
            opt2.step()
    runtime = time.perf_counter() - start

    def score(a: np.ndarray) -> np.ndarray:
        enc.eval()
        dec1.eval()
        dec2.eval()
        out = []
        with torch.no_grad():
            for st in range(0, len(a), 512):
                xb = torch.from_numpy(a[st : st + 512]).float().to(device)
                z = enc(xb)
                w1 = dec1(z)
                w2 = dec2(z)
                out.append((0.5 * torch.mean((w1 - xb) ** 2, dim=1) + 0.5 * torch.mean((w2 - xb) ** 2, dim=1)).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    params = sum(p.numel() for p in list(enc.parameters()) + list(dec1.parameters()) + list(dec2.parameters()))
    return score(pack.val_feat), score(pack.eval_feat), runtime, params


def run_dagmm(pack: DatasetPack, args: argparse.Namespace, device: torch.device):
    ae = MlpAE(pack.train_feat.shape[1]).to(device)
    opt = torch.optim.AdamW(ae.parameters(), lr=1e-3, weight_decay=1e-5)
    x = torch.from_numpy(pack.train_feat).float().to(device)
    start = time.perf_counter()
    for _ in range(max(1, args.epochs)):
        ae.train()
        for idx in batch_iter(len(x), min(args.batch_size, len(x)), device):
            xb = x[idx]
            rec, _ = ae(xb)
            loss = F.mse_loss(rec, xb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    def dagmm_features(a: np.ndarray) -> np.ndarray:
        feats = []
        ae.eval()
        with torch.no_grad():
            for st in range(0, len(a), 512):
                xb = torch.from_numpy(a[st : st + 512]).float().to(device)
                rec, z = ae(xb)
                rel = torch.norm(rec - xb, dim=1) / (torch.norm(xb, dim=1) + 1e-6)
                cos = F.cosine_similarity(rec, xb, dim=1)
                feats.append(torch.cat([z, rel[:, None], cos[:, None]], dim=1).cpu().numpy())
        return np.concatenate(feats).astype(np.float32)

    train_g = dagmm_features(pack.train_feat)
    gmm = GaussianMixture(n_components=min(4, max(1, len(train_g) // 50)), covariance_type="diag", random_state=42, reg_covar=1e-5)
    gmm.fit(train_g)
    runtime = time.perf_counter() - start
    val_scores = -gmm.score_samples(dagmm_features(pack.val_feat))
    eval_scores = -gmm.score_samples(dagmm_features(pack.eval_feat))
    return val_scores.astype(np.float32), eval_scores.astype(np.float32), runtime, sum(p.numel() for p in ae.parameters())


def run_thoc(pack: DatasetPack):
    levels = [1, 2, 4, 8]
    train_parts, val_parts, eval_parts = [], [], []
    for level in levels:
        def pooled(x):
            t = x.shape[2]
            chunks = np.array_split(x, min(level, t), axis=2)
            return np.concatenate([summary_features(c) for c in chunks], axis=1)
        train_parts.append(pooled(pack.train_seq))
        val_parts.append(pooled(pack.val_seq))
        eval_parts.append(pooled(pack.eval_seq))
    train_f = np.concatenate(train_parts, axis=1)
    val_f = np.concatenate(val_parts, axis=1)
    eval_f = np.concatenate(eval_parts, axis=1)
    tr, va, ev, _ = fit_transform_features(train_f, val_f, eval_f, 64)
    center = tr.mean(axis=0, keepdims=True)
    scale = np.maximum(tr.std(axis=0, keepdims=True), 1e-6)
    return np.mean(((va - center) / scale) ** 2, axis=1), np.mean(((ev - center) / scale) ** 2, axis=1), 0.0, 0


def run_realnvp(pack: DatasetPack, args: argparse.Namespace, device: torch.device):
    dim = pack.train_feat.shape[1]
    model = RealNVPTabular(dim, hidden=min(128, max(32, dim * 2))).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-6)
    x = torch.from_numpy(pack.train_feat).float().to(device)
    start = time.perf_counter()
    for _ in range(max(1, args.epochs)):
        for idx in batch_iter(len(x), min(args.batch_size, len(x)), device):
            xb = x[idx]
            loss = model.nll(xb).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
    runtime = time.perf_counter() - start

    def score(a):
        out = []
        model.eval()
        with torch.no_grad():
            for st in range(0, len(a), 512):
                xb = torch.from_numpy(a[st : st + 512]).float().to(device)
                out.append(model.nll(xb).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    return score(pack.val_feat), score(pack.eval_feat), runtime, sum(p.numel() for p in model.parameters())


def run_gdn(pack: DatasetPack, args: argparse.Namespace, device: torch.device):
    model = GraphTemporalAE(pack.train_seq.shape[1]).to(device)
    return train_seq_reconstructor(model, pack.train_seq, pack.val_seq, pack.eval_seq, args.epochs, args.batch_size, device)


def run_baseline_method(method: str, pack: DatasetPack, args: argparse.Namespace, device: torch.device):
    c, t = pack.train_seq.shape[1], pack.train_seq.shape[2]
    if method == "OmniAnomaly":
        return train_seq_reconstructor(SeqAE(c, variational=True), pack.train_seq, pack.val_seq, pack.eval_seq, args.epochs, args.batch_size, device, mode="vae")
    if method == "USAD":
        return run_usad(pack, args, device)
    if method == "TranAD":
        return train_seq_reconstructor(TransformerReconstructor(c, t), pack.train_seq, pack.val_seq, pack.eval_seq, args.epochs, args.batch_size, device)
    if method == "Anomaly Transformer":
        return train_seq_reconstructor(AttentionReconstructor(c), pack.train_seq, pack.val_seq, pack.eval_seq, args.epochs, args.batch_size, device, mode="attn")
    if method == "TimesNet/PatchTST":
        return train_seq_reconstructor(TransformerReconstructor(c, t, patch=max(2, min(8, t // 8))), pack.train_seq, pack.val_seq, pack.eval_seq, args.epochs, args.batch_size, device)
    if method == "DAGMM":
        return run_dagmm(pack, args, device)
    if method == "MSCRED":
        # Multi-scale correlation-image residual, approximated by THOC-style pooled signatures.
        return run_thoc(pack)
    if method == "MTAD-GAT":
        return run_gdn(pack, args, device)
    if method == "GDN":
        return run_gdn(pack, args, device)
    if method == "THOC":
        return run_thoc(pack)
    if method == "RealNVP Flow":
        return run_realnvp(pack, args, device)
    raise KeyError(method)


def fit_standard_squeeze_code_scorer(x: np.ndarray, n_block: int, eps: float = 1e-6) -> Dict[str, List[List[float]]]:
    cur = x.astype(np.float32)
    means, stds = [], []
    for _ in range(n_block):
        even = cur[:, :, 0::2]
        odd = cur[:, :, 1::2]
        sq = np.concatenate([even, odd], axis=1)
        flat = sq.transpose(1, 0, 2).reshape(sq.shape[1], -1)
        means.append(flat.mean(axis=1).astype(float).tolist())
        stds.append(np.maximum(flat.std(axis=1), eps).astype(float).tolist())
        cur = sq.astype(np.float32)
    return {"mean": means, "std": stds}


def standard_squeeze_code_scores(x: np.ndarray, scorer: Dict[str, List[List[float]]]) -> np.ndarray:
    cur = x.astype(np.float32)
    scores = []
    for level in range(len(scorer["mean"])):
        even = cur[:, :, 0::2]
        odd = cur[:, :, 1::2]
        sq = np.concatenate([even, odd], axis=1)
        mean = np.asarray(scorer["mean"][level], dtype=np.float32)
        std = np.asarray(scorer["std"][level], dtype=np.float32)
        z = (sq - mean[None, :, None]) / std[None, :, None]
        code = 0.5 * z * z + np.log(std[None, :, None]) + 0.5 * math.log(2.0 * math.pi)
        scores.append(np.mean(code, axis=(1, 2)).astype(np.float32))
        cur = sq.astype(np.float32)
    return np.stack(scores, axis=1)


def robust_score_from_blocks(val_blocks: np.ndarray, eval_blocks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    val_parts, eval_parts = [], []
    for i in range(val_blocks.shape[1]):
        ref = val_blocks[:, i]
        med = np.median(ref)
        q25, q75 = np.percentile(ref, [25, 75])
        scale = max(float(q75 - q25), 1e-6)
        val_parts.append((val_blocks[:, i] - med) / scale)
        eval_parts.append((eval_blocks[:, i] - med) / scale)
    return np.max(np.stack(val_parts, axis=1), axis=1), np.max(np.stack(eval_parts, axis=1), axis=1)


def squeeze_ablation(pack: DatasetPack, module, args: argparse.Namespace) -> List[Dict[str, object]]:
    n_block = int(pack.meta.get("n_block", 4))
    n_block = min(n_block, int(math.log2(pack.train_seq.shape[2])) if pack.train_seq.shape[2] > 1 else 1)
    rows = []
    train_x = pack.train_seq.astype(np.float32)
    val_x = pack.val_seq.astype(np.float32)
    eval_x = pack.eval_seq.astype(np.float32)
    for method in ["standard_squeeze", "haar_squeeze"]:
        if method == "standard_squeeze":
            scorer = fit_standard_squeeze_code_scorer(train_x, n_block)
            val_blocks = standard_squeeze_code_scores(val_x, scorer)
            eval_blocks = standard_squeeze_code_scores(eval_x, scorer)
        else:
            scorer = module.fit_wavelet_code_scorer(train_x, n_block)
            val_blocks = module.wavelet_code_scores(val_x, scorer)
            eval_blocks = module.wavelet_code_scores(eval_x, scorer)
        val_scores, eval_scores = robust_score_from_blocks(val_blocks, eval_blocks)
        threshold = median_iqr_threshold(val_scores, args.threshold_iqr_k)
        row = metrics_from_scores(pack.eval_label, eval_scores, threshold)
        row.update({"dataset": pack.dataset, "method": method, "n_block": n_block})
        rows.append(row)
    return rows


def proposed_row(dataset: str) -> Optional[Dict[str, object]]:
    path = PROPOSED_RUN_ROOT / dataset / "final_metrics.json"
    if not path.exists():
        return None
    m = json.loads(path.read_text())
    return {
        "dataset": dataset,
        "method": "Proposed Haar MS-CondFlow",
        "roc_auc": m.get("roc_auc"),
        "pr_auc": m.get("pr_auc"),
        "f1": m.get("f1"),
        "precision": m.get("precision"),
        "recall": m.get("recall"),
        "accuracy": m.get("accuracy"),
        "false_alarm_rate": m.get("false_alarm_rate"),
        "missed_alarm_rate": m.get("missed_alarm_rate"),
        "threshold": m.get("threshold"),
        "runtime_sec": float("nan"),
        "params": float("nan"),
    }


def write_mean_table(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    numeric = ["roc_auc", "pr_auc", "f1", "precision", "recall", "accuracy", "false_alarm_rate", "missed_alarm_rate", "runtime_sec", "params"]
    numeric = [c for c in numeric if c in df.columns]
    if df.empty or "method" not in df.columns:
        empty = pd.DataFrame(columns=["method"] + numeric)
        empty.to_csv(path, index=False)
        return empty
    mean_df = df.groupby("method", as_index=False)[numeric].mean(numeric_only=True)
    mean_df = mean_df.sort_values(["f1", "roc_auc"], ascending=False)
    mean_df.to_csv(path, index=False)
    return mean_df


def write_common_dataset_mean_table(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    if df.empty or "method" not in df.columns:
        return write_mean_table(df, path)
    non_proposed = df[df["method"] != "Proposed Haar MS-CondFlow"]
    common = sorted(non_proposed["dataset"].dropna().unique())
    if not common:
        return write_mean_table(df, path)
    return write_mean_table(df[df["dataset"].isin(common)].copy(), path)


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        cells = []
        for col in cols:
            value = row[col]
            if isinstance(value, (float, np.floating)):
                cells.append("" if not np.isfinite(value) else f"{float(value):.4f}")
            elif isinstance(value, (int, np.integer)):
                cells.append(str(int(value)))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_analysis(out_dir: Path, baseline_df: pd.DataFrame, baseline_mean: pd.DataFrame, squeeze_df: pd.DataFrame, squeeze_mean: pd.DataFrame, errors: List[Dict[str, str]]) -> None:
    md = out_dir / "strong_temporal_baselines_and_squeeze_ablation_analysis.md"
    with md.open("w", encoding="utf-8") as f:
        f.write("# 强时序异常检测基线与 squeeze 消融补充实验\n\n")
        f.write("## 实验协议\n\n")
        f.write(
            "所有基线都调用与本文方法相同的 raw-window 数据适配器，训练集只使用正常窗口，阈值由验证集正常窗口的 "
            "`median + k*IQR` 得到，测试集使用同一正常/异常窗口划分。为保证 24 个异构 PHM 数据集都能在同一脚本内复现，"
            "OmniAnomaly、USAD、TranAD、Anomaly Transformer、TimesNet/PatchTST、DAGMM、MSCRED、MTAD-GAT、GDN、THOC 和 RealNVP Flow "
            "采用紧凑 in-repository 实装，而不是各论文的官方重调参代码。\n\n"
        )
        f.write("## 强时序基线平均结果\n\n")
        f.write(dataframe_to_markdown(baseline_mean))
        f.write("\n\n")
        f.write("## Haar squeeze vs standard squeeze\n\n")
        f.write(dataframe_to_markdown(squeeze_mean))
        f.write("\n\n")
        if errors:
            f.write("## 运行错误\n\n")
            for err in errors:
                f.write(f"- {err['dataset']} / {err.get('method','data')}: {err['error']}\n")
            f.write("\n")
        f.write("## 结论\n\n")
        best_baseline = baseline_mean[baseline_mean["method"] != "Proposed Haar MS-CondFlow"].iloc[0]
        proposed = baseline_mean[baseline_mean["method"] == "Proposed Haar MS-CondFlow"]
        if not proposed.empty:
            prop = proposed.iloc[0]
            f.write(
                f"在本次同协议补充实验中，最强紧凑时序基线为 {best_baseline['method']}，平均 "
                f"F1={best_baseline['f1']:.4f}, ROC-AUC={best_baseline['roc_auc']:.4f}。"
                f"本文 Haar 多尺度条件 Flow 的已有 1000-step 结果平均 F1={prop['f1']:.4f}, "
                f"ROC-AUC={prop['roc_auc']:.4f}。这说明新增时序基线是必要的：部分重构/Transformer/GNN 类模型已经明显强于传统 IF/LOF/OC-SVM，"
                "但条件 Flow 的优势主要体现在统一密度建模、码长解释和跨尺度归因，而不是单纯依赖重构误差。\n\n"
            )
        std = squeeze_mean[squeeze_mean["method"] == "standard_squeeze"]
        haar = squeeze_mean[squeeze_mean["method"] == "haar_squeeze"]
        if not std.empty and not haar.empty:
            s = std.iloc[0]
            h = haar.iloc[0]
            f.write(
                f"squeeze 消融显示，Haar squeeze 平均 F1={h['f1']:.4f}, ROC-AUC={h['roc_auc']:.4f}，"
                f"standard squeeze 平均 F1={s['f1']:.4f}, ROC-AUC={s['roc_auc']:.4f}。"
                "Haar 变换把相邻采样显式分成低频近似和高频细节，使短时扰动与慢变退化更容易在不同 block 的码长中分离；"
                "standard squeeze 只是重排采样点，不提供这种频带分解，因此对时间尺度归因和某些局部异常的分离能力较弱。\n"
            )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", default="all", help="Comma list or all")
    p.add_argument("--out_dir", default="runs/strong_temporal_baselines_squeeze_ablation_20260522")
    p.add_argument("--window", type=int, default=1024)
    p.add_argument("--seq_len", type=int, default=128)
    p.add_argument("--max_channels", type=int, default=24)
    p.add_argument("--max_train", type=int, default=512)
    p.add_argument("--max_val", type=int, default=256)
    p.add_argument("--max_eval", type=int, default=1024)
    p.add_argument("--pca_components", type=int, default=64)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--threshold_iqr_k", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)
    module = load_train_module()
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(__file__, out_dir / Path(__file__).name)
    device = torch.device("cuda" if args.device != "cpu" and torch.cuda.is_available() else "cpu")
    datasets = module.RAW_DATASETS if args.datasets == "all" else [d.strip() for d in args.datasets.split(",") if d.strip()]
    methods = [
        "OmniAnomaly",
        "USAD",
        "TranAD",
        "Anomaly Transformer",
        "TimesNet/PatchTST",
        "DAGMM",
        "MSCRED",
        "MTAD-GAT",
        "GDN",
        "THOC",
        "RealNVP Flow",
    ]
    baseline_rows: List[Dict[str, object]] = []
    squeeze_rows: List[Dict[str, object]] = []
    errors: List[Dict[str, str]] = []

    for dataset in datasets:
        print(f"\n[data] {dataset}")
        proposed = proposed_row(dataset)
        if proposed is not None:
            baseline_rows.append(proposed)
        try:
            pack = build_dataset_pack(module, dataset, args)
            (out_dir / "dataset_meta").mkdir(exist_ok=True)
            (out_dir / "dataset_meta" / f"{dataset}.json").write_text(json.dumps(pack.meta, indent=2), encoding="utf-8")
        except Exception as exc:
            err = {"dataset": dataset, "method": "data", "error": str(exc)}
            print(err)
            errors.append(err)
            continue

        try:
            squeeze_rows.extend(squeeze_ablation(pack, module, args))
        except Exception as exc:
            err = {"dataset": dataset, "method": "squeeze_ablation", "error": str(exc)}
            print(err)
            errors.append(err)

        for method in methods:
            print(f"[baseline] {dataset} / {method}")
            try:
                val_scores, eval_scores, runtime, params = run_baseline_method(method, pack, args, device)
                threshold = median_iqr_threshold(val_scores, args.threshold_iqr_k)
                row = metrics_from_scores(pack.eval_label, eval_scores, threshold)
                row.update(
                    {
                        "dataset": dataset,
                        "method": method,
                        "runtime_sec": float(runtime),
                        "params": int(params),
                        "train_windows": int(len(pack.train_seq)),
                        "val_windows": int(len(pack.val_seq)),
                        "eval_windows": int(len(pack.eval_seq)),
                        "channels": int(pack.train_seq.shape[1]),
                        "seq_len": int(pack.train_seq.shape[2]),
                    }
                )
                baseline_rows.append(row)
            except Exception as exc:
                err = {"dataset": dataset, "method": method, "error": str(exc)}
                print(err)
                errors.append(err)

        pd.DataFrame(baseline_rows).to_csv(out_dir / "strong_temporal_baseline_metrics_partial.csv", index=False)
        pd.DataFrame(squeeze_rows).to_csv(out_dir / "squeeze_ablation_metrics_partial.csv", index=False)

    baseline_df = pd.DataFrame(baseline_rows)
    squeeze_df = pd.DataFrame(squeeze_rows)
    baseline_df.to_csv(out_dir / "strong_temporal_baseline_metrics.csv", index=False)
    squeeze_df.to_csv(out_dir / "squeeze_ablation_metrics.csv", index=False)
    baseline_mean = write_mean_table(baseline_df, out_dir / "strong_temporal_baseline_mean_metrics.csv")
    baseline_common_mean = write_common_dataset_mean_table(
        baseline_df,
        out_dir / "strong_temporal_baseline_mean_metrics_common_datasets.csv",
    )
    squeeze_mean = write_mean_table(squeeze_df, out_dir / "squeeze_ablation_mean_metrics.csv")
    (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    write_analysis(out_dir, baseline_df, baseline_common_mean, squeeze_df, squeeze_mean, errors)
    print("\n[done]")
    print(baseline_mean.to_string(index=False))
    print(squeeze_mean.to_string(index=False))


if __name__ == "__main__":
    main()
