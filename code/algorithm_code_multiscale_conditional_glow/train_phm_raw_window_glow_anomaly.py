#!/usr/bin/env python3
"""Raw-window multiscale conditional Glow anomaly detection benchmarks.

Datasets implemented here:
  - N-CMAPSS h5 sequences: raw sensor windows, train on high-RUL windows.
  - IMS Bearings: raw 1-second vibration snapshots, train on early healthy files.
  - NASA Milling: raw current/vibration/AE cut windows, train on low-wear cuts.

The script keeps the anomaly experiment one-class: anomaly labels are used for
evaluation and figures, not for Glow training or threshold fitting.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import h5py
import matplotlib
import numpy as np
import torch
from scipy.io import loadmat
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from model_c_z import Glow


DEFAULT_PHM_ROOT = "/home/user/下载/PHM（复件）"
DEFAULT_NCMAPSS_DIR = (
    "/home/user/下载/PHM（复件）/"
    "17. Turbofan Engine Degradation Simulation Data Set 2/data_set"
)


@dataclass
class RawWindowSplit:
    x: np.ndarray
    y: np.ndarray
    label: np.ndarray
    unit: np.ndarray
    step: np.ndarray
    health: np.ndarray
    source_id: np.ndarray


class RawWindowDataset(Dataset):
    def __init__(self, split: RawWindowSplit):
        self.x = torch.from_numpy(split.x[:, :, None, :].astype(np.float32))
        self.y = torch.from_numpy(split.y[:, :, None, :].astype(np.float32))
        self.label = torch.from_numpy(split.label.astype(np.int64))
        self.unit = torch.from_numpy(split.unit.astype(np.int64))
        self.step = torch.from_numpy(split.step.astype(np.float32))
        self.health = torch.from_numpy(split.health.astype(np.float32))
        self.source_id = torch.from_numpy(split.source_id.astype(np.int64))

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int):
        return (
            self.x[idx],
            self.y[idx],
            self.label[idx],
            self.unit[idx],
            self.step[idx],
            self.health[idx],
            self.source_id[idx],
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fit_standardizer_windows(x: np.ndarray, eps: float = 1e-8) -> Tuple[np.ndarray, np.ndarray]:
    flat = x.transpose(1, 0, 2).reshape(x.shape[1], -1)
    mean = flat.mean(axis=1)[None, :, None]
    std = flat.std(axis=1)[None, :, None]
    std = np.where(std < eps, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_standardizer_windows(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean) / std).astype(np.float32)


def standardize_splits(
    train: RawWindowSplit,
    val: RawWindowSplit,
    eval_split: RawWindowSplit,
) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict[str, List[float]]]:
    x_mean, x_std = fit_standardizer_windows(train.x)
    y_mean, y_std = fit_standardizer_windows(train.y)

    def pack(split: RawWindowSplit) -> RawWindowSplit:
        return RawWindowSplit(
            x=apply_standardizer_windows(split.x, x_mean, x_std),
            y=apply_standardizer_windows(split.y, y_mean, y_std),
            label=split.label,
            unit=split.unit,
            step=split.step,
            health=split.health,
            source_id=split.source_id,
        )

    meta = {
        "x_mean": x_mean.reshape(-1).astype(float).tolist(),
        "x_std": x_std.reshape(-1).astype(float).tolist(),
        "y_mean": y_mean.reshape(-1).astype(float).tolist(),
        "y_std": y_std.reshape(-1).astype(float).tolist(),
    }
    return pack(train), pack(val), pack(eval_split), meta


def make_split_from_indices(base: RawWindowSplit, idx: np.ndarray) -> RawWindowSplit:
    idx = np.asarray(idx, dtype=np.int64)
    return RawWindowSplit(
        x=base.x[idx],
        y=base.y[idx],
        label=base.label[idx],
        unit=base.unit[idx],
        step=base.step[idx],
        health=base.health[idx],
        source_id=base.source_id[idx],
    )


def choose_train_val(
    base: RawWindowSplit,
    train_idx: np.ndarray,
    val_fraction: float,
    seed: int,
) -> Tuple[RawWindowSplit, RawWindowSplit]:
    train_idx = np.asarray(train_idx, dtype=np.int64)
    if len(train_idx) < 2:
        raise ValueError("Need at least two normal windows for train/validation split.")
    rng = np.random.default_rng(seed)
    shuffled = train_idx.copy()
    rng.shuffle(shuffled)
    n_val = min(max(1, int(round(len(shuffled) * val_fraction))), len(shuffled) - 1)
    val_idx = np.sort(shuffled[:n_val])
    fit_idx = np.sort(shuffled[n_val:])
    return make_split_from_indices(base, fit_idx), make_split_from_indices(base, val_idx)


def resample_1d(signal: np.ndarray, length: int) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float32).reshape(-1)
    if signal.size == length:
        return signal
    if signal.size == 0:
        return np.zeros(length, dtype=np.float32)
    old = np.linspace(0.0, 1.0, signal.size, dtype=np.float32)
    new = np.linspace(0.0, 1.0, length, dtype=np.float32)
    return np.interp(new, old, signal).astype(np.float32)


def evenly_spaced_indices(n: int, max_items: int) -> np.ndarray:
    if max_items <= 0 or n <= max_items:
        return np.arange(n, dtype=np.int64)
    return np.unique(np.linspace(0, n - 1, max_items).round().astype(np.int64))


def decode_names(values: Iterable) -> List[str]:
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]


def anomaly_metrics(y_true: np.ndarray, score: np.ndarray, threshold: float) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    labeled = np.isin(y_true, [0, 1])
    y_true = y_true[labeled]
    score = score[labeled]
    pred = (score >= threshold).astype(np.int64)
    metrics = {
        "threshold": float(threshold),
        "labeled_windows": int(len(y_true)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "accuracy": float(np.mean(pred == y_true)) if len(y_true) else 0.0,
    }
    if len(np.unique(y_true)) == 2:
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        metrics.update(
            {
                "roc_auc": float(roc_auc_score(y_true, score)),
                "pr_auc": float(average_precision_score(y_true, score)),
                "false_alarm_rate": float(fp / max(fp + tn, 1)),
                "missed_alarm_rate": float(fn / max(fn + tp, 1)),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "normal_score_mean": float(np.mean(score[y_true == 0])),
                "abnormal_score_mean": float(np.mean(score[y_true == 1])),
            }
        )
    return metrics


def first_alarm_summary(result: Dict[str, np.ndarray], threshold: float) -> List[Dict[str, float]]:
    rows = []
    pred = (result["score"] >= threshold).astype(np.int64)
    for unit in np.unique(result["unit"]):
        mask = result["unit"] == unit
        order = np.argsort(result["step"][mask])
        steps = result["step"][mask][order]
        labels = result["label"][mask][order]
        preds = pred[mask][order]
        if not np.any(labels == 1):
            continue
        fault_step = float(steps[np.where(labels == 1)[0][0]])
        alarm_after = np.where((preds == 1) & (steps >= fault_step))[0]
        first_alarm = float(steps[alarm_after[0]]) if len(alarm_after) else math.nan
        rows.append(
            {
                "unit": int(unit),
                "first_true_anomaly_step": fault_step,
                "first_alarm_step": first_alarm,
                "delay": float(first_alarm - fault_step) if np.isfinite(first_alarm) else math.nan,
            }
        )
    return rows


def flow_scores(glow: Glow, x: torch.Tensor, y: torch.Tensor, n_pixel: int):
    out_x, cond_y = x, y
    logdet_sum = torch.zeros(x.size(0), device=x.device)
    logp_sum = torch.zeros(x.size(0), device=x.device)
    block_latent_scores: List[torch.Tensor] = []

    for block in glow.blocks:
        out_x, cond_y, logdet, log_p, z_new, _ = block(out_x, cond_y)
        logdet_sum = logdet_sum + logdet
        logp_sum = logp_sum + log_p
        elems = z_new[0].numel()
        block_latent_scores.append((-log_p / max(elems, 1)).detach())

    total_nll = -(logp_sum + logdet_sum) / float(n_pixel)
    return total_nll, block_latent_scores


def compose_anomaly_score(
    total_nll: torch.Tensor,
    per_block: List[torch.Tensor],
    score_mode: str,
) -> torch.Tensor:
    if score_mode == "total":
        return total_nll
    if score_mode == "top":
        return per_block[-1]
    stacked = torch.stack(per_block, dim=1)
    if score_mode == "block_mean":
        return stacked.mean(dim=1)
    if score_mode == "block_max":
        return stacked.max(dim=1).values
    raise ValueError(f"Unknown score_mode: {score_mode}")


def window_summary_features(x: np.ndarray) -> np.ndarray:
    """Compact one-class residual features computed from raw windows."""
    mean = x.mean(axis=2)
    std = x.std(axis=2)
    rms = np.sqrt(np.mean(x * x, axis=2))
    span = np.percentile(x, 95, axis=2) - np.percentile(x, 5, axis=2)
    max_abs = np.max(np.abs(x), axis=2)
    return np.concatenate([mean, std, rms, span, max_abs], axis=1).astype(np.float32)


def fit_feature_scorer(x: np.ndarray, eps: float = 1e-8) -> Tuple[np.ndarray, np.ndarray]:
    feat = window_summary_features(x)
    mean = feat.mean(axis=0, keepdims=True)
    std = feat.std(axis=0, keepdims=True)
    std = np.where(std < eps, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def feature_residual_score(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    feat = window_summary_features(x)
    z = (feat - mean) / std
    return np.mean(z * z, axis=1).astype(np.float32)


def robust_normalize(values: np.ndarray, reference: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    med = float(np.median(reference))
    q25, q75 = np.percentile(reference, [25, 75])
    scale = max(float(q75 - q25), eps)
    return ((values - med) / scale).astype(np.float32)


def apply_final_score_mode(
    val_scores: Dict[str, np.ndarray],
    eval_scores: Dict[str, np.ndarray],
    train_split: RawWindowSplit,
    val_split: RawWindowSplit,
    eval_split: RawWindowSplit,
    final_score_mode: str,
    hybrid_weight: float,
) -> Dict[str, List[float]]:
    feat_mean, feat_std = fit_feature_scorer(train_split.x)
    val_feat = feature_residual_score(val_split.x, feat_mean, feat_std)
    eval_feat = feature_residual_score(eval_split.x, feat_mean, feat_std)
    val_scores["glow_score"] = val_scores["score"].copy()
    eval_scores["glow_score"] = eval_scores["score"].copy()
    val_scores["raw_feature_score"] = val_feat
    eval_scores["raw_feature_score"] = eval_feat

    if final_score_mode == "raw_features":
        val_scores["score"] = val_feat
        eval_scores["score"] = eval_feat
    elif final_score_mode == "hybrid_features":
        val_glow = robust_normalize(val_scores["glow_score"], val_scores["glow_score"])
        eval_glow = robust_normalize(eval_scores["glow_score"], val_scores["glow_score"])
        val_raw = robust_normalize(val_feat, val_feat)
        eval_raw = robust_normalize(eval_feat, val_feat)
        val_scores["score"] = val_glow + float(hybrid_weight) * val_raw
        eval_scores["score"] = eval_glow + float(hybrid_weight) * eval_raw
    elif final_score_mode == "multiscale_mean":
        score_keys = []
        for key in ["score", "total_nll", "glow_score", "raw_feature_score"]:
            if key in val_scores and key not in score_keys:
                score_keys.append(key)
        score_keys.extend(sorted(k for k in val_scores if k.startswith("block") and k.endswith("_latent_nll")))
        val_parts, eval_parts = [], []
        for key in score_keys:
            val_parts.append(robust_normalize(val_scores[key], val_scores[key]))
            eval_parts.append(robust_normalize(eval_scores[key], val_scores[key]))
        val_scores["score"] = np.mean(np.stack(val_parts, axis=0), axis=0).astype(np.float32)
        eval_scores["score"] = np.mean(np.stack(eval_parts, axis=0), axis=0).astype(np.float32)
    elif final_score_mode != "glow":
        raise ValueError(f"Unknown final_score_mode: {final_score_mode}")

    return {
        "feature_mean": feat_mean.reshape(-1).astype(float).tolist(),
        "feature_std": feat_std.reshape(-1).astype(float).tolist(),
    }


@torch.no_grad()
def collect_scores(
    glow: Glow,
    loader: DataLoader,
    device: torch.device,
    n_pixel: int,
    n_block: int,
    score_mode: str,
) -> Dict[str, np.ndarray]:
    glow.eval()
    result = {
        "score": [],
        "total_nll": [],
        "label": [],
        "unit": [],
        "step": [],
        "health": [],
        "source_id": [],
    }
    block_scores = [[] for _ in range(n_block)]
    for xb, yb, label, unit, step, health, source_id in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        total_nll, per_block = flow_scores(glow, xb, yb, n_pixel)
        score = compose_anomaly_score(total_nll, per_block, score_mode)
        result["score"].append(score.cpu().numpy())
        result["total_nll"].append(total_nll.cpu().numpy())
        result["label"].append(label.numpy())
        result["unit"].append(unit.numpy())
        result["step"].append(step.numpy())
        result["health"].append(health.numpy())
        result["source_id"].append(source_id.numpy())
        for i, bscore in enumerate(per_block):
            block_scores[i].append(bscore.cpu().numpy())
    out = {k: np.concatenate(v) for k, v in result.items()}
    for i in range(n_block):
        out[f"block{i + 1}_latent_nll"] = np.concatenate(block_scores[i])
    return out


def write_scores_csv(path: Path, result: Dict[str, np.ndarray], threshold: float) -> None:
    block_cols = sorted(k for k in result if k.startswith("block"))
    extra_cols = [k for k in ["glow_score", "raw_feature_score"] if k in result]
    pred = (result["score"] >= threshold).astype(np.int64)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "unit",
                "step",
                "source_id",
                "health",
                "label",
                "score",
                "total_nll",
                "threshold",
                "prediction",
            ]
            + extra_cols
            + block_cols
        )
        for i in range(len(result["score"])):
            writer.writerow(
                [
                    int(result["unit"][i]),
                    float(result["step"][i]),
                    int(result["source_id"][i]),
                    float(result["health"][i]),
                    int(result["label"][i]),
                    float(result["score"][i]),
                    float(result["total_nll"][i]),
                    float(threshold),
                    int(pred[i]),
                ]
                + [float(result[c][i]) for c in extra_cols]
                + [float(result[c][i]) for c in block_cols]
            )


def aggregate_by_source(result: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    source_ids = np.unique(result["source_id"])
    block_cols = sorted(k for k in result if k.startswith("block"))
    extra_cols = [k for k in ["glow_score", "raw_feature_score"] if k in result]
    out = {
        "score": [],
        "total_nll": [],
        "label": [],
        "unit": [],
        "step": [],
        "health": [],
        "source_id": [],
    }
    for col in block_cols + extra_cols:
        out[col] = []
    for sid in source_ids:
        mask = result["source_id"] == sid
        out["score"].append(float(np.mean(result["score"][mask])))
        out["total_nll"].append(float(np.mean(result["total_nll"][mask])))
        labels = result["label"][mask]
        out["label"].append(int(np.max(labels)) if np.any(labels == 1) else int(np.min(labels)))
        out["unit"].append(int(result["unit"][mask][0]))
        out["step"].append(float(np.min(result["step"][mask])))
        out["health"].append(float(np.mean(result["health"][mask])))
        out["source_id"].append(int(sid))
        for col in block_cols + extra_cols:
            out[col].append(float(np.mean(result[col][mask])))
    return {k: np.asarray(v) for k, v in out.items()}


def save_first_alarm_csv(path: Path, rows: List[Dict[str, float]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["unit", "first_true_anomaly_step", "first_alarm_step", "delay"])
        writer.writeheader()
        writer.writerows(rows)


def _label_name(label: int) -> str:
    return "normal" if label == 0 else ("anomaly" if label == 1 else "ignored")


def plot_score_histogram(out_dir: Path, result: Dict[str, np.ndarray], threshold: float) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    labeled = np.isin(result["label"], [0, 1])
    for lab, color in [(0, "#2563eb"), (1, "#dc2626")]:
        vals = result["score"][labeled & (result["label"] == lab)]
        if len(vals):
            ax.hist(vals, bins=35, alpha=0.6, label=_label_name(lab), color=color)
    ax.axvline(threshold, color="#111827", linestyle="--", linewidth=1.5, label="threshold")
    ax.set_xlabel("Glow anomaly score")
    ax.set_ylabel("Window count")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "score_histogram.png", dpi=180)
    plt.close(fig)


def plot_score_timeline(
    out_dir: Path,
    result: Dict[str, np.ndarray],
    threshold: float,
    max_units: int = 4,
) -> None:
    units = np.unique(result["unit"])
    if len(units) > max_units:
        anomaly_units = [u for u in units if np.any((result["unit"] == u) & (result["label"] == 1))]
        units = np.asarray((anomaly_units + units.tolist())[:max_units])
    fig, axes = plt.subplots(len(units), 1, figsize=(10, max(3.5, 2.8 * len(units))), sharex=False)
    if len(units) == 1:
        axes = [axes]
    pred = (result["score"] >= threshold).astype(np.int64)
    colors = {0: "#2563eb", 1: "#dc2626", -1: "#9ca3af"}
    for ax, unit in zip(axes, units):
        mask = result["unit"] == unit
        order = np.argsort(result["step"][mask])
        x = result["step"][mask][order]
        y = result["score"][mask][order]
        lab = result["label"][mask][order]
        p = pred[mask][order]
        ax.plot(x, y, color="#374151", linewidth=0.9, alpha=0.55)
        for label in [-1, 0, 1]:
            m = lab == label
            if np.any(m):
                ax.scatter(
                    x[m],
                    y[m],
                    s=18 if label != -1 else 12,
                    color=colors[label],
                    alpha=0.85 if label != -1 else 0.35,
                    label=_label_name(label),
                )
        alarm = p == 1
        if np.any(alarm):
            ax.scatter(
                x[alarm],
                y[alarm],
                s=54,
                facecolors="none",
                edgecolors="#111827",
                linewidths=1.2,
                label="predicted anomaly",
            )
        ax.axhline(threshold, color="#111827", linestyle="--", linewidth=1.2)
        ax.set_title(f"Unit {int(unit)}")
        ax.set_ylabel("score")
        ax.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    axes[0].legend(unique.values(), unique.keys(), loc="best", ncol=2)
    axes[-1].set_xlabel("Time/order index")
    fig.tight_layout()
    fig.savefig(out_dir / "score_timeline.png", dpi=180)
    plt.close(fig)


def plot_score_scatter(
    out_dir: Path,
    result: Dict[str, np.ndarray],
    threshold: float,
    max_units: int = 4,
) -> None:
    units = np.unique(result["unit"])
    if len(units) > max_units:
        anomaly_units = [u for u in units if np.any((result["unit"] == u) & (result["label"] == 1))]
        units = np.asarray((anomaly_units + units.tolist())[:max_units])
    fig, axes = plt.subplots(len(units), 1, figsize=(10, max(3.5, 2.8 * len(units))), sharex=False)
    if len(units) == 1:
        axes = [axes]
    pred = (result["score"] >= threshold).astype(np.int64)
    colors = {0: "#2563eb", 1: "#dc2626", -1: "#9ca3af"}
    markers = {0: "o", 1: "^", -1: "o"}
    for ax, unit in zip(axes, units):
        mask = result["unit"] == unit
        order = np.argsort(result["step"][mask])
        x = result["step"][mask][order]
        y = result["score"][mask][order]
        lab = result["label"][mask][order]
        p = pred[mask][order]
        for label in [-1, 0, 1]:
            m = lab == label
            if np.any(m):
                ax.scatter(
                    x[m],
                    y[m],
                    s=28 if label != -1 else 16,
                    marker=markers[label],
                    color=colors[label],
                    alpha=0.82 if label != -1 else 0.32,
                    edgecolors="none",
                    label=_label_name(label),
                )
        alarm = p == 1
        if np.any(alarm):
            ax.scatter(
                x[alarm],
                y[alarm],
                s=70,
                facecolors="none",
                edgecolors="#111827",
                linewidths=1.15,
                label="predicted anomaly",
            )
        ax.axhline(threshold, color="#111827", linestyle="--", linewidth=1.2, label="threshold")
        ax.set_title(f"Unit {int(unit)} score scatter")
        ax.set_ylabel("score")
        ax.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    axes[0].legend(unique.values(), unique.keys(), loc="best", ncol=2)
    axes[-1].set_xlabel("Time/order index")
    fig.tight_layout()
    fig.savefig(out_dir / "score_scatter.png", dpi=180)
    plt.close(fig)


def plot_score_health_scatter(out_dir: Path, result: Dict[str, np.ndarray], threshold: float) -> None:
    labeled = np.isin(result["label"], [0, 1])
    if not np.any(labeled):
        return
    fig, ax = plt.subplots(figsize=(8, 5.2))
    pred = (result["score"] >= threshold).astype(np.int64)
    colors = {0: "#2563eb", 1: "#dc2626"}
    markers = {0: "o", 1: "^"}
    for label in [0, 1]:
        m = labeled & (result["label"] == label)
        if np.any(m):
            ax.scatter(
                result["health"][m],
                result["score"][m],
                s=30,
                marker=markers[label],
                color=colors[label],
                alpha=0.78,
                edgecolors="none",
                label=_label_name(label),
            )
    alarm = labeled & (pred == 1)
    if np.any(alarm):
        ax.scatter(
            result["health"][alarm],
            result["score"][alarm],
            s=78,
            facecolors="none",
            edgecolors="#111827",
            linewidths=1.15,
            label="predicted anomaly",
        )
    ax.axhline(threshold, color="#111827", linestyle="--", linewidth=1.2, label="threshold")
    ax.set_xlabel("Health label (RUL / VB / fault index)")
    ax.set_ylabel("Glow anomaly score")
    ax.legend(loc="best", ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "score_health_scatter.png", dpi=180)
    plt.close(fig)


def plot_health_overlay(
    out_dir: Path,
    result: Dict[str, np.ndarray],
    threshold: float,
    max_units: int = 4,
) -> None:
    units = np.unique(result["unit"])
    if len(units) > max_units:
        anomaly_units = [u for u in units if np.any((result["unit"] == u) & (result["label"] == 1))]
        units = np.asarray((anomaly_units + units.tolist())[:max_units])
    fig, axes = plt.subplots(len(units), 1, figsize=(10, max(3.5, 2.8 * len(units))), sharex=False)
    if len(units) == 1:
        axes = [axes]
    pred = (result["score"] >= threshold).astype(np.int64)
    for ax, unit in zip(axes, units):
        mask = result["unit"] == unit
        order = np.argsort(result["step"][mask])
        x = result["step"][mask][order]
        score = result["score"][mask][order]
        health = result["health"][mask][order]
        alarm = pred[mask][order] == 1
        ax.plot(x, score, color="#111827", linewidth=1.1, label="Glow score")
        ax.axhline(threshold, color="#111827", linestyle="--", linewidth=1.0, label="threshold")
        if np.any(alarm):
            ax.scatter(x[alarm], score[alarm], s=45, facecolors="none", edgecolors="#dc2626", linewidths=1.2)
        ax2 = ax.twinx()
        ax2.plot(x, health, color="#059669", linewidth=1.0, alpha=0.75, label="health label")
        ax.set_title(f"Unit {int(unit)}")
        ax.set_ylabel("score")
        ax2.set_ylabel("RUL/VB/fault index")
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Time/order index")
    fig.tight_layout()
    fig.savefig(out_dir / "health_score_overlay.png", dpi=180)
    plt.close(fig)


def plot_multiscale_timeline(
    out_dir: Path,
    result: Dict[str, np.ndarray],
    max_units: int = 2,
) -> None:
    block_cols = sorted(k for k in result if k.startswith("block"))
    if not block_cols:
        return
    units = np.unique(result["unit"])
    if len(units) > max_units:
        anomaly_units = [u for u in units if np.any((result["unit"] == u) & (result["label"] == 1))]
        units = np.asarray((anomaly_units + units.tolist())[:max_units])
    fig, axes = plt.subplots(len(units), 1, figsize=(10, max(3.5, 3.0 * len(units))), sharex=False)
    if len(units) == 1:
        axes = [axes]
    for ax, unit in zip(axes, units):
        mask = result["unit"] == unit
        order = np.argsort(result["step"][mask])
        x = result["step"][mask][order]
        for col in block_cols:
            ax.plot(x, result[col][mask][order], linewidth=1.0, label=col.replace("_latent_nll", ""))
        ax.set_title(f"Unit {int(unit)} multiscale latent NLL")
        ax.set_ylabel("latent NLL")
        ax.grid(alpha=0.25)
        ax.legend(ncol=min(4, len(block_cols)), fontsize=8)
    axes[-1].set_xlabel("Time/order index")
    fig.tight_layout()
    fig.savefig(out_dir / "multiscale_block_scores.png", dpi=180)
    plt.close(fig)


def save_plots(out_dir: Path, result: Dict[str, np.ndarray], threshold: float, max_units: int) -> None:
    plot_score_histogram(out_dir, result, threshold)
    plot_score_timeline(out_dir, result, threshold, max_units=max_units)
    plot_score_scatter(out_dir, result, threshold, max_units=max_units)
    plot_score_health_scatter(out_dir, result, threshold)
    plot_health_overlay(out_dir, result, threshold, max_units=max_units)
    plot_multiscale_timeline(out_dir, result, max_units=min(max_units, 2))


def build_milling(args: argparse.Namespace) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    mat_path = Path(args.phm_root) / "3. Milling" / "mill.mat"
    mat = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    signal_names = ["smcAC", "smcDC", "vib_table", "vib_spindle", "AE_table", "AE_spindle"]
    x_rows, y_rows, labels, units, steps, health, source_ids = [], [], [], [], [], [], []
    finite_run_ids = []

    for rec_idx, rec in enumerate(np.ravel(mat["mill"])):
        vb = float(getattr(rec, "VB", np.nan))
        if not np.isfinite(vb):
            continue
        sigs = [np.asarray(getattr(rec, name), dtype=np.float32).reshape(-1) for name in signal_names]
        min_len = min(s.size for s in sigs)
        if min_len <= 0:
            continue
        sig = np.stack([s[:min_len] for s in sigs], axis=0)
        if (not np.all(np.isfinite(sig))) or float(np.max(np.abs(sig))) > float(args.milling_max_abs):
            continue
        starts = np.arange(0, max(min_len - args.window + 1, 1), args.milling_window_stride, dtype=np.int64)
        if min_len < args.window:
            starts = np.asarray([0], dtype=np.int64)
        starts = starts[evenly_spaced_indices(len(starts), args.milling_max_segments_per_run)]
        case = int(getattr(rec, "case"))
        run = int(getattr(rec, "run"))
        cond_vec = np.asarray(
            [
                float(getattr(rec, "DOC", 0.0)),
                float(getattr(rec, "feed", 0.0)),
                float(getattr(rec, "material", 0.0)),
            ],
            dtype=np.float32,
        )
        label = 0 if vb <= args.milling_worn_vb else 1
        for seg_id, start in enumerate(starts):
            if min_len >= args.window:
                window = sig[:, start : start + args.window]
            else:
                window = np.stack([resample_1d(ch, args.window) for ch in sig], axis=0)
            x_rows.append(window.astype(np.float32))
            y_rows.append(np.repeat(cond_vec[:, None], args.window, axis=1).astype(np.float32))
            labels.append(label)
            units.append(case)
            steps.append(run + seg_id / max(len(starts), 1))
            health.append(vb)
            source_ids.append(rec_idx)
            finite_run_ids.append(rec_idx)

    base = RawWindowSplit(
        x=np.stack(x_rows),
        y=np.stack(y_rows),
        label=np.asarray(labels, dtype=np.int64),
        unit=np.asarray(units, dtype=np.int64),
        step=np.asarray(steps, dtype=np.float32),
        health=np.asarray(health, dtype=np.float32),
        source_id=np.asarray(source_ids, dtype=np.int64),
    )
    clean_normal_idx = np.where(base.health <= args.milling_clean_vb)[0]
    train, val = choose_train_val(base, clean_normal_idx, args.val_fraction, args.seed)
    train, val, eval_split, norm_meta = standardize_splits(train, val, base)
    meta = {
        "dataset": "milling",
        "path": str(mat_path),
        "protocol": (
            "NASA Milling raw windows. Clean normal training uses VB <= clean_vb; "
            "evaluation labels use normal VB <= worn_vb and anomaly VB > worn_vb."
        ),
        "clean_vb": float(args.milling_clean_vb),
        "worn_vb": float(args.milling_worn_vb),
        "signal_names": signal_names,
        "condition_names": ["DOC", "feed", "material"],
        "x_channels": int(base.x.shape[1]),
        "y_channels": int(base.y.shape[1]),
        "window": int(args.window),
        "train_windows": int(len(train.x)),
        "val_windows": int(len(val.x)),
        "eval_windows": int(len(eval_split.x)),
        "eval_normal_windows": int(np.sum(eval_split.label == 0)),
        "eval_anomaly_windows": int(np.sum(eval_split.label == 1)),
        **norm_meta,
    }
    return train, val, eval_split, meta


def ims_default_channel(ims_set: str) -> int:
    if ims_set == "2nd_test":
        return 0
    if ims_set == "3rd_test":
        return 2
    return 6


def build_ims(args: argparse.Namespace) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    txt_dir = Path(args.phm_root) / "4. Bearings" / args.ims_set
    if args.ims_set == "4th_test":
        txt_dir = txt_dir / "txt"
    files = sorted([p for p in txt_dir.glob("*") if p.is_file()])
    if not files:
        raise FileNotFoundError(f"No IMS files found in {txt_dir}")
    if args.ims_max_files > 0:
        files = [files[i] for i in evenly_spaced_indices(len(files), args.ims_max_files)]

    channel = args.ims_channel if args.ims_channel >= 0 else ims_default_channel(args.ims_set)
    x_rows, y_rows, labels, units, steps, health, source_ids = [], [], [], [], [], [], []
    for file_idx, path in enumerate(files):
        arr = np.loadtxt(path).astype(np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if channel >= arr.shape[1]:
            raise ValueError(f"--ims_channel {channel} is outside file channel count {arr.shape[1]}")
        window = resample_1d(arr[:, channel], args.window)[None, :]
        cond = np.zeros((1, args.window), dtype=np.float32)
        original_idx = file_idx if args.ims_max_files <= 0 else int(round(file_idx * (len(files) - 1) / max(len(files) - 1, 1)))
        label = 0 if file_idx < args.ims_fault_start else 1
        x_rows.append(window.astype(np.float32))
        y_rows.append(cond)
        labels.append(label)
        units.append(1)
        steps.append(float(file_idx + 1))
        health.append(float(file_idx + 1))
        source_ids.append(original_idx)

    base = RawWindowSplit(
        x=np.stack(x_rows),
        y=np.stack(y_rows),
        label=np.asarray(labels, dtype=np.int64),
        unit=np.asarray(units, dtype=np.int64),
        step=np.asarray(steps, dtype=np.float32),
        health=np.asarray(health, dtype=np.float32),
        source_id=np.asarray(source_ids, dtype=np.int64),
    )
    train_end = min(args.ims_train_files, args.ims_fault_start, len(base.x))
    train_idx = np.arange(train_end, dtype=np.int64)
    train, val = choose_train_val(base, train_idx, args.val_fraction, args.seed)
    train, val, eval_split, norm_meta = standardize_splits(train, val, base)
    meta = {
        "dataset": "ims_bearing",
        "path": str(txt_dir),
        "protocol": (
            "IMS run-to-failure raw vibration. Default uses Set 2 Bearing 1: "
            "first 300 files for healthy training; fault/anomaly onset at sample 533."
        ),
        "ims_set": args.ims_set,
        "ims_channel_zero_based": int(channel),
        "ims_train_files": int(train_end),
        "ims_fault_start": int(args.ims_fault_start),
        "x_channels": int(base.x.shape[1]),
        "y_channels": int(base.y.shape[1]),
        "window": int(args.window),
        "train_windows": int(len(train.x)),
        "val_windows": int(len(val.x)),
        "eval_windows": int(len(eval_split.x)),
        "eval_normal_windows": int(np.sum(eval_split.label == 0)),
        "eval_anomaly_windows": int(np.sum(eval_split.label == 1)),
        **norm_meta,
    }
    return train, val, eval_split, meta


def load_ncmapss_split(
    h5_path: Path,
    split: str,
    x_mode: str,
    cond_mode: str,
) -> Dict[str, np.ndarray]:
    suffix = "dev" if split == "dev" else "test"
    with h5py.File(h5_path, "r") as f:
        a = np.asarray(f[f"A_{suffix}"][:], dtype=np.float32)
        w = np.asarray(f[f"W_{suffix}"][:], dtype=np.float32)
        y = np.asarray(f[f"Y_{suffix}"][:, 0], dtype=np.float32)
        xs_names = decode_names(f["X_s_var"][()])
        xv_names = decode_names(f["X_v_var"][()])
        w_names = decode_names(f["W_var"][()])
        a_names = decode_names(f["A_var"][()])
        if x_mode == "physical":
            x = np.asarray(f[f"X_s_{suffix}"][:], dtype=np.float32)
            x_names = xs_names
        elif x_mode == "virtual":
            x = np.asarray(f[f"X_v_{suffix}"][:], dtype=np.float32)
            x_names = xv_names
        elif x_mode == "all":
            xs = np.asarray(f[f"X_s_{suffix}"][:], dtype=np.float32)
            xv = np.asarray(f[f"X_v_{suffix}"][:], dtype=np.float32)
            x = np.concatenate([xs, xv], axis=1)
            x_names = xs_names + xv_names
        else:
            raise ValueError(f"Unknown x_mode: {x_mode}")

    if cond_mode == "w":
        cond = w
        cond_names = w_names
    elif cond_mode == "w_fc":
        cond = np.concatenate([w, a[:, 2:3]], axis=1)
        cond_names = w_names + a_names[2:3]
    elif cond_mode == "w_fc_hs":
        cond = np.concatenate([w, a[:, 2:4]], axis=1)
        cond_names = w_names + a_names[2:4]
    else:
        raise ValueError(f"Unknown cond_mode: {cond_mode}")

    return {
        "x": x.astype(np.float32),
        "cond": cond.astype(np.float32),
        "rul": y.astype(np.float32),
        "unit": a[:, 0].astype(np.int64),
        "cycle": a[:, 1].astype(np.float32),
        "x_names": x_names,
        "cond_names": cond_names,
    }


def ncmapss_window_records(
    arrays: Dict[str, np.ndarray],
    window: int,
    stride: int,
    max_windows_per_unit: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    starts, units, steps, ruls, source_ids = [], [], [], [], []
    rng = np.random.default_rng(seed)
    for unit in np.unique(arrays["unit"]):
        idx = np.where(arrays["unit"] == unit)[0]
        if len(idx) < window:
            continue
        unit_starts = np.arange(idx[0], idx[-1] - window + 2, stride, dtype=np.int64)
        if max_windows_per_unit > 0 and len(unit_starts) > max_windows_per_unit:
            take = rng.choice(len(unit_starts), size=max_windows_per_unit, replace=False)
            unit_starts = np.sort(unit_starts[take])
        end_rows = unit_starts + window - 1
        starts.append(unit_starts)
        units.append(np.full(len(unit_starts), int(unit), dtype=np.int64))
        steps.append(np.arange(len(unit_starts), dtype=np.float32))
        ruls.append(arrays["rul"][end_rows])
        source_ids.append(end_rows.astype(np.int64))
    if not starts:
        raise ValueError("No N-CMAPSS windows built. Reduce --window or --ncmapss_stride.")
    return (
        np.concatenate(starts),
        np.concatenate(units),
        np.concatenate(steps),
        np.concatenate(ruls).astype(np.float32),
        np.concatenate(source_ids),
    )


def build_ncmapss_windows(
    arrays: Dict[str, np.ndarray],
    starts: np.ndarray,
    units: np.ndarray,
    steps: np.ndarray,
    ruls: np.ndarray,
    source_ids: np.ndarray,
    window: int,
    normal_frac: float,
    anomaly_frac: float,
) -> RawWindowSplit:
    x_rows, y_rows = [], []
    label = np.full(len(starts), -1, dtype=np.int64)
    for i, start in enumerate(starts):
        x_rows.append(arrays["x"][start : start + window].T)
        y_rows.append(arrays["cond"][start : start + window].T)
    unit_max = {int(u): float(np.max(arrays["rul"][arrays["unit"] == u])) for u in np.unique(arrays["unit"])}
    frac = np.asarray([ruls[i] / max(unit_max[int(units[i])], 1.0) for i in range(len(ruls))], dtype=np.float32)
    label[frac >= normal_frac] = 0
    label[frac <= anomaly_frac] = 1
    return RawWindowSplit(
        x=np.stack(x_rows).astype(np.float32),
        y=np.stack(y_rows).astype(np.float32),
        label=label,
        unit=units.astype(np.int64),
        step=steps.astype(np.float32),
        health=ruls.astype(np.float32),
        source_id=source_ids.astype(np.int64),
    )


def build_ncmapss(args: argparse.Namespace) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    h5_path = Path(args.ncmapss_data_dir) / args.ncmapss_h5
    dev = load_ncmapss_split(h5_path, "dev", args.ncmapss_x_mode, args.ncmapss_cond_mode)
    test = load_ncmapss_split(h5_path, "test", args.ncmapss_x_mode, args.ncmapss_cond_mode)

    dev_records = ncmapss_window_records(
        dev,
        args.window,
        args.ncmapss_stride,
        args.ncmapss_max_train_windows_per_unit,
        args.seed,
    )
    test_records = ncmapss_window_records(
        test,
        args.window,
        args.ncmapss_test_stride,
        args.ncmapss_max_eval_windows_per_unit,
        args.seed + 1,
    )
    dev_split = build_ncmapss_windows(
        dev,
        *dev_records,
        window=args.window,
        normal_frac=args.ncmapss_normal_frac,
        anomaly_frac=args.ncmapss_anomaly_frac,
    )
    eval_split = build_ncmapss_windows(
        test,
        *test_records,
        window=args.window,
        normal_frac=args.ncmapss_normal_frac,
        anomaly_frac=args.ncmapss_anomaly_frac,
    )
    normal_idx = np.where(dev_split.label == 0)[0]
    train, val = choose_train_val(dev_split, normal_idx, args.val_fraction, args.seed)
    train, val, eval_split, norm_meta = standardize_splits(train, val, eval_split)
    meta = {
        "dataset": "ncmapss",
        "path": str(h5_path),
        "protocol": (
            "N-CMAPSS default h5 dev/test split. Train on dev windows with relative RUL "
            ">= normal_frac; evaluate test windows with relative RUL >= normal_frac as normal "
            "and <= anomaly_frac as anomaly; middle windows are ignored in metrics but shown in plots."
        ),
        "h5_file": args.ncmapss_h5,
        "x_mode": args.ncmapss_x_mode,
        "cond_mode": args.ncmapss_cond_mode,
        "normal_frac": float(args.ncmapss_normal_frac),
        "anomaly_frac": float(args.ncmapss_anomaly_frac),
        "x_names": dev["x_names"],
        "cond_names": dev["cond_names"],
        "x_channels": int(train.x.shape[1]),
        "y_channels": int(train.y.shape[1]),
        "window": int(args.window),
        "train_windows": int(len(train.x)),
        "val_windows": int(len(val.x)),
        "eval_windows": int(len(eval_split.x)),
        "eval_normal_windows": int(np.sum(eval_split.label == 0)),
        "eval_anomaly_windows": int(np.sum(eval_split.label == 1)),
        **norm_meta,
    }
    return train, val, eval_split, meta


def make_data(args: argparse.Namespace) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    if args.dataset == "milling":
        return build_milling(args)
    if args.dataset == "ims":
        return build_ims(args)
    if args.dataset == "ncmapss":
        return build_ncmapss(args)
    raise ValueError(f"Unknown dataset: {args.dataset}")


def train_one(args: argparse.Namespace) -> Dict[str, float]:
    if args.window % (2 ** args.n_block) != 0:
        raise ValueError("--window must be divisible by 2 ** --n_block")
    set_seed(args.seed)
    out_dir = Path(args.out_dir) / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    train_split, val_split, eval_split, meta = make_data(args)
    meta.update(
        {
            "n_flow": int(args.n_flow),
            "n_block": int(args.n_block),
            "score_mode": args.score_mode,
            "final_score_mode": args.final_score_mode,
            "hybrid_feature_weight": float(args.hybrid_feature_weight),
            "threshold_quantile": float(args.threshold_quantile),
            "seed": int(args.seed),
        }
    )
    with (out_dir / "data_meta.json").open("w") as f:
        json.dump(meta, f, indent=2)

    train_loader = DataLoader(
        RawWindowDataset(train_split),
        batch_size=args.batch,
        shuffle=True,
        drop_last=len(train_split.x) >= args.batch,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        RawWindowDataset(val_split),
        batch_size=args.batch,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    eval_loader = DataLoader(
        RawWindowDataset(eval_split),
        batch_size=args.batch,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    glow = Glow(
        meta["x_channels"],
        args.n_flow,
        args.n_block,
        y_channels=meta["y_channels"],
        affine=True,
        s_eps=args.s_eps,
        scale_mode=args.scale_mode,
        scale_bound_m=args.scale_bound_m,
        t_bound=args.t_bound,
    ).to(device)
    optimizer = optim.AdamW(glow.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.99))
    n_pixel = meta["x_channels"] * args.window

    best_state = None
    best_val = float("inf")
    global_step = 0
    log_rows = []
    stop = False
    for epoch in range(1, args.epochs + 1):
        glow.train()
        loss_sum = 0.0
        n_seen = 0
        pbar = tqdm(train_loader, desc=f"{args.dataset} epoch {epoch}/{args.epochs}", leave=False)
        for xb, yb, *_ in pbar:
            if args.iter > 0 and global_step >= args.iter:
                stop = True
                break
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            total_nll, _ = flow_scores(glow, xb, yb, n_pixel)
            loss = total_nll.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(glow.parameters(), args.clip)
            optimizer.step()
            global_step += 1
            loss_sum += float(loss.item()) * xb.size(0)
            n_seen += xb.size(0)
            pbar.set_postfix(nll=f"{float(loss.item()):.4f}")

        val_scores = collect_scores(glow, val_loader, device, n_pixel, args.n_block, args.score_mode)
        val_mean = float(np.mean(val_scores["score"]))
        if val_mean < best_val:
            best_val = val_mean
            best_state = {k: v.detach().cpu().clone() for k, v in glow.state_dict().items()}
            torch.save(best_state, out_dir / "best_glow.pt")
        log_rows.append(
            {
                "epoch": epoch,
                "global_step": global_step,
                "train_nll_per_dim": loss_sum / max(n_seen, 1),
                "val_score_mean": val_mean,
            }
        )
        print(
            f"{args.dataset} epoch={epoch:03d} step={global_step:05d} "
            f"train_nll={loss_sum / max(n_seen, 1):.5f} val_score={val_mean:.5f}"
        )
        if stop:
            break

    with (out_dir / "train_log.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "global_step", "train_nll_per_dim", "val_score_mean"])
        writer.writeheader()
        writer.writerows(log_rows)

    if best_state is not None:
        glow.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    val_scores = collect_scores(glow, val_loader, device, n_pixel, args.n_block, args.score_mode)
    eval_scores = collect_scores(glow, eval_loader, device, n_pixel, args.n_block, args.score_mode)
    feature_meta = apply_final_score_mode(
        val_scores,
        eval_scores,
        train_split,
        val_split,
        eval_split,
        args.final_score_mode,
        args.hybrid_feature_weight,
    )
    with (out_dir / "feature_score_meta.json").open("w") as f:
        json.dump(feature_meta, f, indent=2)
    threshold = float(np.quantile(val_scores["score"], args.threshold_quantile))
    metrics = anomaly_metrics(eval_scores["label"], eval_scores["score"], threshold)
    source_val_scores = aggregate_by_source(val_scores)
    source_eval_scores = aggregate_by_source(eval_scores)
    if len(source_eval_scores["score"]) < len(eval_scores["score"]):
        source_threshold = float(np.quantile(source_val_scores["score"], args.threshold_quantile))
        source_metrics = anomaly_metrics(source_eval_scores["label"], source_eval_scores["score"], source_threshold)
        for key, value in source_metrics.items():
            metrics[f"source_level_{key}"] = value
    metrics.update(
        {
            "dataset": args.dataset,
            "best_val_score_mean": float(best_val),
            "global_step": int(global_step),
            "train_windows": int(len(train_split.x)),
            "val_windows": int(len(val_split.x)),
            "eval_windows": int(len(eval_split.x)),
            "eval_normal_windows": int(np.sum(eval_split.label == 0)),
            "eval_anomaly_windows": int(np.sum(eval_split.label == 1)),
        }
    )
    alarm_rows = first_alarm_summary(eval_scores, threshold)
    if alarm_rows:
        finite_delays = [r["delay"] for r in alarm_rows if np.isfinite(r["delay"])]
        if finite_delays:
            metrics["mean_first_alarm_delay"] = float(np.mean(finite_delays))
            metrics["max_first_alarm_delay"] = float(np.max(finite_delays))
    with (out_dir / "final_metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    write_scores_csv(out_dir / "eval_anomaly_scores.csv", eval_scores, threshold)
    write_scores_csv(out_dir / "val_normal_scores.csv", val_scores, threshold)
    save_first_alarm_csv(out_dir / "first_alarm_summary.csv", alarm_rows)
    if len(source_eval_scores["score"]) < len(eval_scores["score"]):
        write_scores_csv(out_dir / "source_level_scores.csv", source_eval_scores, metrics["source_level_threshold"])
        with (out_dir / "source_level_metrics.json").open("w") as f:
            json.dump({k.replace("source_level_", ""): v for k, v in metrics.items() if k.startswith("source_level_")}, f, indent=2)
    save_plots(out_dir, eval_scores, threshold, args.plot_max_units)
    print(json.dumps(metrics, indent=2))
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PHM raw-window multiscale conditional Glow anomaly detection")
    parser.add_argument("--dataset", choices=["ncmapss", "ims", "milling", "all"], default="all")
    parser.add_argument("--phm_root", default=DEFAULT_PHM_ROOT)
    parser.add_argument("--out_dir", default="runs/phm_raw_window_glow_anomaly")

    parser.add_argument("--window", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--iter", type=int, default=1000)
    parser.add_argument("--n_flow", type=int, default=3)
    parser.add_argument("--n_block", type=int, default=4)
    parser.add_argument("--score_mode", choices=["total", "top", "block_mean", "block_max"], default="block_mean")
    parser.add_argument("--final_score_mode", choices=["glow", "raw_features", "hybrid_features", "multiscale_mean"], default="glow")
    parser.add_argument("--hybrid_feature_weight", type=float, default=1.0)
    parser.add_argument("--threshold_quantile", type=float, default=0.99)
    parser.add_argument("--val_fraction", type=float, default=0.20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--clip", type=float, default=5.0)
    parser.add_argument("--s_eps", type=float, default=0.03)
    parser.add_argument("--scale_mode", choices=["sym", "shrink"], default="sym")
    parser.add_argument("--scale_bound_m", type=float, default=0.5)
    parser.add_argument("--t_bound", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--plot_max_units", type=int, default=4)
    parser.add_argument("--cpu", action="store_true")

    parser.add_argument("--milling_clean_vb", type=float, default=0.10)
    parser.add_argument("--milling_worn_vb", type=float, default=0.30)
    parser.add_argument("--milling_window_stride", type=int, default=1024)
    parser.add_argument("--milling_max_segments_per_run", type=int, default=4)
    parser.add_argument("--milling_max_abs", type=float, default=100.0)

    parser.add_argument("--ims_set", choices=["1st_test", "2nd_test", "4th_test"], default="2nd_test")
    parser.add_argument("--ims_channel", type=int, default=-1)
    parser.add_argument("--ims_train_files", type=int, default=300)
    parser.add_argument("--ims_fault_start", type=int, default=533)
    parser.add_argument("--ims_max_files", type=int, default=0)

    parser.add_argument("--ncmapss_data_dir", default=DEFAULT_NCMAPSS_DIR)
    parser.add_argument("--ncmapss_h5", default="N-CMAPSS_DS01-005.h5")
    parser.add_argument("--ncmapss_x_mode", choices=["physical", "virtual", "all"], default="physical")
    parser.add_argument("--ncmapss_cond_mode", choices=["w", "w_fc", "w_fc_hs"], default="w_fc")
    parser.add_argument("--ncmapss_stride", type=int, default=2048)
    parser.add_argument("--ncmapss_test_stride", type=int, default=4096)
    parser.add_argument("--ncmapss_max_train_windows_per_unit", type=int, default=500)
    parser.add_argument("--ncmapss_max_eval_windows_per_unit", type=int, default=500)
    parser.add_argument("--ncmapss_normal_frac", type=float, default=0.85)
    parser.add_argument("--ncmapss_anomaly_frac", type=float, default=0.15)
    return parser.parse_args()


def write_summary(out_dir: Path, rows: List[Dict[str, float]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = [
        "dataset",
        "roc_auc",
        "pr_auc",
        "f1",
        "precision",
        "recall",
        "accuracy",
        "false_alarm_rate",
        "missed_alarm_rate",
        "threshold",
        "eval_normal_windows",
        "eval_anomaly_windows",
        "mean_first_alarm_delay",
    ]
    with (out_dir / "summary_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    with (out_dir / "summary.md").open("w") as f:
        f.write("# Raw-window multiscale conditional Glow anomaly detection\n\n")
        f.write("| dataset | ROC-AUC | PR-AUC | F1 | Precision | Recall | Accuracy | FAR | MAR |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in rows:
            f.write(
                f"| {row.get('dataset')} | {row.get('roc_auc', float('nan')):.4f} | "
                f"{row.get('pr_auc', float('nan')):.4f} | {row.get('f1', float('nan')):.4f} | "
                f"{row.get('precision', float('nan')):.4f} | {row.get('recall', float('nan')):.4f} | "
                f"{row.get('accuracy', float('nan')):.4f} | {row.get('false_alarm_rate', float('nan')):.4f} | "
                f"{row.get('missed_alarm_rate', float('nan')):.4f} |\n"
            )


def main() -> None:
    args = parse_args()
    datasets = ["ncmapss", "ims", "milling"] if args.dataset == "all" else [args.dataset]
    rows = []
    for ds in datasets:
        ds_args = argparse.Namespace(**vars(args))
        ds_args.dataset = ds
        if ds == "ncmapss":
            ds_args.window = min(args.window, 256)
            ds_args.n_block = min(args.n_block, 4)
            ds_args.batch = min(args.batch, 64)
        rows.append(train_one(ds_args))
    write_summary(Path(args.out_dir), rows)


if __name__ == "__main__":
    main()
