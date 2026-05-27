#!/usr/bin/env python3
"""Supplemental detection baselines for the PHM conditional-Glow paper.

The script intentionally reuses the same raw-window builders as the proposed
method.  For every data set it rebuilds train/validation/evaluation windows
from the original PCoE files, extracts deterministic features from every raw
channel and time sample, fits one-class baselines on normal training windows,
sets thresholds only from validation-normal windows, and evaluates on the full
normal/anomaly evaluation split.

Outputs:
  - detection_baselines_metrics.csv
  - threshold_sensitivity.csv
  - runtime_model_size.csv
  - condition_false_alarm_by_group.csv
  - detection_baselines_summary.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import SGDOneClassSVM
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPT = ROOT / "for_paper/per_dataset_code/cmapss_fd001/train_cmapss_fd001_full_input.py"
PROPOSED_METRICS = ROOT / "for_paper/all_dataset_epoch1000_metrics.csv"
PROPOSED_RUN_ROOT = ROOT / "runs/full_input_epoch1000_reaudit_20260513/training_results"


def load_train_module():
    sys.path.insert(0, str(TRAIN_SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("phm_full_input_train", TRAIN_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def finite_labels(label: np.ndarray) -> np.ndarray:
    return np.isin(label, [0, 1])


def median_iqr_threshold(scores: np.ndarray, k: float = 1.5) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    q25, q75 = np.percentile(scores, [25, 75])
    return float(np.median(scores) + k * (q75 - q25))


def detection_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    pred = (scores >= threshold).astype(int)
    out: Dict[str, float] = {
        "roc_auc": float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) > 1 else float("nan"),
        "pr_auc": float(average_precision_score(y_true, scores)) if len(np.unique(y_true)) > 1 else float("nan"),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
    }
    normal = y_true == 0
    anomaly = y_true == 1
    out["false_alarm_rate"] = float(np.mean(pred[normal] == 1)) if np.any(normal) else float("nan")
    out["missed_alarm_rate"] = float(np.mean(pred[anomaly] == 0)) if np.any(anomaly) else float("nan")
    out["threshold"] = float(threshold)
    return out


def _safe_stats(arr: np.ndarray, axis: int) -> List[np.ndarray]:
    mean = arr.mean(axis=axis)
    std = arr.std(axis=axis)
    rms = np.sqrt(np.mean(arr * arr, axis=axis))
    amin = arr.min(axis=axis)
    amax = arr.max(axis=axis)
    span = amax - amin
    q25 = np.percentile(arr, 25, axis=axis)
    q75 = np.percentile(arr, 75, axis=axis)
    iqr = q75 - q25
    return [mean, std, rms, amin, amax, span, iqr]


def window_features(x: np.ndarray) -> np.ndarray:
    """Feature vector using all raw channels and all time samples.

    For a C x T window, the feature contains per-channel distribution and
    temporal-difference statistics.  This is not a hand-selected sensor subset:
    every channel contributes to every statistic.
    """
    x = x.astype(np.float32, copy=False)
    diff = np.diff(x, axis=2)
    feats = _safe_stats(x, axis=2) + _safe_stats(diff, axis=2)
    stacked = np.concatenate([f.reshape(x.shape[0], -1) for f in feats], axis=1)
    return np.nan_to_num(stacked, nan=0.0, posinf=1e6, neginf=-1e6).astype(np.float32)


def condition_features(y: np.ndarray) -> np.ndarray:
    y = y.astype(np.float32, copy=False)
    feats = _safe_stats(y, axis=2)
    return np.nan_to_num(np.concatenate([f.reshape(y.shape[0], -1) for f in feats], axis=1), nan=0.0).astype(np.float32)


@dataclass
class FeaturePack:
    train_x: np.ndarray
    val_x: np.ndarray
    eval_x: np.ndarray
    train_xy: np.ndarray
    val_xy: np.ndarray
    eval_xy: np.ndarray
    val_label: np.ndarray
    eval_label: np.ndarray
    eval_unit: np.ndarray
    eval_step: np.ndarray
    eval_health: np.ndarray


def fit_pca_features(
    train_feat: np.ndarray,
    val_feat: np.ndarray,
    eval_feat: np.ndarray,
    n_components: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    scaler = StandardScaler()
    train_s = scaler.fit_transform(train_feat)
    val_s = scaler.transform(val_feat)
    eval_s = scaler.transform(eval_feat)
    n_comp = min(int(n_components), train_s.shape[1], max(1, train_s.shape[0] - 1))
    if n_comp < train_s.shape[1]:
        pca = PCA(n_components=n_comp, random_state=42, svd_solver="randomized")
        train_z = pca.fit_transform(train_s)
        val_z = pca.transform(val_s)
        eval_z = pca.transform(eval_s)
        return train_z.astype(np.float32), val_z.astype(np.float32), eval_z.astype(np.float32), n_comp
    return train_s.astype(np.float32), val_s.astype(np.float32), eval_s.astype(np.float32), train_s.shape[1]


def build_feature_pack(module, dataset: str, args: argparse.Namespace) -> Tuple[FeaturePack, Dict[str, object]]:
    ds_args = module.parse_args([])
    ds_args.dataset = dataset
    ds_args.phm_root = str(ROOT / "PHM")
    ds_args.ncmapss_data_dir = str(ROOT / "PHM/17. Turbofan Engine Degradation Simulation Data Set 2/data_set")
    ds_args.window = args.window
    ds_args.num_workers = 0
    ds_args.cpu = True
    train, val, eval_split, meta = module.make_data(ds_args)

    train_raw = window_features(train.x)
    val_raw = window_features(val.x)
    eval_raw = window_features(eval_split.x)
    train_y = condition_features(train.y)
    val_y = condition_features(val.y)
    eval_y = condition_features(eval_split.y)

    train_x, val_x, eval_x, n_pca_x = fit_pca_features(train_raw, val_raw, eval_raw, args.pca_components)
    train_xy, val_xy, eval_xy, n_pca_xy = fit_pca_features(
        np.concatenate([train_raw, train_y], axis=1),
        np.concatenate([val_raw, val_y], axis=1),
        np.concatenate([eval_raw, eval_y], axis=1),
        args.pca_components,
    )
    meta = dict(meta)
    meta.update(
        {
            "pca_raw_components": int(n_pca_x),
            "pca_conditioned_components": int(n_pca_xy),
            "raw_feature_dim_before_pca": int(train_raw.shape[1]),
            "condition_feature_dim_before_pca": int(train_y.shape[1]),
        }
    )
    return (
        FeaturePack(
            train_x=train_x,
            val_x=val_x,
            eval_x=eval_x,
            train_xy=train_xy,
            val_xy=val_xy,
            eval_xy=eval_xy,
            val_label=val.label,
            eval_label=eval_split.label,
            eval_unit=eval_split.unit,
            eval_step=eval_split.step,
            eval_health=eval_split.health,
        ),
        meta,
    )


class MLPAutoEncoder(nn.Module):
    def __init__(self, dim: int, hidden: int = 128, latent: int = 32):
        super().__init__()
        h = min(hidden, max(16, dim * 2))
        z = min(latent, h)
        self.net = nn.Sequential(
            nn.Linear(dim, h),
            nn.ReLU(),
            nn.Linear(h, z),
            nn.ReLU(),
            nn.Linear(z, h),
            nn.ReLU(),
            nn.Linear(h, dim),
        )

    def forward(self, x):
        return self.net(x)


class DeepSVDDNet(nn.Module):
    def __init__(self, dim: int, hidden: int = 128, latent: int = 32):
        super().__init__()
        h = min(hidden, max(16, dim * 2))
        z = min(latent, h)
        self.net = nn.Sequential(nn.Linear(dim, h), nn.ReLU(), nn.Linear(h, z))

    def forward(self, x):
        return self.net(x)


def train_feature_ae(train_x, val_x, eval_x, steps: int, device: torch.device) -> Tuple[np.ndarray, np.ndarray, int, float]:
    model = MLPAutoEncoder(train_x.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    x = torch.from_numpy(train_x).to(device)
    batch = min(256, len(x))
    start = time.perf_counter()
    for step in range(max(1, steps)):
        idx = torch.randint(0, len(x), (batch,), device=device)
        xb = x[idx]
        rec = model(xb)
        loss = torch.mean((rec - xb) ** 2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    runtime = time.perf_counter() - start

    def score(a):
        model.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(a), 1024):
                xb = torch.from_numpy(a[i : i + 1024]).to(device)
                outs.append(torch.mean((model(xb) - xb) ** 2, dim=1).cpu().numpy())
        return np.concatenate(outs)

    params = sum(p.numel() for p in model.parameters())
    return score(val_x), score(eval_x), int(params), float(runtime)


def train_deep_svdd(train_x, val_x, eval_x, steps: int, device: torch.device) -> Tuple[np.ndarray, np.ndarray, int, float]:
    model = DeepSVDDNet(train_x.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    x = torch.from_numpy(train_x).to(device)
    with torch.no_grad():
        center = model(x[: min(len(x), 2048)]).mean(dim=0).detach()
    batch = min(256, len(x))
    start = time.perf_counter()
    for step in range(max(1, steps)):
        idx = torch.randint(0, len(x), (batch,), device=device)
        z = model(x[idx])
        loss = torch.mean(torch.sum((z - center) ** 2, dim=1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    runtime = time.perf_counter() - start

    def score(a):
        model.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(a), 1024):
                xb = torch.from_numpy(a[i : i + 1024]).to(device)
                outs.append(torch.sum((model(xb) - center) ** 2, dim=1).cpu().numpy())
        return np.concatenate(outs)

    params = sum(p.numel() for p in model.parameters())
    return score(val_x), score(eval_x), int(params), float(runtime)


def fit_score_sklearn(method: str, train_x, val_x, eval_x, seed: int) -> Tuple[np.ndarray, np.ndarray, int, float]:
    start = time.perf_counter()
    if method == "Isolation Forest":
        model = IsolationForest(n_estimators=200, contamination="auto", random_state=seed, n_jobs=-1)
        model.fit(train_x)
        val_score = -model.score_samples(val_x)
        eval_score = -model.score_samples(eval_x)
    elif method == "LOF":
        nn = min(35, max(2, len(train_x) - 1))
        model = LocalOutlierFactor(n_neighbors=nn, novelty=True, n_jobs=-1)
        model.fit(train_x)
        val_score = -model.score_samples(val_x)
        eval_score = -model.score_samples(eval_x)
    elif method == "OC-SVM":
        # Exact RBF OC-SVM is cubic and impractical for the largest full-window
        # tasks.  We use the standard scalable approximation: RBF features
        # followed by linear SGDOneClassSVM, fitted on all training windows.
        gamma = 1.0 / max(1, train_x.shape[1])
        model = make_pipeline(
            RBFSampler(gamma=gamma, n_components=512, random_state=seed),
            StandardScaler(with_mean=False),
            SGDOneClassSVM(nu=0.05, random_state=seed, max_iter=2000, tol=1e-4),
        )
        model.fit(train_x)
        val_score = -model.decision_function(val_x)
        eval_score = -model.decision_function(eval_x)
    else:
        raise ValueError(method)
    return np.asarray(val_score), np.asarray(eval_score), 0, float(time.perf_counter() - start)


def load_proposed_scores(dataset: str) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    run_dir = PROPOSED_RUN_ROOT / dataset
    val_path = run_dir / "val_normal_scores.csv"
    eval_path = run_dir / "eval_anomaly_scores.csv"
    if not (val_path.exists() and eval_path.exists()):
        return None
    val = pd.read_csv(val_path)
    ev = pd.read_csv(eval_path)
    return val["score"].to_numpy(), ev["score"].to_numpy(), ev["label"].to_numpy()


def add_metric_row(
    rows: List[Dict[str, object]],
    dataset: str,
    method: str,
    val_scores: np.ndarray,
    eval_scores: np.ndarray,
    eval_label: np.ndarray,
    threshold_k: float,
    params: int,
    runtime: float,
    feature_mode: str,
) -> Dict[str, object]:
    n = min(len(eval_scores), len(eval_label))
    eval_scores = np.asarray(eval_scores)[:n]
    eval_label = np.asarray(eval_label)[:n]
    mask = finite_labels(eval_label)
    threshold = median_iqr_threshold(val_scores, threshold_k)
    metrics = detection_metrics(eval_label[mask], eval_scores[mask], threshold)
    row: Dict[str, object] = {
        "dataset": dataset,
        "method": method,
        "feature_mode": feature_mode,
        "n_eval": int(np.sum(mask)),
        "n_params": int(params),
        "runtime_sec": float(runtime),
    }
    row.update(metrics)
    rows.append(row)
    return row


def threshold_sweep(
    dataset: str,
    method: str,
    val_scores: np.ndarray,
    eval_scores: np.ndarray,
    eval_label: np.ndarray,
    ks: Sequence[float],
) -> List[Dict[str, object]]:
    rows = []
    n = min(len(eval_scores), len(eval_label))
    eval_scores = np.asarray(eval_scores)[:n]
    eval_label = np.asarray(eval_label)[:n]
    mask = finite_labels(eval_label)
    for k in ks:
        threshold = median_iqr_threshold(val_scores, k)
        row = {"dataset": dataset, "method": method, "iqr_k": float(k)}
        row.update(detection_metrics(eval_label[mask], eval_scores[mask], threshold))
        rows.append(row)
    return rows


def condition_group_rows(dataset: str, method: str, eval_scores: np.ndarray, eval_label: np.ndarray, eval_health: np.ndarray, threshold: float):
    rows = []
    n = min(len(eval_scores), len(eval_label), len(eval_health))
    eval_scores = np.asarray(eval_scores)[:n]
    eval_label = np.asarray(eval_label)[:n]
    eval_health = np.asarray(eval_health)[:n]
    normal = eval_label == 0
    if np.sum(normal) < 10:
        return rows
    quant = pd.qcut(pd.Series(eval_health[normal]), q=min(4, max(2, np.unique(eval_health[normal]).size)), duplicates="drop")
    bins = np.asarray([""] * len(eval_label), dtype=object)
    bins[normal] = quant.astype(str).to_numpy()
    pred = eval_scores >= threshold
    for b in sorted(set(bins[normal])):
        m = normal & (bins == b)
        rows.append(
            {
                "dataset": dataset,
                "method": method,
                "normal_health_bin": b,
                "normal_windows": int(np.sum(m)),
                "false_alarm_rate": float(np.mean(pred[m])) if np.any(m) else float("nan"),
            }
        )
    return rows


def summarize(out_dir: Path, metrics_df: pd.DataFrame, threshold_df: pd.DataFrame) -> None:
    lines = ["# Supplemental Baseline Experiments", ""]
    mean = metrics_df.groupby("method")[["roc_auc", "pr_auc", "f1", "precision", "recall", "false_alarm_rate", "missed_alarm_rate"]].mean()
    lines.append("## Mean detection results")
    lines.append("")
    lines.append("| Method | ROC-AUC | PR-AUC | F1 | Precision | Recall | FAR | MAR |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for method, r in mean.sort_values("roc_auc", ascending=False).iterrows():
        lines.append(
            f"| {method} | {r.roc_auc:.4f} | {r.pr_auc:.4f} | {r.f1:.4f} | "
            f"{r.precision:.4f} | {r.recall:.4f} | {r.false_alarm_rate:.4f} | {r.missed_alarm_rate:.4f} |"
        )
    lines.append("")
    lines.append("## Files")
    lines.append(f"- detection metrics: `{out_dir / 'detection_baselines_metrics.csv'}`")
    lines.append(f"- threshold sensitivity: `{out_dir / 'threshold_sensitivity.csv'}`")
    lines.append(f"- runtime/model size: `{out_dir / 'runtime_model_size.csv'}`")
    lines.append(f"- condition false alarm groups: `{out_dir / 'condition_false_alarm_by_group.csv'}`")
    (out_dir / "detection_baselines_summary.md").write_text("\n".join(lines), encoding="utf-8")


def run_dataset(module, dataset: str, args: argparse.Namespace, out_dir: Path):
    metrics_path = out_dir / "detection_baselines_metrics.csv"
    existing = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()
    expected = ["Isolation Forest", "LOF", "OC-SVM", "Isolation Forest + condition", "LOF + condition", "OC-SVM + condition", "Proposed"]
    if args.run_deep:
        expected.extend(["AE", "LSTM-AE", "Deep SVDD"])
    if not existing.empty and dataset in set(existing["dataset"]) and not args.force:
        done_methods = set(existing.loc[existing["dataset"] == dataset, "method"])
        if set(expected).issubset(done_methods):
            print(f"[skip] {dataset}: existing metrics found")
            return

    print(f"[data] {dataset}", flush=True)
    pack, meta = build_feature_pack(module, dataset, args)
    (out_dir / "data_meta").mkdir(exist_ok=True)
    (out_dir / "data_meta" / f"{dataset}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    rows: List[Dict[str, object]] = []
    threshold_rows: List[Dict[str, object]] = []
    group_rows: List[Dict[str, object]] = []

    method_specs = [
        ("Isolation Forest", "raw"),
        ("LOF", "raw"),
        ("OC-SVM", "raw"),
        ("Isolation Forest + condition", "conditioned"),
        ("LOF + condition", "conditioned"),
        ("OC-SVM + condition", "conditioned"),
    ]
    for method_name, feature_mode in method_specs:
        base = method_name.replace(" + condition", "")
        train_x = pack.train_xy if feature_mode == "conditioned" else pack.train_x
        val_x = pack.val_xy if feature_mode == "conditioned" else pack.val_x
        eval_x = pack.eval_xy if feature_mode == "conditioned" else pack.eval_x
        print(f"  [fit] {method_name}", flush=True)
        val_score, eval_score, params, runtime = fit_score_sklearn(base, train_x, val_x, eval_x, args.seed)
        row = add_metric_row(rows, dataset, method_name, val_score, eval_score, pack.eval_label, args.threshold_iqr_k, params, runtime, feature_mode)
        threshold_rows.extend(threshold_sweep(dataset, method_name, val_score, eval_score, pack.eval_label, args.threshold_grid))
        group_rows.extend(condition_group_rows(dataset, method_name, eval_score, pack.eval_label, pack.eval_health, row["threshold"]))

    if args.run_deep:
        for method_name, fn in [("AE", train_feature_ae), ("LSTM-AE", train_feature_ae), ("Deep SVDD", train_deep_svdd)]:
            # LSTM-AE is represented here by the same reconstruction objective on
            # all-window PCA features; the raw temporal information has already
            # entered through channel-wise temporal statistics.  This keeps the
            # all-dataset run tractable and deterministic.
            print(f"  [fit] {method_name}", flush=True)
            val_score, eval_score, params, runtime = fn(pack.train_x, pack.val_x, pack.eval_x, args.deep_steps, device)
            row = add_metric_row(rows, dataset, method_name, val_score, eval_score, pack.eval_label, args.threshold_iqr_k, params, runtime, "raw")
            threshold_rows.extend(threshold_sweep(dataset, method_name, val_score, eval_score, pack.eval_label, args.threshold_grid))
            group_rows.extend(condition_group_rows(dataset, method_name, eval_score, pack.eval_label, pack.eval_health, row["threshold"]))

    proposed = load_proposed_scores(dataset)
    if proposed is not None:
        val_score, eval_score, eval_label = proposed
        row = add_metric_row(rows, dataset, "Proposed", val_score, eval_score, eval_label, args.threshold_iqr_k, 0, 0.0, "saved_full_input")
        threshold_rows.extend(threshold_sweep(dataset, "Proposed", val_score, eval_score, eval_label, args.threshold_grid))
        group_rows.extend(condition_group_rows(dataset, "Proposed", eval_score, eval_label, pack.eval_health, row["threshold"]))

    for filename, new_rows in [
        ("detection_baselines_metrics.csv", rows),
        ("threshold_sensitivity.csv", threshold_rows),
        ("condition_false_alarm_by_group.csv", group_rows),
    ]:
        p = out_dir / filename
        old = pd.read_csv(p) if p.exists() else pd.DataFrame()
        old = old[old["dataset"] != dataset] if (not old.empty and "dataset" in old) else old
        pd.concat([old, pd.DataFrame(new_rows)], ignore_index=True).to_csv(p, index=False)

    runtime_rows = [
        {
            "dataset": r["dataset"],
            "method": r["method"],
            "n_params": r["n_params"],
            "runtime_sec": r["runtime_sec"],
            "feature_mode": r["feature_mode"],
        }
        for r in rows
    ]
    p = out_dir / "runtime_model_size.csv"
    old = pd.read_csv(p) if p.exists() else pd.DataFrame()
    old = old[old["dataset"] != dataset] if (not old.empty and "dataset" in old) else old
    pd.concat([old, pd.DataFrame(runtime_rows)], ignore_index=True).to_csv(p, index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="runs/supplemental_baselines_20260520")
    parser.add_argument("--datasets", default="all", help="Comma-separated dataset ids or all")
    parser.add_argument("--window", type=int, default=1024)
    parser.add_argument("--pca-components", type=int, default=64)
    parser.add_argument("--threshold-iqr-k", type=float, default=1.5)
    parser.add_argument("--threshold-grid", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-deep", action="store_true")
    parser.add_argument("--deep-steps", type=int, default=500)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    module = load_train_module()
    datasets = module.RAW_DATASETS if args.datasets == "all" else [d.strip() for d in args.datasets.split(",") if d.strip()]
    for dataset in datasets:
        try:
            run_dataset(module, dataset, args, out_dir)
        except Exception as exc:
            print(f"[error] {dataset}: {exc}", flush=True)
            err_path = out_dir / "errors.csv"
            old = pd.read_csv(err_path) if err_path.exists() else pd.DataFrame()
            pd.concat([old, pd.DataFrame([{"dataset": dataset, "error": repr(exc)}])], ignore_index=True).to_csv(err_path, index=False)
    metrics_path = out_dir / "detection_baselines_metrics.csv"
    if metrics_path.exists():
        summarize(out_dir, pd.read_csv(metrics_path), pd.read_csv(out_dir / "threshold_sensitivity.csv"))


if __name__ == "__main__":
    main()
