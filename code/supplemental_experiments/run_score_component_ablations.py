#!/usr/bin/env python3
"""Score-component ablations from saved full-input 1000-step Glow runs.

This script does not retrain the flow.  It reuses the per-window scores saved
by the completed 24-data-set re-audit and recomputes anomaly metrics under the
same validation-normal thresholding rule.  The goal is to isolate how much each
score component contributes to detection:

  Proposed full score      saved multiscale_mean score.
  w/o raw residual         robust fusion without raw_feature_score.
  w/o block-level score    robust fusion without block latent scores.
  Glow score only          conditional-flow likelihood score only.
  Total NLL only           total code length only.
  Raw residual only        deterministic raw-window residual feature score.
  Block-level score only   mean of four block latent NLL scores.

All fusion variants fit robust normalization on validation-normal windows only,
then evaluate on the held-out normal/anomaly windows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[2]
SCORE_ROOT = ROOT / "runs/full_input_epoch1000_reaudit_20260513/training_results"
OUT_DIR = ROOT / "runs/supplemental_baselines_20260520"


def robust_stats(values: np.ndarray) -> Tuple[float, float]:
    med = float(np.nanmedian(values))
    q75, q25 = np.nanpercentile(values, [75, 25])
    iqr = float(q75 - q25)
    if iqr <= 1e-12:
        std = float(np.nanstd(values))
        iqr = std if std > 1e-12 else 1.0
    return med, iqr


def robust_z(eval_values: np.ndarray, val_values: np.ndarray) -> np.ndarray:
    med, iqr = robust_stats(val_values)
    return (eval_values - med) / iqr


def threshold_from_val(val_score: np.ndarray, k: float = 1.5) -> float:
    med, iqr = robust_stats(val_score)
    return med + k * iqr


def block_cols(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c.startswith("block") and c.endswith("_latent_nll")]


def component_scores(val: pd.DataFrame, eva: pd.DataFrame) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    bcols = block_cols(eva)
    val_block = val[bcols].mean(axis=1).to_numpy(dtype=float)
    eva_block = eva[bcols].mean(axis=1).to_numpy(dtype=float)

    val_total = val["total_nll"].to_numpy(dtype=float)
    eva_total = eva["total_nll"].to_numpy(dtype=float)
    val_glow = val["glow_score"].to_numpy(dtype=float)
    eva_glow = eva["glow_score"].to_numpy(dtype=float)
    val_raw = val["raw_feature_score"].to_numpy(dtype=float)
    eva_raw = eva["raw_feature_score"].to_numpy(dtype=float)

    def fuse(cols: Iterable[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
        val_parts = []
        eva_parts = []
        for v, e in cols:
            med, iqr = robust_stats(v)
            val_parts.append((v - med) / iqr)
            eva_parts.append((e - med) / iqr)
        return np.mean(np.stack(val_parts, axis=1), axis=1), np.mean(np.stack(eva_parts, axis=1), axis=1)

    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        "Proposed full score": (val["score"].to_numpy(dtype=float), eva["score"].to_numpy(dtype=float)),
        "Total NLL only": (val_total, eva_total),
        "Glow score only": (val_glow, eva_glow),
        "Raw residual only": (val_raw, eva_raw),
        "Block-level score only": (val_block, eva_block),
    }
    out["w/o raw residual"] = fuse([(val_total, eva_total), (val_glow, eva_glow), (val_block, eva_block)])
    out["w/o block-level score"] = fuse([(val_total, eva_total), (val_glow, eva_glow), (val_raw, eva_raw)])
    out["w/o raw residual and block score"] = fuse([(val_total, eva_total), (val_glow, eva_glow)])
    return out


def metrics_for(y_true: np.ndarray, score: np.ndarray, threshold: float) -> Dict[str, float]:
    pred = (score > threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, score)) if len(np.unique(y_true)) == 2 else np.nan,
        "pr_auc": float(average_precision_score(y_true, score)) if len(np.unique(y_true)) == 2 else np.nan,
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "false_alarm_rate": float(np.mean(pred[y_true == 0] == 1)) if np.any(y_true == 0) else np.nan,
        "missed_alarm_rate": float(np.mean(pred[y_true == 1] == 0)) if np.any(y_true == 1) else np.nan,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds_dir in sorted(p for p in SCORE_ROOT.iterdir() if p.is_dir()):
        val_path = ds_dir / "val_normal_scores.csv"
        eval_path = ds_dir / "eval_anomaly_scores.csv"
        if not val_path.exists() or not eval_path.exists():
            continue
        val = pd.read_csv(val_path)
        eva = pd.read_csv(eval_path)
        mask = eva["label"].to_numpy(dtype=float) >= 0
        eva = eva.loc[mask].reset_index(drop=True)
        y_true = (eva["label"].to_numpy(dtype=float) > 0).astype(int)
        for variant, (val_score, eval_score) in component_scores(val, eva).items():
            threshold = threshold_from_val(val_score)
            row = {"dataset": ds_dir.name, "variant": variant, "threshold": threshold, "n_eval": int(len(y_true))}
            row.update(metrics_for(y_true, eval_score, threshold))
            rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "score_component_ablation_metrics.csv", index=False)

    mean = out.groupby("variant")[["roc_auc", "pr_auc", "f1", "precision", "recall", "false_alarm_rate", "missed_alarm_rate"]].mean()
    order = [
        "Proposed full score",
        "w/o raw residual",
        "w/o block-level score",
        "w/o raw residual and block score",
        "Glow score only",
        "Total NLL only",
        "Raw residual only",
        "Block-level score only",
    ]
    mean = mean.loc[[x for x in order if x in mean.index]]
    lines = ["# Score Component Ablations", ""]
    lines.append("| Variant | ROC-AUC | PR-AUC | F1 | Precision | Recall | FAR | MAR |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for variant, r in mean.iterrows():
        lines.append(
            f"| {variant} | {r.roc_auc:.4f} | {r.pr_auc:.4f} | {r.f1:.4f} | "
            f"{r.precision:.4f} | {r.recall:.4f} | {r.false_alarm_rate:.4f} | {r.missed_alarm_rate:.4f} |"
        )
    (OUT_DIR / "score_component_ablation_metrics.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
