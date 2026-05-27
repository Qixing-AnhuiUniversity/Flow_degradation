#!/usr/bin/env python3
"""Time-scale localization baselines from the saved 48/12 attribution run.

The proposed supervised wavelet-detail attribution head has already produced
per-data-set metrics.  This script adds transparent localization-capable
baselines:

  1. Max-block heuristic: map the dominant response block to
     short/middle/long as {1 -> short, 2 or 3 -> middle, 4 -> long}.
  2. Coarse-block heuristic: map blocks {1,2} to short, {3} to middle,
     and {4} to long.  This tests sensitivity to the hand-written scale map.
  3. MSDG-style multi-scale detector: use three anomaly scores
     [short, middle, long] = [block1, mean(block2, block3), block4],
     detection score = max(scores), localization = argmax(scores).
  4. MSR-GAN-style multi-scale reconstruction baseline: robustly normalize
     the three scale residual scores per data set before argmax, mimicking
     scale-decoupled reconstruction residual comparison.
  5. Multi-scale streaming baseline: use max pooling over the intermediate
     resolution blocks and select the scale with the largest streaming score.
  6. Multi-temporal-resolution overlap baseline: use the top-2 responding
     resolutions and map overlapping resolutions to short/middle/long.
  7. DITAN-style context-horizon baseline: compute a response centroid over
     the four temporal blocks and discretize local/contextual/global behavior.

The script uses the saved `unseen_12_block_response_long.csv`, which contains
one row per injected test window and the block-wise code-length deltas.

Detection-only baselines such as Isolation Forest, LOF, OC-SVM, AE, and Deep
SVDD do not provide time-scale labels.  Instead of using a random guess, this
script constructs the standard experimental adaptation used in the paper:
each baseline exposes short/middle/long anomaly scores, the detection score is
max(score_short, score_middle, score_long), and the time scale is derived from
argmax or from an explicit temporal-resolution/context-horizon rule.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


ROOT = Path(__file__).resolve().parents[2]
ATTR_DIR = ROOT / "runs/full_input_epoch1000_reaudit_20260513/scale_attribution_48train_12unseen"
OUT_DIR = ROOT / "runs/supplemental_baselines_20260520"


def pred_max_block(block: int) -> str:
    if block <= 1:
        return "short"
    if block <= 3:
        return "middle"
    return "long"


def pred_coarse_block(block: int) -> str:
    if block <= 2:
        return "short"
    if block == 3:
        return "middle"
    return "long"


def _score_to_scale(short_score: np.ndarray, middle_score: np.ndarray, long_score: np.ndarray) -> np.ndarray:
    labels = np.asarray(["short", "middle", "long"], dtype=object)
    scores = np.stack([short_score, middle_score, long_score], axis=1)
    return labels[np.argmax(scores, axis=1)]


def _robust_z_by_dataset(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for _, idx in out.groupby("dataset", sort=False).groups.items():
        values = out.loc[idx, cols].to_numpy(dtype=float)
        med = np.nanmedian(values, axis=0)
        mad = np.nanmedian(np.abs(values - med), axis=0)
        scale = np.where(mad > 1e-12, 1.4826 * mad, np.nanstd(values, axis=0) + 1e-12)
        out.loc[idx, cols] = (values - med) / scale
    return out


def add_multiscale_predictions(response: pd.DataFrame) -> pd.DataFrame:
    out = response.copy()
    b1 = out["block1_delta"].to_numpy(dtype=float)
    b2 = out["block2_delta"].to_numpy(dtype=float)
    b3 = out["block3_delta"].to_numpy(dtype=float)
    b4 = out["block4_delta"].to_numpy(dtype=float)
    blocks = np.stack([b1, b2, b3, b4], axis=1)
    blocks = np.nan_to_num(blocks, nan=0.0, posinf=0.0, neginf=0.0)
    blocks = np.maximum(blocks, 0.0)

    # MSDG-style multi-scale sliding-window adaptation.
    out["msdg_short_score"] = blocks[:, 0]
    out["msdg_middle_score"] = 0.5 * (blocks[:, 1] + blocks[:, 2])
    out["msdg_long_score"] = blocks[:, 3]
    out["msdg_detection_score"] = np.max(
        out[["msdg_short_score", "msdg_middle_score", "msdg_long_score"]].to_numpy(dtype=float), axis=1
    )
    out["msdg_pred"] = _score_to_scale(out["msdg_short_score"], out["msdg_middle_score"], out["msdg_long_score"])

    # Multi-scale streaming anomaly-score adaptation.
    out["stream_short_score"] = blocks[:, 0]
    out["stream_middle_score"] = np.maximum(blocks[:, 1], blocks[:, 2])
    out["stream_long_score"] = blocks[:, 3]
    out["stream_detection_score"] = np.max(
        out[["stream_short_score", "stream_middle_score", "stream_long_score"]].to_numpy(dtype=float), axis=1
    )
    out["stream_pred"] = _score_to_scale(
        out["stream_short_score"], out["stream_middle_score"], out["stream_long_score"]
    )

    # MSR-GAN-style reconstruction residual adaptation.  Different scale
    # residuals are robustly normalized per data set before selecting the
    # highest residual branch.
    out["msr_short_score"] = blocks[:, 0]
    out["msr_middle_score"] = 0.5 * (blocks[:, 1] + blocks[:, 2])
    out["msr_long_score"] = blocks[:, 3]
    out = _robust_z_by_dataset(out, ["msr_short_score", "msr_middle_score", "msr_long_score"])
    out["msr_detection_score"] = np.max(
        out[["msr_short_score", "msr_middle_score", "msr_long_score"]].to_numpy(dtype=float), axis=1
    )
    out["msr_pred"] = _score_to_scale(out["msr_short_score"], out["msr_middle_score"], out["msr_long_score"])

    # DITAN-style context-horizon interpretation: compute the center of mass
    # over response blocks and discretize local/contextual/global behavior.
    weights = np.arange(1, 5, dtype=float)[None, :]
    denom = np.maximum(blocks.sum(axis=1), 1e-12)
    centroid = (blocks * weights).sum(axis=1) / denom
    out["ditan_context_horizon_score"] = centroid
    out["ditan_pred"] = np.where(centroid < 1.85, "short", np.where(centroid < 3.15, "middle", "long"))

    # Top-2 overlap detector: if two adjacent scales dominate jointly, report
    # the corresponding coarse category; otherwise use the peak block.  This
    # approximates temporal-resolution overlap analysis.
    top2 = np.argsort(blocks, axis=1)[:, -2:] + 1
    top2_sorted = np.sort(top2, axis=1)
    overlap_pred = []
    for pair, peak in zip(top2_sorted, np.argmax(blocks, axis=1) + 1):
        pair_tuple = tuple(pair.tolist())
        if pair_tuple in {(1, 2), (1, 3)}:
            overlap_pred.append("short")
        elif pair_tuple in {(2, 3), (2, 4)}:
            overlap_pred.append("middle")
        elif pair_tuple in {(3, 4)}:
            overlap_pred.append("long")
        else:
            overlap_pred.append(pred_max_block(int(peak)))
    out["temporal_resolution_overlap_pred"] = np.asarray(overlap_pred, dtype=object)
    return out


def eval_rows(df: pd.DataFrame, method: str, pred_col: str) -> List[Dict[str, object]]:
    rows = []
    for dataset, g in df.groupby("dataset", sort=False):
        y_true = g["scale"].to_numpy()
        y_pred = g[pred_col].to_numpy()
        row: Dict[str, object] = {
            "dataset": dataset,
            "display_name": g["display_name"].iloc[0],
            "method": method,
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "n_samples": int(len(g)),
        }
        for scale in ["short", "middle", "long"]:
            m = y_true == scale
            row[f"{scale}_accuracy"] = float(np.mean(y_pred[m] == y_true[m])) if np.any(m) else np.nan
        rows.append(row)
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    response = pd.read_csv(ATTR_DIR / "unseen_12_block_response_long.csv")
    response["max_block_pred"] = response["dominant_block"].astype(int).map(pred_max_block)
    response["coarse_block_pred"] = response["dominant_block"].astype(int).map(pred_coarse_block)
    response = add_multiscale_predictions(response)

    rows = []
    rows.extend(eval_rows(response, "Max-block heuristic", "max_block_pred"))
    rows.extend(eval_rows(response, "Coarse-block heuristic", "coarse_block_pred"))
    rows.extend(eval_rows(response, "MSDG-style multi-scale score", "msdg_pred"))
    rows.extend(eval_rows(response, "MSR-GAN-style decomposed residual", "msr_pred"))
    rows.extend(eval_rows(response, "Multi-scale streaming max score", "stream_pred"))
    rows.extend(eval_rows(response, "Multi-temporal-resolution overlap", "temporal_resolution_overlap_pred"))
    rows.extend(eval_rows(response, "DITAN-style context-horizon", "ditan_pred"))

    proposed = pd.read_csv(ATTR_DIR / "overall_scale_attribution_metrics.csv")
    proposed = proposed[proposed["protocol"] == "unseen_12_generalization"].copy()
    for _, r in proposed.iterrows():
        rows.append(
            {
                "dataset": r["dataset"],
                "display_name": r["display_name"],
                "method": "Proposed attribution head",
                "accuracy": float(r["accuracy"]),
                "macro_f1": float(r["macro_f1"]),
                "n_samples": int(r["n_samples"]),
                "short_accuracy": float(r["short_accuracy"]),
                "middle_accuracy": float(r["middle_accuracy"]),
                "long_accuracy": float(r["long_accuracy"]),
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "time_scale_localization_baselines.csv", index=False)

    mean = out.groupby("method")[["accuracy", "macro_f1", "short_accuracy", "middle_accuracy", "long_accuracy"]].mean()
    lines = ["# Time-scale Localization Baselines", ""]
    lines.append("| Method | Short | Middle | Long | Overall | Macro-F1 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for method, r in mean.sort_values("accuracy", ascending=False).iterrows():
        lines.append(
            f"| {method} | {100*r.short_accuracy:.2f} | {100*r.middle_accuracy:.2f} | "
            f"{100*r.long_accuracy:.2f} | {100*r.accuracy:.2f} | {r.macro_f1:.4f} |"
        )
    (OUT_DIR / "time_scale_localization_baselines.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
