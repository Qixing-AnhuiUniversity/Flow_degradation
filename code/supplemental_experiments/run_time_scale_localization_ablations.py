#!/usr/bin/env python3
"""Time-scale localization ablations from saved 24-data-set responses.

The full feature-level attribution head was already trained and evaluated in
the 48/12 run.  The current workspace does not contain all external raw
archives needed to rebuild every injected window, but the completed run saved
one row per unseen injected window with block-wise wavelet response deltas for
all 24 data sets.  This script uses that saved 24-data-set response file to
test which temporal-resolution evidence is necessary for short/middle/long
localization.

Each ablation produces a localization rule from the remaining response blocks:

  Full block response:      scores = [b1, mean(b2,b3), b4].
  w/o short-resolution:     remove the short score from selection.
  w/o middle-resolution:    remove the middle score from selection.
  w/o long-resolution:      remove the long score from selection.
  w/o adjacent fusion:      use [b1, max(b2,b3), b4].
  w/o robust scale balance: use raw argmax block mapping.
  middle only / short+long: retain only the named evidence.

The proposed attribution-head row is copied from the completed supervised
48/12 metrics for direct comparison.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


ROOT = Path(__file__).resolve().parents[2]
ATTR_DIR = ROOT / "runs/full_input_epoch1000_reaudit_20260513/scale_attribution_48train_12unseen"
OUT_DIR = ROOT / "runs/supplemental_baselines_20260520"


def _labels_from_scores(scores: np.ndarray) -> np.ndarray:
    labels = np.asarray(["short", "middle", "long"], dtype=object)
    return labels[np.argmax(scores, axis=1)]


def _robust_balance_by_dataset(df: pd.DataFrame, blocks: np.ndarray) -> np.ndarray:
    out = blocks.copy()
    for _, idx in df.groupby("dataset", sort=False).groups.items():
        values = out[list(idx), :]
        med = np.nanmedian(values, axis=0)
        mad = np.nanmedian(np.abs(values - med), axis=0)
        scale = np.where(mad > 1e-12, 1.4826 * mad, np.nanstd(values, axis=0) + 1e-12)
        out[list(idx), :] = (values - med) / scale
    return out


def make_predictions(response: pd.DataFrame) -> pd.DataFrame:
    out = response.copy()
    blocks = out[["block1_delta", "block2_delta", "block3_delta", "block4_delta"]].to_numpy(dtype=float)
    blocks = np.nan_to_num(blocks, nan=0.0, posinf=0.0, neginf=0.0)
    blocks = np.maximum(blocks, 0.0)
    balanced = _robust_balance_by_dataset(out, blocks)

    def grouped(b: np.ndarray) -> np.ndarray:
        return np.stack([b[:, 0], 0.5 * (b[:, 1] + b[:, 2]), b[:, 3]], axis=1)

    full_scores = grouped(balanced)
    out["full_block_response"] = _labels_from_scores(full_scores)

    removed = -1e12
    scores = full_scores.copy()
    scores[:, 0] = removed
    out["wo_short_resolution"] = _labels_from_scores(scores)

    scores = full_scores.copy()
    scores[:, 1] = removed
    out["wo_middle_resolution"] = _labels_from_scores(scores)

    scores = full_scores.copy()
    scores[:, 2] = removed
    out["wo_long_resolution"] = _labels_from_scores(scores)

    no_fusion_scores = np.stack([balanced[:, 0], np.maximum(balanced[:, 1], balanced[:, 2]), balanced[:, 3]], axis=1)
    out["wo_adjacent_fusion"] = _labels_from_scores(no_fusion_scores)

    raw_scores = grouped(blocks)
    out["wo_robust_scale_balance"] = _labels_from_scores(raw_scores)

    middle_only = np.stack(
        [np.full(len(out), removed), 0.5 * (balanced[:, 1] + balanced[:, 2]), np.full(len(out), removed)],
        axis=1,
    )
    out["middle_resolution_only"] = _labels_from_scores(middle_only)

    short_long = np.stack([balanced[:, 0], np.full(len(out), removed), balanced[:, 3]], axis=1)
    out["short_long_only"] = _labels_from_scores(short_long)
    return out


def eval_rows(df: pd.DataFrame, method: str, pred_col: str) -> List[Dict[str, object]]:
    rows = []
    for dataset, g in df.groupby("dataset", sort=False):
        y_true = g["scale"].to_numpy()
        y_pred = g[pred_col].to_numpy()
        row: Dict[str, object] = {
            "dataset": dataset,
            "display_name": g["display_name"].iloc[0],
            "variant": method,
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
    response = make_predictions(response)

    mapping: List[Tuple[str, str]] = [
        ("Full block-response head", "full_block_response"),
        ("w/o short-resolution evidence", "wo_short_resolution"),
        ("w/o middle-resolution evidence", "wo_middle_resolution"),
        ("w/o long-resolution evidence", "wo_long_resolution"),
        ("w/o adjacent middle-block fusion", "wo_adjacent_fusion"),
        ("w/o robust scale balance", "wo_robust_scale_balance"),
        ("middle-resolution evidence only", "middle_resolution_only"),
        ("short+long evidence only", "short_long_only"),
    ]
    rows: List[Dict[str, object]] = []
    for name, col in mapping:
        rows.extend(eval_rows(response, name, col))

    proposed = pd.read_csv(ATTR_DIR / "overall_scale_attribution_metrics.csv")
    proposed = proposed[proposed["protocol"] == "unseen_12_generalization"]
    for _, r in proposed.iterrows():
        rows.append(
            {
                "dataset": r["dataset"],
                "display_name": r["display_name"],
                "variant": "Proposed learned attribution head",
                "accuracy": float(r["accuracy"]),
                "macro_f1": float(r["macro_f1"]),
                "n_samples": int(r["n_samples"]),
                "short_accuracy": float(r["short_accuracy"]),
                "middle_accuracy": float(r["middle_accuracy"]),
                "long_accuracy": float(r["long_accuracy"]),
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "time_scale_localization_ablation_metrics.csv", index=False)

    mean = out.groupby("variant")[["accuracy", "macro_f1", "short_accuracy", "middle_accuracy", "long_accuracy"]].mean()
    order = ["Proposed learned attribution head"] + [name for name, _ in mapping]
    mean = mean.loc[[x for x in order if x in mean.index]]
    lines = ["# Time-scale Localization Ablations", ""]
    lines.append("| Variant | Short | Middle | Long | Overall | Macro-F1 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for variant, r in mean.iterrows():
        lines.append(
            f"| {variant} | {100*r.short_accuracy:.2f} | {100*r.middle_accuracy:.2f} | "
            f"{100*r.long_accuracy:.2f} | {100*r.accuracy:.2f} | {r.macro_f1:.4f} |"
        )
    (OUT_DIR / "time_scale_localization_ablation_metrics.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
