#!/usr/bin/env python3
"""Feature-subset ablations for anomaly time-scale localization.

This script retrains only the lightweight supervised attribution head.  The
conditional Glow detectors are not retrained.  For each reconstructible data
set, it follows the same 48/12 protocol used in the paper:

  - fit the wavelet code scorer on clean training windows;
  - train the attribution head on 48 synthetic injection variants;
  - test on 12 unseen variants;
  - repeat after removing or restricting wavelet-detail feature groups.

The current workspace contains the raw files needed to rebuild 15 of the 24
full-input tasks.  Missing external PCoE archives are logged rather than
silently skipped.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import evaluate_wavelet_detail_supervised_attribution_48train_unseen as base48  # noqa: E402
from evaluate_wavelet_detail_supervised_attribution_multi_injection import (  # noqa: E402
    SCALE_TO_ID,
    build_injected_set,
    choose_clean_windows,
    sanitize_features,
)
from run_pcoe_comprehensive_eval_report import DATASET_ORDER, DISPLAY_NAME, configure_args  # noqa: E402
from train_phm_raw_window_glow_anomaly import (  # noqa: E402
    fit_wavelet_code_scorer,
    make_data,
    set_seed,
    wavelet_code_stat_features,
)


RUN_ROOT = ROOT / "runs/full_input_epoch1000_reaudit_20260513/training_results"
OUT_DIR = ROOT / "runs/supplemental_baselines_20260520"
LOCAL_PHM_ROOT = ROOT / "PHM"
LOCAL_NEW_PCOE_ROOT = ROOT / "PHM_PCoE_new_downloads_2026-05-11"

TRAIN_INJECTIONS_48 = base48.TRAIN_INJECTIONS_48
UNSEEN_INJECTIONS_12 = (
    [s for s in base48.UNSEEN_INJECTIONS if s.scale == "short"][:4]
    + [s for s in base48.UNSEEN_INJECTIONS if s.scale == "middle"][:4]
    + [s for s in base48.UNSEEN_INJECTIONS if s.scale == "long"][:4]
)


def select_features(names: Sequence[str], variant: str) -> np.ndarray:
    arr = np.asarray(list(names), dtype=object)
    if variant == "All attribution features":
        return np.ones(len(arr), dtype=bool)
    if variant == "w/o detail energy":
        return np.asarray(["energy" not in n for n in arr], dtype=bool)
    if variant == "w/o peak statistics":
        return np.asarray([("topk" not in n and "max" not in n) for n in arr], dtype=bool)
    if variant == "w/o approximation features":
        return np.asarray(["approx" not in n for n in arr], dtype=bool)
    if variant == "mean-code only":
        return np.asarray([n.endswith("_mean_code") for n in arr], dtype=bool)
    if variant == "peak-code only":
        return np.asarray([("topk_code" in n or "max_code" in n) for n in arr], dtype=bool)
    if variant == "detail-energy only":
        return np.asarray(["energy" in n for n in arr], dtype=bool)
    if variant == "block-mean only":
        return np.asarray([("wavelet_block" in n and n.endswith("_mean_code")) for n in arr], dtype=bool)
    raise ValueError(f"Unknown feature ablation variant: {variant}")


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    out: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    for scale, scale_id in SCALE_TO_ID.items():
        mask = y_true == scale_id
        out[f"{scale}_accuracy"] = float(np.mean(y_pred[mask] == y_true[mask])) if np.any(mask) else np.nan
    return out


def evaluate_dataset(dataset: str, variants: Sequence[str], max_train: int = 160, max_eval: int = 120) -> List[Dict[str, object]]:
    run_dir = RUN_ROOT / dataset
    if not (run_dir / "final_metrics.json").exists():
        raise FileNotFoundError(f"No completed full-input run for {dataset}")

    args = configure_args(dataset, run_dir)
    args.phm_root = str(LOCAL_PHM_ROOT)
    args.new_pcoe_root = str(LOCAL_NEW_PCOE_ROOT)
    if hasattr(args, "ncmapss_data_dir"):
        args.ncmapss_data_dir = str(LOCAL_PHM_ROOT / "17. Turbofan Engine Degradation Simulation Data Set 2" / "data_set")
    args.cpu = True
    args.num_workers = 0
    set_seed(int(args.seed))

    train, val, eval_split, _ = make_data(args)
    train_clean = choose_clean_windows(train, max_train)
    eval_clean = choose_clean_windows(eval_split, max_eval)
    if len(train_clean) < 3 or len(eval_clean) < 3:
        raise ValueError(f"Too few clean windows: train={len(train_clean)} eval={len(eval_clean)}")

    scorer = fit_wavelet_code_scorer(train_clean, int(args.n_block))
    ref_source = val.x if len(val.x) >= 3 else train_clean
    ref_features, _ = wavelet_code_stat_features(ref_source.astype(np.float32), scorer)
    ref_features = sanitize_features(ref_features)
    x_train, y_train, feat_names, _ = build_injected_set(train_clean, scorer, ref_features, TRAIN_INJECTIONS_48)
    x_test, y_test, _, _ = build_injected_set(eval_clean, scorer, ref_features, UNSEEN_INJECTIONS_12)

    rows: List[Dict[str, object]] = []
    for variant in variants:
        mask = select_features(feat_names, variant)
        if not np.any(mask):
            raise ValueError(f"{variant} selected zero features")
        head = base48.make_head(int(args.seed))
        head.fit(x_train[:, mask], y_train)
        y_pred = head.predict(x_test[:, mask])
        row: Dict[str, object] = {
            "dataset": dataset,
            "display_name": DISPLAY_NAME.get(dataset, dataset),
            "variant": variant,
            "n_features": int(np.sum(mask)),
            "n_samples": int(len(y_test)),
            "n_train_windows": int(len(train_clean)),
            "n_eval_windows": int(len(eval_clean)),
        }
        row.update(eval_metrics(y_test, y_pred))
        rows.append(row)
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    variants = [
        "All attribution features",
        "w/o detail energy",
        "w/o peak statistics",
        "w/o approximation features",
        "mean-code only",
        "peak-code only",
        "detail-energy only",
        "block-mean only",
    ]
    metrics_path = OUT_DIR / "time_scale_feature_ablation_metrics.csv"
    rows: List[Dict[str, object]] = pd.read_csv(metrics_path).to_dict("records") if metrics_path.exists() else []
    done_datasets = {str(r["dataset"]) for r in rows}
    errors: List[Dict[str, object]] = []
    for dataset in DATASET_ORDER:
        if dataset in done_datasets:
            print(f"[skip] {dataset}", flush=True)
            continue
        try:
            print(f"[feature-ablation] {dataset}", flush=True)
            rows.extend(evaluate_dataset(dataset, variants))
        except Exception as exc:
            print(f"[error] {dataset}: {exc}", flush=True)
            errors.append({"dataset": dataset, "error": repr(exc)})

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "time_scale_feature_ablation_metrics.csv", index=False)
    if errors:
        pd.DataFrame(errors).to_csv(OUT_DIR / "time_scale_feature_ablation_errors.csv", index=False)

    if out.empty:
        raise RuntimeError("No feature-ablation rows were produced")
    mean = out.groupby("variant")[["n_features", "accuracy", "macro_f1", "short_accuracy", "middle_accuracy", "long_accuracy"]].mean()
    mean = mean.loc[[v for v in variants if v in mean.index]]
    lines = ["# Time-scale Localization Feature Ablations", ""]
    lines.append(f"Completed data sets: {out['dataset'].nunique()} / {len(DATASET_ORDER)}")
    lines.append("")
    lines.append("| Variant | Features | Short | Middle | Long | Overall | Macro-F1 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for variant, r in mean.iterrows():
        lines.append(
            f"| {variant} | {r.n_features:.0f} | {100*r.short_accuracy:.2f} | {100*r.middle_accuracy:.2f} | "
            f"{100*r.long_accuracy:.2f} | {100*r.accuracy:.2f} | {r.macro_f1:.4f} |"
        )
    (OUT_DIR / "time_scale_feature_ablation_metrics.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
