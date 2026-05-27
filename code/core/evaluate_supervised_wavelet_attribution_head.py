#!/usr/bin/env python3
"""Evaluate a supervised wavelet-detail attribution head.

The main Glow score is still used for anomaly detection.  This script trains a
separate lightweight calibration head on artificially injected normal windows:
short burst -> shallow scale, slow drift -> middle scale, sustained shift ->
long scale.  The head consumes per-scale wavelet code-length statistics and
predicts the dominant anomaly time scale.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from run_injected_scale_response_experiment import (
    INJECTORS,
    choose_normal_windows,
    grouped_target_indices,
)
from train_phm_raw_window_glow_anomaly import (
    RAW_DATASETS,
    fit_wavelet_code_scorer,
    make_data,
    parse_args,
    robust_normalize,
    wavelet_code_stat_features,
)


ROOT = Path(__file__).resolve().parent
RUN_ROOT = ROOT / "runs" / "phm_all_raw_window_glow_1000iter_expanded"
OUT_DIR = ROOT / "runs" / "supervised_wavelet_attribution_head_all_datasets"


DATASET_DISPLAY_NAMES = {
    "algae": "Algae Raceway",
    "composites": "Composites",
    "milling": "NASA Milling",
    "ims": "IMS Bearings",
    "battery_nasa": "NASA Battery",
    "cmapss_fd001": "C-MAPSS FD001",
    "cmapss_fd002": "C-MAPSS FD002",
    "cmapss_fd003": "C-MAPSS FD003",
    "cmapss_fd004": "C-MAPSS FD004",
    "igbt": "IGBT",
    "battery_randomized": "Randomized Battery",
    "capacitor": "Capacitor",
    "mosfet": "MOSFET",
    "hirf": "HIRF Battery",
    "ncmapss": "N-CMAPSS",
}


def scale_names(n_block: int) -> List[str]:
    if n_block == 4:
        return ["short", "middle-short", "middle-long", "long"]
    if n_block == 3:
        return ["short", "middle", "long"]
    return [f"scale-{i + 1}" for i in range(n_block)]


def label_for_injection(injection: str, n_block: int) -> int:
    if injection == "short_pulse":
        return 0
    if injection == "long_degradation":
        return n_block - 1
    if n_block == 4:
        return 2
    return max(1, n_block // 2)


def default_train_args():
    old_argv = sys.argv
    try:
        sys.argv = [old_argv[0]]
        return parse_args()
    finally:
        sys.argv = old_argv


def make_args_from_meta(dataset_arg: str, meta: Dict[str, object], max_samples: int):
    args = default_train_args()
    args.dataset = dataset_arg
    args.out_dir = str(OUT_DIR / "_unused")
    args.window = int(meta.get("window", args.window))
    args.batch = 64
    args.epochs = 1
    args.iter = 0
    args.n_flow = int(meta.get("n_flow", args.n_flow))
    args.n_block = int(meta.get("n_block", args.n_block))
    args.score_mode = str(meta.get("score_mode", args.score_mode))
    args.final_score_mode = str(meta.get("final_score_mode", args.final_score_mode))
    args.hybrid_feature_weight = float(meta.get("hybrid_feature_weight", args.hybrid_feature_weight))
    args.threshold_method = str(meta.get("threshold_method", args.threshold_method))
    args.threshold_quantile = float(meta.get("threshold_quantile", args.threshold_quantile))
    args.threshold_iqr_k = float(meta.get("threshold_iqr_k", args.threshold_iqr_k))
    args.seed = int(meta.get("seed", args.seed))
    args.cpu = True
    args.num_workers = 0

    # Match the available trained metadata where it matters, and keep limits
    # large enough to evaluate every dataset without turning this attribution
    # check into a full retraining run.
    args.composites_max_files = int(meta.get("composites_max_files", args.composites_max_files))
    args.composites_max_channels = int(meta.get("max_channels", args.composites_max_channels))
    args.milling_max_segments_per_run = max(int(meta.get("milling_max_segments_per_run", args.milling_max_segments_per_run)), 8)
    args.ims_set = str(meta.get("ims_set", args.ims_set))
    args.ims_channel = int(meta.get("ims_channel_zero_based", args.ims_channel))
    args.ims_train_files = int(meta.get("ims_train_files", args.ims_train_files))
    args.ims_fault_start = int(meta.get("ims_fault_start", args.ims_fault_start))
    args.ims_max_files = int(meta.get("ims_max_files", args.ims_max_files))
    args.battery_normal_soh = float(meta.get("battery_normal_soh", args.battery_normal_soh))
    args.battery_anomaly_soh = float(meta.get("battery_anomaly_soh", args.battery_anomaly_soh))
    args.cmapss_history_cycles = int(meta.get("cmapss_history_cycles", args.cmapss_history_cycles))
    args.cmapss_max_windows_per_unit = max(
        int(meta.get("cmapss_max_windows_per_unit", args.cmapss_max_windows_per_unit)),
        max_samples,
    )
    args.cmapss_normal_frac = float(meta.get("normal_frac", meta.get("cmapss_normal_frac", args.cmapss_normal_frac)))
    args.cmapss_anomaly_frac = float(meta.get("anomaly_frac", meta.get("cmapss_anomaly_frac", args.cmapss_anomaly_frac)))
    args.ncmapss_h5 = str(meta.get("h5_file", args.ncmapss_h5))
    args.ncmapss_x_mode = str(meta.get("x_mode", args.ncmapss_x_mode))
    args.ncmapss_cond_mode = str(meta.get("cond_mode", args.ncmapss_cond_mode))
    args.ncmapss_normal_frac = float(meta.get("normal_frac", args.ncmapss_normal_frac))
    args.ncmapss_anomaly_frac = float(meta.get("anomaly_frac", args.ncmapss_anomaly_frac))
    args.ncmapss_max_train_windows_per_unit = max(
        int(meta.get("ncmapss_max_train_windows_per_unit", args.ncmapss_max_train_windows_per_unit)),
        max_samples,
    )
    args.ncmapss_max_eval_windows_per_unit = max(
        int(meta.get("ncmapss_max_eval_windows_per_unit", args.ncmapss_max_eval_windows_per_unit)),
        max_samples,
    )
    args.hirf_max_channels = int(meta.get("hirf_max_channels", args.hirf_max_channels))
    args.hirf_max_files = int(meta.get("hirf_max_files", args.hirf_max_files))
    args.hirf_windows_per_file = max(int(meta.get("hirf_windows_per_file", args.hirf_windows_per_file)), 24)
    return args


def robust_delta_features(
    x_clean: np.ndarray,
    x_inj: np.ndarray,
    scorer: Dict[str, object],
    ref_features: np.ndarray,
) -> Tuple[np.ndarray, List[str]]:
    clean_feat, names = wavelet_code_stat_features(x_clean, scorer)
    inj_feat, _ = wavelet_code_stat_features(x_inj, scorer)
    clean_norm = np.stack(
        [robust_normalize(clean_feat[:, i], ref_features[:, i]) for i in range(clean_feat.shape[1])],
        axis=1,
    )
    inj_norm = np.stack(
        [robust_normalize(inj_feat[:, i], ref_features[:, i]) for i in range(inj_feat.shape[1])],
        axis=1,
    )
    return (inj_norm - clean_norm).astype(np.float32), names


def make_injected_training_set(
    x_clean: np.ndarray,
    scorer: Dict[str, object],
    ref_features: np.ndarray,
    n_block: int,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    feats, labels, names = [], [], None
    for injection, injector in INJECTORS.items():
        delta, names = robust_delta_features(x_clean, injector(x_clean), scorer, ref_features)
        feats.append(delta)
        labels.append(np.full(delta.shape[0], label_for_injection(injection, n_block), dtype=np.int64))
    return np.concatenate(feats, axis=0), np.concatenate(labels, axis=0), list(names or [])


def evaluate_dataset(name: str, dataset_arg: str, run_dir: Path, max_samples: int) -> List[Dict[str, object]]:
    meta = json.loads((run_dir / "data_meta.json").read_text())
    args = make_args_from_meta(dataset_arg, meta, max_samples)
    train_split, val_split, eval_split, _ = make_data(args)
    n_block = int(meta["n_block"])
    scales = scale_names(n_block)
    target_groups = grouped_target_indices(n_block)

    scorer = fit_wavelet_code_scorer(train_split.x, n_block)
    ref_features, feature_names = wavelet_code_stat_features(val_split.x, scorer)

    train_clean, _, _ = choose_normal_windows(
        train_split.x, train_split.y, train_split.label, max_samples, args.seed + 17
    )
    eval_clean, _, _ = choose_normal_windows(
        eval_split.x, eval_split.y, eval_split.label, max_samples, args.seed + 123
    )
    if len(train_clean) < 3 or len(eval_clean) < 3:
        raise ValueError(
            f"{dataset_arg} has too few clean windows for attribution: "
            f"train={len(train_clean)} eval={len(eval_clean)}"
        )

    x_train, y_train, feature_names = make_injected_training_set(train_clean, scorer, ref_features, n_block)
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", multi_class="auto", random_state=args.seed),
    )
    clf.fit(x_train, y_train)

    rows: List[Dict[str, object]] = []
    for injection, injector in INJECTORS.items():
        x_test, _ = robust_delta_features(eval_clean, injector(eval_clean), scorer, ref_features)
        proba = clf.predict_proba(x_test)
        classes = clf[-1].classes_
        pred = classes[np.argmax(proba, axis=1)]
        target_idx = target_groups[injection]
        hit = np.isin(pred, target_idx)
        counts = pd.Series([scales[int(i)] for i in pred]).value_counts(normalize=True)
        row: Dict[str, object] = {
            "dataset": name,
            "dataset_arg": dataset_arg,
            "injection": injection,
            "n_train_windows": int(len(train_clean)),
            "n_eval_windows": int(len(eval_clean)),
            "target_scales": "+".join(scales[i] for i in target_idx),
            "target_hit_ratio": float(np.mean(hit)),
            "predicted_scale": scales[int(pd.Series(pred).mode().iloc[0])],
        }
        for scale in scales:
            row[f"{scale}_dominance_ratio"] = float(counts.get(scale, 0.0))
        rows.append(row)

    coef = clf[-1].coef_
    coef_rows = []
    for class_idx, class_id in enumerate(clf[-1].classes_):
        order = np.argsort(np.abs(coef[class_idx]))[::-1][:10]
        for rank, feat_idx in enumerate(order, 1):
            coef_rows.append(
                {
                    "dataset": name,
                    "class": scales[int(class_id)],
                    "rank": rank,
                    "feature": feature_names[int(feat_idx)],
                    "coefficient": float(coef[class_idx, feat_idx]),
                }
            )
    pd.DataFrame(coef_rows).to_csv(OUT_DIR / f"{dataset_arg}_head_top_coefficients.csv", index=False)
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []
    errors: List[Dict[str, str]] = []
    for dataset_arg in RAW_DATASETS:
        run_dir = RUN_ROOT / dataset_arg
        if dataset_arg == "ims":
            run_dir = RUN_ROOT / "ims"
        if not (run_dir / "data_meta.json").exists():
            errors.append({"dataset": dataset_arg, "error": f"missing {run_dir / 'data_meta.json'}"})
            continue
        try:
            print(f"evaluating {dataset_arg} ...", flush=True)
            rows.extend(
                evaluate_dataset(
                    DATASET_DISPLAY_NAMES.get(dataset_arg, dataset_arg),
                    dataset_arg,
                    run_dir,
                    max_samples=600,
                )
            )
        except Exception as exc:
            errors.append({"dataset": dataset_arg, "error": repr(exc)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "supervised_wavelet_attribution_summary.csv", index=False)
    if errors:
        pd.DataFrame(errors).to_csv(OUT_DIR / "errors.csv", index=False)
    print(df.to_string(index=False))
    print(OUT_DIR / "supervised_wavelet_attribution_summary.csv")
    if errors:
        print("errors:")
        print(pd.DataFrame(errors).to_string(index=False))


if __name__ == "__main__":
    main()
