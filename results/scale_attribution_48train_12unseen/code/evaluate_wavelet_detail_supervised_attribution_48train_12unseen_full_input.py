#!/usr/bin/env python3
"""Evaluate time-scale attribution with 48 training injections and 12 unseen tests.

This runner uses the completed full-input epoch-1000 anomaly detection folders
under runs/full_input_epoch1000_reaudit_20260513/training_results.  The Glow
detectors are not retrained here.  For each dataset, it trains only the
lightweight wavelet-detail supervised attribution head on 48 synthetic
injection variants and tests it on 12 held-out injection variants, with four
unseen variants for each time scale.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

import evaluate_wavelet_detail_supervised_attribution_48train_unseen as base
from evaluate_wavelet_detail_supervised_attribution_multi_injection import (
    ID_TO_SCALE,
    SCALE_TO_ID,
    InjectionSpec,
    build_injected_set,
    choose_clean_windows,
    plot_heatmap,
    sanitize_features,
)
from run_pcoe_comprehensive_eval_report import DATASET_ORDER, DISPLAY_NAME, configure_args
from train_phm_raw_window_glow_anomaly import (
    fit_wavelet_code_scorer,
    make_data,
    set_seed,
    wavelet_code_stat_features,
)


ROOT = Path("runs/full_input_epoch1000_reaudit_20260513")
RESULT_ROOT = ROOT / "training_results"
OUT_DIR = ROOT / "scale_attribution_48train_12unseen"

TRAIN_INJECTIONS_48 = base.TRAIN_INJECTIONS_48
UNSEEN_INJECTIONS_12: List[InjectionSpec] = (
    [s for s in base.UNSEEN_INJECTIONS if s.scale == "short"][:4]
    + [s for s in base.UNSEEN_INJECTIONS if s.scale == "middle"][:4]
    + [s for s in base.UNSEEN_INJECTIONS if s.scale == "long"][:4]
)


def result_dir_for_full_input(dataset: str) -> Path | None:
    p = RESULT_ROOT / dataset
    return p if (p / "final_metrics.json").exists() else None


def make_head(seed: int):
    return base.make_head(seed)


def evaluate_predictions(
    dataset: str,
    protocol: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    variants: Sequence[str],
    specs: Sequence[InjectionSpec],
) -> Tuple[Dict[str, object], List[Dict[str, object]], List[Dict[str, object]]]:
    overall = {
        "dataset": dataset,
        "display_name": DISPLAY_NAME.get(dataset, dataset),
        "protocol": protocol,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "n_samples": int(len(y_true)),
    }
    for scale, scale_id in SCALE_TO_ID.items():
        mask = y_true == scale_id
        overall[f"{scale}_accuracy"] = float(np.mean(y_pred[mask] == y_true[mask])) if np.any(mask) else np.nan

    variants_arr = np.asarray(list(variants))
    variant_rows: List[Dict[str, object]] = []
    for spec in specs:
        mask = variants_arr == spec.name
        if np.any(mask):
            variant_rows.append(
                {
                    "dataset": dataset,
                    "display_name": DISPLAY_NAME.get(dataset, dataset),
                    "protocol": protocol,
                    "variant": spec.name,
                    "scale": spec.scale,
                    "description": spec.description,
                    "accuracy": float(np.mean(y_pred[mask] == y_true[mask])),
                    "n_samples": int(np.sum(mask)),
                }
            )

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).astype(int)
    confusion_rows: List[Dict[str, object]] = []
    for i, true_scale in ID_TO_SCALE.items():
        for j, pred_scale in ID_TO_SCALE.items():
            confusion_rows.append(
                {
                    "dataset": dataset,
                    "display_name": DISPLAY_NAME.get(dataset, dataset),
                    "protocol": protocol,
                    "true_scale": true_scale,
                    "pred_scale": pred_scale,
                    "count": int(matrix[i, j]),
                }
            )
    return overall, variant_rows, confusion_rows


def evaluate_dataset(
    dataset: str,
    max_train: int = 160,
    max_eval: int = 120,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    run_dir = result_dir_for_full_input(dataset)
    if run_dir is None:
        raise FileNotFoundError(f"No completed full-input run directory for {dataset}")
    args = configure_args(dataset, run_dir)
    set_seed(int(args.seed))
    train, val, eval_split, _ = make_data(args)
    train_clean = choose_clean_windows(train, max_train)
    eval_clean = choose_clean_windows(eval_split, max_eval)
    if len(train_clean) < 3 or len(eval_clean) < 3:
        raise ValueError(f"Too few clean windows: train={len(train_clean)}, eval={len(eval_clean)}")

    print(
        f"  windows: train_clean={len(train_clean)} eval_clean={len(eval_clean)} "
        f"train_variants=48 unseen_variants=12",
        flush=True,
    )
    scorer = fit_wavelet_code_scorer(train_clean, int(args.n_block))
    ref_source = val.x if len(val.x) >= 3 else train_clean
    ref_features, feature_names = wavelet_code_stat_features(ref_source.astype(np.float32), scorer)
    del feature_names
    ref_features = sanitize_features(ref_features)

    x_train, y_train, feat_names, _ = build_injected_set(train_clean, scorer, ref_features, TRAIN_INJECTIONS_48)
    head = make_head(int(args.seed))
    head.fit(x_train, y_train)

    rows: List[Dict[str, object]] = []
    variant_rows: List[Dict[str, object]] = []
    confusion_rows: List[Dict[str, object]] = []
    protocols = [
        ("seen_48_eval_windows", TRAIN_INJECTIONS_48),
        ("unseen_12_generalization", UNSEEN_INJECTIONS_12),
    ]
    for protocol, specs in protocols:
        x_test, y_test, _, variants = build_injected_set(eval_clean, scorer, ref_features, specs)
        y_pred = head.predict(x_test)
        overall, v_rows, c_rows = evaluate_predictions(dataset, protocol, y_test, y_pred, variants, specs)
        overall.update(
            {
                "n_train_windows": int(len(train_clean)),
                "n_eval_windows": int(len(eval_clean)),
                "n_train_variants": int(len(TRAIN_INJECTIONS_48)),
                "n_eval_variants": int(len(specs)),
                "n_features": int(len(feat_names)),
            }
        )
        rows.append(overall)
        variant_rows.extend(v_rows)
        confusion_rows.extend(c_rows)
    return rows, variant_rows, confusion_rows


def plot_injection_library(out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    base.plot_injection_library(out_dir)


def make_plots(out_dir: Path, overall_df: pd.DataFrame, variant_df: pd.DataFrame) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_injection_library(out_dir)

    scale_cols = ["short_accuracy", "middle_accuracy", "long_accuracy", "accuracy"]
    for protocol, title, filename in [
        ("seen_48_eval_windows", "Seen 48-variant Attribution Accuracy on Held-out Windows (%)", "seen_48_scale_accuracy_heatmap.png"),
        ("unseen_12_generalization", "Unseen 12-variant Generalization Accuracy (%)", "unseen_12_scale_accuracy_heatmap.png"),
    ]:
        sub = overall_df[overall_df["protocol"] == protocol].copy()
        if sub.empty:
            continue
        mat = sub[scale_cols].to_numpy(dtype=float) * 100.0
        plot_heatmap(
            mat,
            [DISPLAY_NAME.get(ds, ds) for ds in sub["dataset"]],
            ["Short", "Middle", "Long", "Overall"],
            title,
            fig_dir / filename,
        )

    for protocol, specs, filename, title in [
        ("seen_48_eval_windows", TRAIN_INJECTIONS_48, "seen_48_variant_accuracy_heatmap.png", "Seen Training-variant Accuracy (%)"),
        ("unseen_12_generalization", UNSEEN_INJECTIONS_12, "unseen_12_variant_accuracy_heatmap.png", "Unseen 12-variant Accuracy (%)"),
    ]:
        rows = []
        mat = []
        for dataset in DATASET_ORDER:
            sub = variant_df[(variant_df["dataset"] == dataset) & (variant_df["protocol"] == protocol)]
            if sub.empty:
                continue
            vals = []
            for spec in specs:
                v = sub.loc[sub["variant"] == spec.name, "accuracy"]
                vals.append(float(v.iloc[0]) * 100.0 if len(v) else np.nan)
            rows.append(DISPLAY_NAME.get(dataset, dataset))
            mat.append(vals)
        if mat:
            plot_heatmap(
                np.asarray(mat, dtype=float),
                rows,
                [s.name.replace("train_", "").replace("unseen_", "").replace("_", "\n") for s in specs],
                title,
                fig_dir / filename,
            )


def write_markdown(out_dir: Path, overall_df: pd.DataFrame, errors: List[Dict[str, str]]) -> None:
    lines: List[str] = []
    lines.append("# 48 种训练注入 + 12 种未见注入的异常时间尺度定位评估")
    lines.append("")
    lines.append("本实验对 `full_input_epoch1000_reaudit_20260513` 中 24 个数据集重新评估异常时间尺度定位。")
    lines.append("训练归因头使用 48 种人工注入异常，短时/中时/长期各 16 种；测试使用训练阶段未见过的 12 种异常，短时/中时/长期各 4 种。")
    lines.append("")
    for protocol, heading in [
        ("seen_48_eval_windows", "见过的 48 种注入在独立窗口上的结果"),
        ("unseen_12_generalization", "未见过的 12 种注入泛化结果"),
    ]:
        sub = overall_df[overall_df["protocol"] == protocol]
        lines.append(f"## {heading}")
        lines.append("")
        if not sub.empty:
            lines.append(
                f"- 平均总体准确率：{sub['accuracy'].mean() * 100:.2f}%；"
                f"中位数：{sub['accuracy'].median() * 100:.2f}%；"
                f"平均 Macro-F1：{sub['macro_f1'].mean():.4f}。"
            )
            lines.append(
                f"- 短时/中时/长期平均准确率："
                f"{sub['short_accuracy'].mean() * 100:.2f}% / "
                f"{sub['middle_accuracy'].mean() * 100:.2f}% / "
                f"{sub['long_accuracy'].mean() * 100:.2f}%。"
            )
        lines.append("")
        lines.append("| 数据集 | 短时 | 中时 | 长期 | 总体 | Macro-F1 |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for _, row in sub.iterrows():
            lines.append(
                f"| {row['display_name']} | "
                f"{float(row['short_accuracy']) * 100:.1f}% | "
                f"{float(row['middle_accuracy']) * 100:.1f}% | "
                f"{float(row['long_accuracy']) * 100:.1f}% | "
                f"{float(row['accuracy']) * 100:.1f}% | "
                f"{float(row['macro_f1']):.3f} |"
            )
        lines.append("")

    lines.append("## 文件")
    lines.append("")
    lines.append(f"- 综合结果：`{out_dir / 'overall_scale_attribution_metrics.csv'}`")
    lines.append(f"- 注入形态级结果：`{out_dir / 'variant_scale_attribution_metrics.csv'}`")
    lines.append(f"- 混淆矩阵长表：`{out_dir / 'confusion_counts.csv'}`")
    lines.append(f"- 图像目录：`{out_dir / 'figures'}`")
    if errors:
        lines.append("")
        lines.append("## 失败数据集")
        lines.append("")
        lines.append("| 数据集 | 错误 |")
        lines.append("|---|---|")
        for err in errors:
            lines.append(f"| {err['dataset']} | {err['error']} |")
    lines.append("")
    lines.append("## 解释")
    lines.append("")
    lines.append("这里评估的是异常被检测出来之后的主导时间尺度归因，不是原始数据集自带的真实故障类型标签。")
    lines.append("因此，较高的未见 12 注入准确率说明 wavelet-detail 监督归因头能够把新的短时、中时、长期异常映射到对应尺度。")
    (out_dir / "wavelet_detail_48train_12unseen_full_input_analysis.md").write_text("\n".join(lines), encoding="utf-8")


def copy_code(out_dir: Path) -> None:
    code_dir = out_dir / "code"
    code_dir.mkdir(parents=True, exist_ok=True)
    for path in [
        Path(__file__),
        Path("evaluate_wavelet_detail_supervised_attribution_48train_unseen.py"),
        Path("evaluate_wavelet_detail_supervised_attribution_multi_injection.py"),
        Path("train_phm_raw_window_glow_anomaly.py"),
        Path("run_pcoe_comprehensive_eval_report.py"),
    ]:
        if path.exists():
            shutil.copy2(path, code_dir / path.name)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    overall_rows: List[Dict[str, object]] = []
    variant_rows: List[Dict[str, object]] = []
    confusion_rows: List[Dict[str, object]] = []
    errors: List[Dict[str, str]] = []
    for dataset in DATASET_ORDER:
        if result_dir_for_full_input(dataset) is None:
            continue
        try:
            print(f"[48train-12unseen-full-input] {dataset}", flush=True)
            rows, v_rows, c_rows = evaluate_dataset(dataset)
            overall_rows.extend(rows)
            variant_rows.extend(v_rows)
            confusion_rows.extend(c_rows)
            pd.DataFrame(overall_rows).to_csv(OUT_DIR / "overall_scale_attribution_metrics.csv", index=False)
            pd.DataFrame(variant_rows).to_csv(OUT_DIR / "variant_scale_attribution_metrics.csv", index=False)
            pd.DataFrame(confusion_rows).to_csv(OUT_DIR / "confusion_counts.csv", index=False)
        except Exception as exc:
            errors.append({"dataset": dataset, "error": repr(exc)})
            print(f"[error] {dataset}: {exc}", flush=True)
            if errors:
                pd.DataFrame(errors).to_csv(OUT_DIR / "errors.csv", index=False)

    overall_df = pd.DataFrame(overall_rows)
    variant_df = pd.DataFrame(variant_rows)
    confusion_df = pd.DataFrame(confusion_rows)
    overall_df.to_csv(OUT_DIR / "overall_scale_attribution_metrics.csv", index=False)
    variant_df.to_csv(OUT_DIR / "variant_scale_attribution_metrics.csv", index=False)
    confusion_df.to_csv(OUT_DIR / "confusion_counts.csv", index=False)
    if errors:
        pd.DataFrame(errors).to_csv(OUT_DIR / "errors.csv", index=False)
    make_plots(OUT_DIR, overall_df, variant_df)
    write_markdown(OUT_DIR, overall_df, errors)
    copy_code(OUT_DIR)
    print(OUT_DIR)


if __name__ == "__main__":
    main()
