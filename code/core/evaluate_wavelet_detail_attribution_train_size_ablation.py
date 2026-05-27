#!/usr/bin/env python3
"""Training-library size ablation for wavelet-detail scale attribution.

The experiment keeps the unseen test library fixed and changes only the number
of synthetic injection variants used to train the supervised attribution head:

  12, 24, 36, 72, and 96 variants.

Each training library is scale-balanced. For example, the 12-variant library
contains 4 short-scale, 4 middle-scale, and 4 long-scale injections.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

matplotlib.use("Agg")

from evaluate_wavelet_detail_supervised_attribution_48train_unseen import (
    TRAIN_INJECTIONS_48,
    UNSEEN_INJECTIONS,
    make_head,
    make_long_exp,
    make_long_level,
    make_long_linear,
    make_long_lowfreq,
    make_mid_half_sine,
    make_mid_plateau,
    make_mid_ramp,
    make_mid_sigmoid,
    make_short_biphasic,
    make_short_dropout,
    make_short_gaussian,
    make_short_osc_burst,
)
from evaluate_wavelet_detail_supervised_attribution_multi_injection import (
    ID_TO_SCALE,
    SCALE_TO_ID,
    InjectionSpec,
    build_injected_set,
    choose_clean_windows,
    plot_heatmap,
    sanitize_features,
)
from run_pcoe_comprehensive_eval_report import DATASET_ORDER, DISPLAY_NAME, configure_args, result_dir_for
from train_phm_raw_window_glow_anomaly import (
    fit_wavelet_code_scorer,
    make_data,
    set_seed,
    wavelet_code_stat_features,
)


OUT_DIR = Path("runs/wavelet_detail_attribution_train_size_ablation_20260511")
TRAIN_SIZES = [12, 24, 36, 72, 96]


EXTRA_TRAIN_INJECTIONS_48: List[InjectionSpec] = [
    make_short_gaussian("extra_short_gauss_w003", 0.003, 3.6, 0.16, 0.84),
    make_short_gaussian("extra_short_gauss_w005", 0.005, 3.4, 0.18, 0.82),
    make_short_gaussian("extra_short_gauss_w009", 0.009, 3.1, 0.20, 0.80),
    make_short_gaussian("extra_short_gauss_w014", 0.014, 2.9, 0.22, 0.78),
    make_short_biphasic("extra_short_biphasic_w004", 0.004, 3.1, 0.18, 0.82),
    make_short_biphasic("extra_short_biphasic_w008", 0.008, 2.9, 0.20, 0.80),
    make_short_biphasic("extra_short_biphasic_w013", 0.013, 2.7, 0.22, 0.78),
    make_short_biphasic("extra_short_biphasic_w018", 0.018, 2.5, 0.24, 0.76),
    make_short_osc_burst("extra_short_osc_s018_p016", 0.018, 0.016, 2.6, 0.22, 0.78),
    make_short_osc_burst("extra_short_osc_s026_p024", 0.026, 0.024, 2.5, 0.24, 0.76),
    make_short_osc_burst("extra_short_osc_s038_p032", 0.038, 0.032, 2.3, 0.26, 0.74),
    make_short_osc_burst("extra_short_osc_s050_p044", 0.050, 0.044, 2.2, 0.28, 0.72),
    make_short_dropout("extra_short_dropout_w008", 0.008, 3.0, 0.20, 0.80),
    make_short_dropout("extra_short_dropout_w014", 0.014, 2.8, 0.22, 0.78),
    make_short_dropout("extra_short_dropout_w022", 0.022, 2.6, 0.24, 0.76),
    make_short_dropout("extra_short_dropout_w032", 0.032, 2.4, 0.26, 0.74),
    make_mid_ramp("extra_mid_ramp_10_50", 0.10, 0.50, 2.5),
    make_mid_ramp("extra_mid_ramp_20_62", 0.20, 0.62, 2.4),
    make_mid_ramp("extra_mid_ramp_34_88", 0.34, 0.88, 2.2),
    make_mid_ramp("extra_mid_ramp_06_70", 0.06, 0.70, 2.0),
    make_mid_sigmoid("extra_mid_sigmoid_c36_s060", 0.36, 0.060, 2.4),
    make_mid_sigmoid("extra_mid_sigmoid_c46_s085", 0.46, 0.085, 2.3),
    make_mid_sigmoid("extra_mid_sigmoid_c62_s110", 0.62, 0.110, 2.2),
    make_mid_sigmoid("extra_mid_sigmoid_c54_s145", 0.54, 0.145, 2.1),
    make_mid_half_sine("extra_mid_half_sine_10_50", 0.10, 0.50, 2.6),
    make_mid_half_sine("extra_mid_half_sine_20_66", 0.20, 0.66, 2.4),
    make_mid_half_sine("extra_mid_half_sine_36_90", 0.36, 0.90, 2.2),
    make_mid_half_sine("extra_mid_half_sine_08_76", 0.08, 0.76, 2.0),
    make_mid_plateau("extra_mid_plateau_18_46", 0.18, 0.46, 0.018, 2.3),
    make_mid_plateau("extra_mid_plateau_24_60", 0.24, 0.60, 0.026, 2.2),
    make_mid_plateau("extra_mid_plateau_38_82", 0.38, 0.82, 0.038, 2.0),
    make_mid_plateau("extra_mid_plateau_12_68", 0.12, 0.68, 0.048, 1.9),
    make_long_level("extra_long_level_045", 0.45),
    make_long_level("extra_long_level_065", 0.65),
    make_long_level("extra_long_level_085", 0.85),
    make_long_level("extra_long_level_105", 1.05),
    make_long_linear("extra_long_linear_s100", 1.00),
    make_long_linear("extra_long_linear_s140", 1.40),
    make_long_linear("extra_long_linear_s180", 1.80),
    make_long_linear("extra_long_linear_s220", 2.20),
    make_long_linear("extra_long_curved_pos_strong", 1.25, 2.20),
    make_long_linear("extra_long_curved_neg_strong", 1.25, -2.20),
    make_long_exp("extra_long_exp_tau012", 0.12, 1.4),
    make_long_exp("extra_long_exp_tau050", 0.50, 1.7),
    make_long_lowfreq("extra_long_lowfreq_c025", 0.25, 0.0, 1.9),
    make_long_lowfreq("extra_long_lowfreq_c050", 0.50, 0.4, 1.8),
    make_long_lowfreq("extra_long_lowfreq_c075", 0.75, 0.9, 1.7),
    make_long_lowfreq("extra_long_lowfreq_c110", 1.10, 1.2, 1.5),
]


def combined_training_library() -> List[InjectionSpec]:
    return TRAIN_INJECTIONS_48 + EXTRA_TRAIN_INJECTIONS_48


def select_balanced_specs(specs: Sequence[InjectionSpec], total_count: int) -> List[InjectionSpec]:
    if total_count % 3 != 0:
        raise ValueError("Training count must be divisible by 3.")
    per_scale = total_count // 3
    selected: List[InjectionSpec] = []
    for scale in ["short", "middle", "long"]:
        scale_specs = [s for s in specs if s.scale == scale]
        if len(scale_specs) < per_scale:
            raise ValueError(f"Need {per_scale} {scale} specs, only have {len(scale_specs)}")
        selected.extend(scale_specs[:per_scale])
    return selected


def subset_feature_rows(
    features: np.ndarray,
    labels: np.ndarray,
    variants: Sequence[str],
    selected_specs: Sequence[InjectionSpec],
) -> Tuple[np.ndarray, np.ndarray]:
    selected_names = {s.name for s in selected_specs}
    mask = np.asarray([name in selected_names for name in variants], dtype=bool)
    return features[mask], labels[mask]


def evaluate_predictions(
    dataset: str,
    protocol: str,
    train_count: int,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    variants: Sequence[str],
    specs: Sequence[InjectionSpec],
) -> Tuple[Dict[str, object], List[Dict[str, object]], List[Dict[str, object]]]:
    overall: Dict[str, object] = {
        "dataset": dataset,
        "display_name": DISPLAY_NAME.get(dataset, dataset),
        "protocol": protocol,
        "train_injection_count": int(train_count),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "n_samples": int(len(y_true)),
    }
    for scale, scale_id in SCALE_TO_ID.items():
        mask = y_true == scale_id
        overall[f"{scale}_accuracy"] = float(np.mean(y_pred[mask] == y_true[mask])) if np.any(mask) else np.nan

    variant_rows: List[Dict[str, object]] = []
    variants_arr = np.asarray(list(variants))
    for spec in specs:
        mask = variants_arr == spec.name
        if not np.any(mask):
            continue
        variant_rows.append(
            {
                "dataset": dataset,
                "display_name": DISPLAY_NAME.get(dataset, dataset),
                "protocol": protocol,
                "train_injection_count": int(train_count),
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
                    "train_injection_count": int(train_count),
                    "true_scale": true_scale,
                    "pred_scale": pred_scale,
                    "count": int(matrix[i, j]),
                }
            )
    return overall, variant_rows, confusion_rows


def evaluate_dataset(dataset: str, max_train: int, max_eval: int) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    run_dir = result_dir_for(dataset)
    if run_dir is None:
        raise FileNotFoundError(f"No completed run directory for {dataset}")

    args = configure_args(dataset, run_dir)
    set_seed(int(args.seed))
    train, val, eval_split, _ = make_data(args)
    train_clean = choose_clean_windows(train, max_train)
    eval_clean = choose_clean_windows(eval_split, max_eval)
    if len(train_clean) < 3 or len(eval_clean) < 3:
        raise ValueError(f"Too few clean windows: train={len(train_clean)}, eval={len(eval_clean)}")

    scorer = fit_wavelet_code_scorer(train.x, int(args.n_block))
    ref_source = val.x if len(val.x) >= 3 else train_clean
    ref_features, _ = wavelet_code_stat_features(ref_source.astype(np.float32), scorer)
    ref_features = sanitize_features(ref_features)

    full_library = combined_training_library()
    x_train_full, y_train_full, feat_names, train_variants = build_injected_set(train_clean, scorer, ref_features, full_library)
    x_eval_seen_full, y_eval_seen_full, _, eval_seen_variants = build_injected_set(eval_clean, scorer, ref_features, full_library)
    x_eval_unseen, y_eval_unseen, _, eval_unseen_variants = build_injected_set(eval_clean, scorer, ref_features, UNSEEN_INJECTIONS)

    overall_rows: List[Dict[str, object]] = []
    variant_rows: List[Dict[str, object]] = []
    confusion_rows: List[Dict[str, object]] = []

    for count in TRAIN_SIZES:
        selected = select_balanced_specs(full_library, count)
        x_train, y_train = subset_feature_rows(x_train_full, y_train_full, train_variants, selected)
        head = make_head(int(args.seed) + count)
        head.fit(x_train, y_train)

        x_seen, y_seen = subset_feature_rows(x_eval_seen_full, y_eval_seen_full, eval_seen_variants, selected)
        pred_seen = head.predict(x_seen)
        overall, details, confusion = evaluate_predictions(
            dataset,
            "seen_selected_eval_windows",
            count,
            y_seen,
            pred_seen,
            [v for v in eval_seen_variants if v in {s.name for s in selected}],
            selected,
        )
        overall.update(
            {
                "n_train_windows": int(len(train_clean)),
                "n_eval_windows": int(len(eval_clean)),
                "n_features": int(len(feat_names)),
            }
        )
        overall_rows.append(overall)
        variant_rows.extend(details)
        confusion_rows.extend(confusion)

        pred_unseen = head.predict(x_eval_unseen)
        overall, details, confusion = evaluate_predictions(
            dataset,
            "unseen_18_generalization",
            count,
            y_eval_unseen,
            pred_unseen,
            eval_unseen_variants,
            UNSEEN_INJECTIONS,
        )
        overall.update(
            {
                "n_train_windows": int(len(train_clean)),
                "n_eval_windows": int(len(eval_clean)),
                "n_features": int(len(feat_names)),
            }
        )
        overall_rows.append(overall)
        variant_rows.extend(details)
        confusion_rows.extend(confusion)

    return overall_rows, variant_rows, confusion_rows


def make_plots(out_dir: Path, overall_df: pd.DataFrame, variant_df: pd.DataFrame) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    scale_cols = ["short_accuracy", "middle_accuracy", "long_accuracy", "accuracy"]

    for protocol, title, filename in [
        ("unseen_18_generalization", "Unseen Injection Generalization vs Training-library Size (%)", "unseen_generalization_by_train_size_heatmap.png"),
        ("seen_selected_eval_windows", "Seen Variant Accuracy vs Training-library Size (%)", "seen_selected_by_train_size_heatmap.png"),
    ]:
        for metric in scale_cols:
            rows = []
            mat = []
            for dataset in DATASET_ORDER:
                sub = overall_df[(overall_df["dataset"] == dataset) & (overall_df["protocol"] == protocol)]
                if sub.empty:
                    continue
                sub = sub.sort_values("train_injection_count")
                rows.append(DISPLAY_NAME.get(dataset, dataset))
                mat.append(sub[metric].to_numpy(dtype=float) * 100.0)
            if mat:
                plot_heatmap(
                    np.asarray(mat, dtype=float),
                    rows,
                    [str(c) for c in TRAIN_SIZES],
                    f"{title}: {metric.replace('_', ' ').title()}",
                    fig_dir / f"{filename.replace('.png', '')}_{metric}.png",
                )

    summary = (
        overall_df.groupby(["protocol", "train_injection_count"])[scale_cols + ["macro_f1"]]
        .mean()
        .reset_index()
    )
    summary.to_csv(out_dir / "mean_metrics_by_train_size.csv", index=False)

    for protocol in ["unseen_18_generalization", "seen_selected_eval_windows"]:
        sub = summary[summary["protocol"] == protocol].sort_values("train_injection_count")
        if sub.empty:
            continue
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8.0, 5.0))
        ax.plot(sub["train_injection_count"], sub["accuracy"] * 100, marker="o", linewidth=2.2, label="Overall")
        ax.plot(sub["train_injection_count"], sub["short_accuracy"] * 100, marker="s", linewidth=1.7, label="Short")
        ax.plot(sub["train_injection_count"], sub["middle_accuracy"] * 100, marker="^", linewidth=1.7, label="Middle")
        ax.plot(sub["train_injection_count"], sub["long_accuracy"] * 100, marker="D", linewidth=1.7, label="Long")
        ax.set_xlabel("Number of training injection variants", fontweight="bold")
        ax.set_ylabel("Scale attribution accuracy (%)", fontweight="bold")
        ax.set_title(protocol.replace("_", " ").title(), fontweight="bold")
        ax.set_xticks(TRAIN_SIZES)
        ax.grid(alpha=0.25)
        ax.legend(frameon=True)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.0)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{protocol}_mean_curve.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def write_markdown(out_dir: Path, overall_df: pd.DataFrame, errors: List[Dict[str, str]]) -> None:
    lines: List[str] = []
    lines.append("# Wavelet-detail 监督归因头训练注入数量消融实验")
    lines.append("")
    lines.append("训练注入数量分别为 12、24、36、72、96，并且每个规模都保持短时/中时/长期数量均衡。测试使用同一组 18 种训练阶段未见过的注入异常。")
    lines.append("")

    scale_cols = ["short_accuracy", "middle_accuracy", "long_accuracy", "accuracy", "macro_f1"]
    summary = (
        overall_df.groupby(["protocol", "train_injection_count"])[scale_cols]
        .mean()
        .reset_index()
        .sort_values(["protocol", "train_injection_count"])
    )
    lines.append("## 平均结果")
    lines.append("")
    for protocol, title in [
        ("unseen_18_generalization", "未见注入泛化结果"),
        ("seen_selected_eval_windows", "见过注入独立窗口结果"),
    ]:
        sub = summary[summary["protocol"] == protocol]
        lines.append(f"### {title}")
        lines.append("")
        lines.append("| 训练注入数 | 短时 | 中时 | 长期 | 总体 | Macro-F1 |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for _, row in sub.iterrows():
            lines.append(
                f"| {int(row['train_injection_count'])} | "
                f"{float(row['short_accuracy']) * 100:.2f}% | "
                f"{float(row['middle_accuracy']) * 100:.2f}% | "
                f"{float(row['long_accuracy']) * 100:.2f}% | "
                f"{float(row['accuracy']) * 100:.2f}% | "
                f"{float(row['macro_f1']):.4f} |"
            )
        lines.append("")

    lines.append("## 每个数据集的未见注入泛化总体准确率")
    lines.append("")
    pivot = overall_df[overall_df["protocol"] == "unseen_18_generalization"].pivot_table(
        index="display_name",
        columns="train_injection_count",
        values="accuracy",
        aggfunc="mean",
    )
    pivot = pivot[[c for c in TRAIN_SIZES if c in pivot.columns]]
    lines.append("| 数据集 | " + " | ".join(str(c) for c in pivot.columns) + " |")
    lines.append("|---|" + "|".join("---:" for _ in pivot.columns) + "|")
    for name, row in pivot.iterrows():
        vals = " | ".join(f"{float(row[c]) * 100:.1f}%" if pd.notna(row[c]) else "-" for c in pivot.columns)
        lines.append(f"| {name} | {vals} |")
    lines.append("")
    lines.append("## 文件")
    lines.append("")
    lines.append(f"- 综合结果：`{out_dir / 'overall_scale_attribution_metrics.csv'}`")
    lines.append(f"- 注入形态级结果：`{out_dir / 'variant_scale_attribution_metrics.csv'}`")
    lines.append(f"- 按训练规模平均结果：`{out_dir / 'mean_metrics_by_train_size.csv'}`")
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
    (out_dir / "train_size_ablation_analysis.md").write_text("\n".join(lines), encoding="utf-8")


def copy_code(out_dir: Path) -> None:
    code_dir = out_dir / "code"
    code_dir.mkdir(parents=True, exist_ok=True)
    for path in [
        Path("evaluate_wavelet_detail_attribution_train_size_ablation.py"),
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

    library = combined_training_library()
    counts = {scale: sum(1 for s in library if s.scale == scale) for scale in ["short", "middle", "long"]}
    print(f"[library] total={len(library)} counts={counts}; unseen={len(UNSEEN_INJECTIONS)}", flush=True)

    for dataset in DATASET_ORDER:
        if result_dir_for(dataset) is None:
            continue
        try:
            print(f"[train-size-ablation] {dataset}", flush=True)
            rows, details, confusion = evaluate_dataset(dataset, max_train=1200, max_eval=800)
            overall_rows.extend(rows)
            variant_rows.extend(details)
            confusion_rows.extend(confusion)
        except Exception as exc:
            errors.append({"dataset": dataset, "error": repr(exc)})
            print(f"[error] {dataset}: {exc}", flush=True)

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
