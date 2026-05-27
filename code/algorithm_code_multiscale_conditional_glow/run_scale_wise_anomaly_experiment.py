#!/usr/bin/env python3
"""Scale-wise anomaly localization experiment for multiscale conditional Glow.

This script supplements the raw-window anomaly experiments by asking a more
specific question than binary anomaly detection:

    Which Glow scale contributes the largest excess code length?

It reads previously saved CSV files that contain block-wise latent NLL columns,
normalizes each block score by validation-normal statistics, and reports
per-scale detection metrics plus dominant-scale attribution.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "runs" / "scale_wise_anomaly_localization"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    eval_csv: Path
    val_csv: Path
    time_col: str
    unit_col: str = "unit"


DATASETS = [
    DatasetSpec(
        "NASA Milling",
        ROOT / "runs/phm_raw_window_glow_anomaly_final/milling/eval_anomaly_scores.csv",
        ROOT / "runs/phm_raw_window_glow_anomaly_final/milling/val_normal_scores.csv",
        "step",
    ),
    DatasetSpec(
        "IMS Bearings",
        ROOT / "runs/phm_raw_window_glow_anomaly_final/ims/eval_anomaly_scores.csv",
        ROOT / "runs/phm_raw_window_glow_anomaly_final/ims/val_normal_scores.csv",
        "step",
    ),
    DatasetSpec(
        "N-CMAPSS",
        ROOT / "runs/phm_raw_window_glow_anomaly_final/ncmapss/eval_anomaly_scores.csv",
        ROOT / "runs/phm_raw_window_glow_anomaly_final/ncmapss/val_normal_scores.csv",
        "step",
    ),
    DatasetSpec(
        "C-MAPSS FD002",
        ROOT / "runs/cmapss_glow_anomaly_fd002_iter1000/eval_anomaly_scores.csv",
        ROOT / "runs/cmapss_glow_anomaly_fd002_iter1000/val_normal_scores.csv",
        "end_cycle",
    ),
    DatasetSpec(
        "C-MAPSS FD004",
        ROOT / "runs/cmapss_glow_anomaly_fd004_iter1000/eval_anomaly_scores.csv",
        ROOT / "runs/cmapss_glow_anomaly_fd004_iter1000/val_normal_scores.csv",
        "end_cycle",
    ),
]


def block_columns(df: pd.DataFrame) -> List[str]:
    cols = [c for c in df.columns if c.startswith("block") and c.endswith("_latent_nll")]
    return sorted(cols, key=lambda c: int(c.split("_", 1)[0].replace("block", "")))


def scale_names(n_block: int) -> List[str]:
    if n_block == 3:
        return ["short", "middle", "long"]
    if n_block == 4:
        return ["short", "middle-short", "middle-long", "long"]
    return [f"scale-{i + 1}" for i in range(n_block)]


def robust_stats(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    median = np.nanmedian(values, axis=0)
    q25 = np.nanpercentile(values, 25, axis=0)
    q75 = np.nanpercentile(values, 75, axis=0)
    iqr = q75 - q25
    std = np.nanstd(values, axis=0)
    scale = np.where(iqr > 1e-8, iqr, std)
    scale = np.where(scale > 1e-8, scale, 1.0)
    return median, scale


def robust_excess(eval_values: np.ndarray, val_values: np.ndarray) -> np.ndarray:
    median, scale = robust_stats(val_values)
    return (eval_values - median[None, :]) / scale[None, :]


def best_threshold_metrics(score: np.ndarray, label: np.ndarray) -> Dict[str, float]:
    score = np.asarray(score, dtype=float)
    label = (np.asarray(label, dtype=float) > 0).astype(int)
    finite = np.isfinite(score)
    score = score[finite]
    label = label[finite]
    if len(np.unique(label)) < 2:
        return {"f1": np.nan, "precision": np.nan, "recall": np.nan, "accuracy": np.nan, "threshold": np.nan}

    order = np.argsort(-score)
    s = score[order]
    y = label[order]
    pos = float(y.sum())
    neg = float(len(y) - y.sum())

    tp_cum = np.cumsum(y)
    pred_pos = np.arange(1, len(y) + 1)
    fp_cum = pred_pos - tp_cum
    fn = pos - tp_cum
    tn = neg - fp_cum

    unique_end = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    tp = tp_cum[unique_end].astype(float)
    fp = fp_cum[unique_end].astype(float)
    fn = fn[unique_end].astype(float)
    tn = tn[unique_end].astype(float)

    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    accuracy = (tp + tn) / len(y)

    # Also consider the degenerate threshold above max(score), i.e. no predicted anomalies.
    f1 = np.r_[0.0, f1]
    precision = np.r_[0.0, precision]
    recall = np.r_[0.0, recall]
    accuracy = np.r_[neg / len(y), accuracy]
    thresholds = np.r_[np.inf, s[unique_end]]

    best_idx = int(np.nanargmax(f1))
    return {
        "f1": float(f1[best_idx]),
        "precision": float(precision[best_idx]),
        "recall": float(recall[best_idx]),
        "accuracy": float(accuracy[best_idx]),
        "threshold": float(thresholds[best_idx]),
    }


def safe_auc(label: np.ndarray, score: np.ndarray) -> float:
    label = (np.asarray(label, dtype=float) > 0).astype(int)
    score = np.asarray(score, dtype=float)
    finite = np.isfinite(score)
    if len(np.unique(label[finite])) < 2:
        return float("nan")
    return float(roc_auc_score(label[finite], score[finite]))


def normalized_entropy(values: np.ndarray) -> np.ndarray:
    positive = np.maximum(values, 0.0)
    total = positive.sum(axis=1, keepdims=True)
    probs = np.divide(positive, total, out=np.full_like(positive, 1.0 / positive.shape[1]), where=total > 1e-12)
    entropy = -(probs * np.log(probs + 1e-12)).sum(axis=1)
    return entropy / np.log(values.shape[1])


def choose_display_units(df: pd.DataFrame, unit_col: str, label_col: str = "label", max_units: int = 3) -> List[int]:
    grouped = []
    for unit, g in df.groupby(unit_col):
        grouped.append((int(unit), int(g[label_col].sum()), len(g)))
    grouped.sort(key=lambda x: (-x[1], -x[2], x[0]))
    return [u for u, _, _ in grouped[:max_units]]


def plot_scale_heatmap(
    out_path: Path,
    df: pd.DataFrame,
    excess_cols: List[str],
    label: np.ndarray,
    time_col: str,
    unit_col: str,
    title: str,
) -> None:
    names = [c.replace("_excess", "").replace("block", "B") for c in excess_cols]
    units = choose_display_units(df, unit_col)
    if not units:
        units = [int(df[unit_col].iloc[0])]

    fig, axes = plt.subplots(len(units), 1, figsize=(12, 2.55 * len(units)), sharex=False)
    if len(units) == 1:
        axes = [axes]

    for ax, unit in zip(axes, units):
        g = df[df[unit_col] == unit].sort_values(time_col)
        mat = g[excess_cols].to_numpy(dtype=float).T
        im = ax.imshow(
            mat,
            aspect="auto",
            interpolation="nearest",
            cmap="magma",
            vmin=np.nanpercentile(df[excess_cols].to_numpy(), 5),
            vmax=np.nanpercentile(df[excess_cols].to_numpy(), 98),
        )
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=10, fontweight="bold")
        ax.set_title(f"{title}: unit {unit}", fontsize=13, fontweight="bold")
        ax.set_ylabel("scale", fontsize=11, fontweight="bold")
        anomaly_idx = np.flatnonzero(g["label"].to_numpy(dtype=int) == 1)
        if anomaly_idx.size:
            ax.axvline(anomaly_idx[0], color="#22c55e", lw=2.0, ls="--")
        ticks = np.linspace(0, len(g) - 1, min(6, len(g))).astype(int)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{float(g[time_col].iloc[i]):.0f}" for i in ticks], fontsize=9, fontweight="bold")
        ax.grid(False)
    axes[-1].set_xlabel("time/order index", fontsize=11, fontweight="bold")
    cbar = fig.colorbar(im, ax=axes, fraction=0.020, pad=0.012)
    cbar.set_label("scale-wise excess code length", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_scale_bar(out_path: Path, summary: pd.DataFrame, title: str) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(summary))
    width = 0.34
    ax.bar(x - width / 2, summary["auc"], width, label="ROC-AUC", color="#6d28d9", alpha=0.90)
    ax.bar(x + width / 2, summary["best_f1"], width, label="best F1", color="#2563eb", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(summary["scale"], fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.04)
    ax.set_ylabel("metric", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(frameon=True, fontsize=10)
    ax.grid(axis="y", color="#e5e7eb", lw=0.8)
    for spine in ax.spines.values():
        spine.set_linewidth(1.1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def markdown_table(df: pd.DataFrame, columns: List[str], floatfmt: str = ".4f") -> str:
    rows = []
    rows.append("| " + " | ".join(columns) + " |")
    rows.append("| " + " | ".join(["---"] * len(columns)) + " |")
    for _, row in df[columns].iterrows():
        cells = []
        for col in columns:
            value = row[col]
            if isinstance(value, (float, np.floating)):
                if np.isnan(value):
                    cells.append("nan")
                else:
                    cells.append(format(float(value), floatfmt))
            else:
                cells.append(str(value))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def analyze_dataset(spec: DatasetSpec) -> Tuple[pd.DataFrame, pd.DataFrame]:
    eval_df = pd.read_csv(spec.eval_csv)
    val_df = pd.read_csv(spec.val_csv)
    blocks = block_columns(eval_df)
    if not blocks:
        raise ValueError(f"{spec.name}: no block latent NLL columns found")
    missing = [c for c in blocks if c not in val_df.columns]
    if missing:
        raise ValueError(f"{spec.name}: validation CSV missing {missing}")

    eval_df["label"] = (eval_df["label"].to_numpy(dtype=float) > 0).astype(int)
    if "label" in val_df.columns:
        val_df["label"] = (val_df["label"].to_numpy(dtype=float) > 0).astype(int)
    labels = eval_df["label"].to_numpy(dtype=int)
    eval_values = eval_df[blocks].to_numpy(dtype=float)
    val_values = val_df[blocks].to_numpy(dtype=float)
    if "label" in val_df.columns and (val_df["label"] == 0).any():
        val_values = val_df.loc[val_df["label"] == 0, blocks].to_numpy(dtype=float)

    excess = robust_excess(eval_values, val_values)
    scale_labels = scale_names(len(blocks))
    excess_cols = []
    for i, (block, scale) in enumerate(zip(blocks, scale_labels)):
        col = f"{block}_excess"
        excess_cols.append(col)
        eval_df[col] = excess[:, i]
        eval_df[f"{block}_scale"] = scale

    dominant_idx = np.nanargmax(excess, axis=1)
    eval_df["dominant_block"] = [blocks[i] for i in dominant_idx]
    eval_df["dominant_scale"] = [scale_labels[i] for i in dominant_idx]
    eval_df["dominant_excess_code_length"] = excess[np.arange(len(excess)), dominant_idx]
    eval_df["scale_entropy"] = normalized_entropy(excess)

    # Grouped scores: short, middle, long.  For four blocks, middle is max(B2,B3).
    grouped_scores = {
        "short": excess[:, 0],
        "all_scale_max": np.nanmax(excess, axis=1),
        "all_scale_mean": np.nanmean(excess, axis=1),
    }
    if len(blocks) == 3:
        grouped_scores["middle"] = excess[:, 1]
        grouped_scores["long"] = excess[:, 2]
        grouped_scores["short_or_middle"] = np.nanmax(excess[:, :2], axis=1)
    elif len(blocks) == 4:
        grouped_scores["middle"] = np.nanmax(excess[:, 1:3], axis=1)
        grouped_scores["long"] = excess[:, 3]
        grouped_scores["short_or_middle"] = np.nanmax(excess[:, :3], axis=1)
    else:
        mid_end = max(2, len(blocks) - 1)
        grouped_scores["middle"] = np.nanmax(excess[:, 1:mid_end], axis=1)
        grouped_scores["long"] = excess[:, -1]
        grouped_scores["short_or_middle"] = np.nanmax(excess[:, :mid_end], axis=1)

    metric_rows = []
    for block, scale, values in zip(blocks, scale_labels, excess.T):
        best = best_threshold_metrics(values, labels)
        metric_rows.append(
            {
                "dataset": spec.name,
                "score": block,
                "scale": scale,
                "auc": safe_auc(labels, values),
                "best_f1": best["f1"],
                "precision": best["precision"],
                "recall": best["recall"],
                "accuracy": best["accuracy"],
                "threshold": best["threshold"],
            }
        )
    for name, values in grouped_scores.items():
        best = best_threshold_metrics(values, labels)
        metric_rows.append(
            {
                "dataset": spec.name,
                "score": name,
                "scale": name,
                "auc": safe_auc(labels, values),
                "best_f1": best["f1"],
                "precision": best["precision"],
                "recall": best["recall"],
                "accuracy": best["accuracy"],
                "threshold": best["threshold"],
            }
        )

    metrics = pd.DataFrame(metric_rows)

    dataset_dir = OUT_DIR / spec.name.lower().replace(" ", "_").replace("-", "_")
    dataset_dir.mkdir(parents=True, exist_ok=True)
    eval_df.to_csv(dataset_dir / "scale_wise_window_scores.csv", index=False)
    metrics.to_csv(dataset_dir / "scale_wise_metrics.csv", index=False)

    block_metrics = metrics[metrics["score"].isin(blocks)].copy()
    plot_scale_bar(dataset_dir / "scale_wise_auc_f1.png", block_metrics, f"{spec.name}: block-wise anomaly detection")
    plot_scale_heatmap(
        dataset_dir / "scale_wise_excess_heatmap.png",
        eval_df,
        excess_cols,
        labels,
        spec.time_col,
        spec.unit_col,
        spec.name,
    )

    return eval_df, metrics


def write_markdown(all_metrics: pd.DataFrame, dominance_rows: List[Dict[str, object]]) -> None:
    md = OUT_DIR / "scale_wise_anomaly_analysis.md"
    best_block = (
        all_metrics[all_metrics["score"].str.startswith("block")]
        .sort_values(["dataset", "best_f1"], ascending=[True, False])
        .groupby("dataset")
        .head(1)
        .copy()
    )
    grouped = all_metrics[all_metrics["score"].isin(["short", "middle", "long", "short_or_middle", "all_scale_max", "all_scale_mean"])].copy()
    dominance = pd.DataFrame(dominance_rows)

    with md.open("w", encoding="utf-8") as f:
        f.write("# 小时间尺度异常定位实验\n\n")
        f.write("本实验读取已训练多时间尺度条件 Glow 的 `block*_latent_nll`，将每个 block 的 NLL 解释为对应时间尺度的码长。")
        f.write("每个 block 的码长先用验证集正常窗口做鲁棒归一化，然后比较不同尺度的超额码长，从而判断异常主要来自短时间尺度、中时间尺度还是长时间尺度。\n\n")
        f.write("## 实验口径\n\n")
        f.write("- `block1`：最高时间分辨率，解释为短时间尺度状态；\n")
        f.write("- 中间 block：解释为中时间尺度退化漂移；\n")
        f.write("- 最顶层 block：最低时间分辨率，解释为长时间尺度健康状态；\n")
        f.write("- `dominant_scale`：每个窗口中超额码长最大的尺度；\n")
        f.write("- `short_or_middle`：短时间尺度和中时间尺度码长的最大值，用于检验短时/局部异常检测能力。\n\n")

        f.write("## 每个数据集最佳单 block 结果\n\n")
        f.write(markdown_table(best_block, ["dataset", "score", "scale", "auc", "best_f1", "precision", "recall", "accuracy"]))
        f.write("\n\n## 分组尺度结果\n\n")
        f.write(markdown_table(grouped, ["dataset", "score", "auc", "best_f1", "precision", "recall", "accuracy"]))
        f.write("\n\n## 真实异常窗口的主导尺度分布\n\n")
        f.write(markdown_table(dominance, list(dominance.columns)))
        f.write("\n\n## 结论\n\n")
        f.write("1. 代码已经能够输出不同 Glow block 的 latent NLL，因此可以从码长角度进行时间尺度定位。\n")
        f.write("2. 若 `block1` 或 `short_or_middle` 的 F1/AUC 高，说明异常主要表现为短时或局部状态偏离；若顶层 block 更强，则说明异常更接近长期退化状态。\n")
        f.write("3. 该实验补充了寿命预测之外的小时间尺度状态监测证据，但目前仍属于尺度归因实验；若要进一步证明短时故障定位能力，应增加带故障类型标签或人工注入短脉冲/漂移异常的实验。\n")
        f.write("\n")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_metric_frames = []
    dominance_rows: List[Dict[str, object]] = []

    for spec in DATASETS:
        if not spec.eval_csv.exists() or not spec.val_csv.exists():
            print(f"skip {spec.name}: missing CSV")
            continue
        scored_df, metrics = analyze_dataset(spec)
        all_metric_frames.append(metrics)

        anomaly_df = scored_df[scored_df["label"] == 1]
        if len(anomaly_df):
            counts = anomaly_df["dominant_scale"].value_counts(normalize=True)
        else:
            counts = pd.Series(dtype=float)
        row = {"dataset": spec.name, "n_anomaly_windows": int(len(anomaly_df))}
        for scale in scale_names(len(block_columns(scored_df))):
            row[f"{scale}_dominance_ratio"] = float(counts.get(scale, 0.0))
        dominance_rows.append(row)

    if not all_metric_frames:
        raise SystemExit("No datasets with block-wise latent NLL were found.")

    all_metrics = pd.concat(all_metric_frames, ignore_index=True)
    all_metrics.to_csv(OUT_DIR / "scale_wise_metrics_summary.csv", index=False)
    with (OUT_DIR / "dominant_scale_distribution.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted({k for r in dominance_rows for k in r}))
        writer.writeheader()
        writer.writerows(dominance_rows)
    write_markdown(all_metrics, dominance_rows)
    print(OUT_DIR / "scale_wise_anomaly_analysis.md")


if __name__ == "__main__":
    main()
