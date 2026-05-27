#!/usr/bin/env python3
"""Build the comprehensive PCoE/PHM anomaly detection and scale-localization report.

This script does not retrain the Glow models. It consumes the completed 1000-step
experiment folders, regenerates publication-style anomaly scatter plots, and
evaluates the wavelet/detail code-length attribution head with three artificial
injection protocols:

  1. short_pulse: short-time burst, expected dominant scale = Block 1;
  2. slow_drift: medium-time drift, expected dominant scale = Block 2 or Block 3;
  3. long_degradation: sustained shift, expected dominant scale = the top block.

The time-scale localization metric is therefore an attribution benchmark on
synthetically injected anomalies, not a claim that the original datasets contain
ground-truth short/mid/long anomaly labels.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from build_final_phm_state_monitoring_package import plot_anomaly_final
from train_phm_raw_window_glow_anomaly import (
    RAW_DATASETS,
    fit_wavelet_code_scorer,
    inject_scale_anomaly_torch,
    make_data,
    parse_args,
    set_seed,
    wavelet_code_scores,
    wavelet_code_stat_features,
)


OLD_RUN_ROOT = Path("runs/phm_all_raw_window_glow_1000iter_expanded")
NEW_RUN_ROOT = Path("runs/phm_pcoe_complete_eval_20260511/new_training")
REPORT_ROOT = Path("runs/phm_pcoe_complete_eval_20260511/final_comprehensive_report")

DATASET_ORDER = [
    "algae",
    "composites",
    "milling",
    "ims",
    "battery_nasa",
    "cmapss_fd001",
    "cmapss_fd002",
    "cmapss_fd003",
    "cmapss_fd004",
    "igbt",
    "battery_randomized",
    "capacitor",
    "mosfet",
    "hirf",
    "ncmapss",
    "phm08_fd001",
    "phm08_fd002",
    "phm08_fd003",
    "phm08_fd004",
    "femto_bearing",
    "capacitor2",
    "satellite_power",
    "aluminum_lap_joint",
    "battery_alt",
]

DISPLAY_NAME = {
    "algae": "Algae Raceway",
    "composites": "Composite Laminate Fatigue",
    "milling": "NASA Milling",
    "ims": "IMS Bearings",
    "battery_nasa": "NASA Battery",
    "cmapss_fd001": "C-MAPSS FD001",
    "cmapss_fd002": "C-MAPSS FD002",
    "cmapss_fd003": "C-MAPSS FD003",
    "cmapss_fd004": "C-MAPSS FD004",
    "igbt": "IGBT Accelerated Aging",
    "battery_randomized": "Randomized Battery",
    "capacitor": "Capacitor Electrical Stress",
    "mosfet": "MOSFET Thermal Aging",
    "hirf": "HIRF Battery",
    "ncmapss": "N-CMAPSS",
    "phm08_fd001": "PHM08 FD001",
    "phm08_fd002": "PHM08 FD002",
    "phm08_fd003": "PHM08 FD003",
    "phm08_fd004": "PHM08 FD004",
    "femto_bearing": "FEMTO Bearing",
    "capacitor2": "Capacitor Electrical Stress-2",
    "satellite_power": "Small Satellite Power",
    "aluminum_lap_joint": "Aluminum Lap Joint",
    "battery_alt": "Battery ALT",
}

UNAVAILABLE_DATASETS = [
    {
        "dataset": "trebuchet",
        "display_name": "Trebuchet",
        "reason": "NASA PCoE public page points to a broken/retired download target; no usable mirror was found without additional access.",
    },
    {
        "dataset": "cnc_milling",
        "display_name": "CNC Milling Machine",
        "reason": "The current public source redirects to Kaggle/managed mirrors that require credentials not available in this session.",
    },
    {
        "dataset": "anemometer",
        "display_name": "Anemometer",
        "reason": "The listed public archive target is unavailable; no direct anonymous mirror was found.",
    },
]

PROTOCOL_NOTE = {
    "satellite_power": "阶段/后段窗口标签，非官方逐点故障标签",
    "battery_alt": "regular vs recommissioned/second-life 组别标签，更多是分布差异检测",
    "aluminum_lap_joint": "按相对疲劳循环构造标签，PZT 波形分布复杂",
    "capacitor2": "样本量很小，指标不稳定",
    "igbt": "样本量较小，指标需谨慎",
}


def load_json(path: Path) -> Dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def result_dir_for(dataset: str) -> Optional[Path]:
    for root in (OLD_RUN_ROOT, NEW_RUN_ROOT):
        p = root / dataset
        if (p / "final_metrics.json").exists():
            return p
    return None


def fmt_float(value: object, digits: int = 4) -> str:
    try:
        if value is None or not np.isfinite(float(value)):
            return "-"
        return f"{float(value):.{digits}f}"
    except Exception:
        return "-"


def fmt_text(value: object) -> str:
    if value is None:
        return ""
    try:
        if isinstance(value, float) and np.isnan(value):
            return ""
    except Exception:
        pass
    text = str(value)
    return "" if text.lower() == "nan" else text


def copy_code_snapshot(out_dir: Path) -> None:
    code_dir = out_dir / "code"
    code_dir.mkdir(parents=True, exist_ok=True)
    for name in [
        "train_phm_raw_window_glow_anomaly.py",
        "model_c_z.py",
        "run_pcoe_comprehensive_eval_report.py",
    ]:
        src = Path(name)
        if src.exists():
            shutil.copy2(src, code_dir / name)


def collect_detection_metrics(out_dir: Path) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for dataset in DATASET_ORDER:
        run_dir = result_dir_for(dataset)
        if run_dir is None:
            continue
        metrics = load_json(run_dir / "final_metrics.json")
        meta = load_json(run_dir / "data_meta.json")
        group = "new_downloaded_pcoe" if str(run_dir).startswith(str(NEW_RUN_ROOT)) else "existing_phm_folder"
        rows.append(
            {
                "dataset": dataset,
                "display_name": DISPLAY_NAME.get(dataset, dataset),
                "source_group": group,
                "roc_auc": metrics.get("roc_auc"),
                "pr_auc": metrics.get("pr_auc"),
                "f1": metrics.get("f1"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "accuracy": metrics.get("accuracy"),
                "false_alarm_rate": metrics.get("false_alarm_rate"),
                "missed_alarm_rate": metrics.get("missed_alarm_rate"),
                "threshold": metrics.get("threshold"),
                "eval_normal_windows": metrics.get("eval_normal_windows", meta.get("eval_normal_windows")),
                "eval_anomaly_windows": metrics.get("eval_anomaly_windows", meta.get("eval_anomaly_windows")),
                "train_windows": metrics.get("train_windows", meta.get("train_windows")),
                "note": PROTOCOL_NOTE.get(dataset, ""),
                "run_dir": str(run_dir),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "all_anomaly_detection_metrics.csv", index=False)
    return df


def configure_args(dataset: str, run_dir: Path):
    args = parse_args([])
    args.dataset = dataset
    args.out_dir = str(REPORT_ROOT / "_scale_eval_tmp")
    args.cpu = True
    args.num_workers = 0
    meta = load_json(run_dir / "data_meta.json")
    for key in [
        "window",
        "n_block",
        "n_flow",
        "threshold_iqr_k",
        "threshold_quantile",
        "final_score_mode",
        "score_mode",
        "seed",
    ]:
        if key in meta and hasattr(args, key):
            setattr(args, key, meta[key])
    if "ims_set" in meta:
        args.ims_set = meta["ims_set"]
    if "ims_channel_zero_based" in meta:
        args.ims_channel = int(meta["ims_channel_zero_based"])
    if "ims_train_files" in meta:
        args.ims_train_files = int(meta["ims_train_files"])
    if "ims_fault_start" in meta:
        args.ims_fault_start = int(meta["ims_fault_start"])
    if "fd" in meta and dataset.startswith("cmapss_fd"):
        args.cmapss_fd = str(meta["fd"])
    if dataset.startswith("phm08_fd"):
        args.phm08_fd = dataset.replace("phm08_", "").upper()
    return args


def evenly_spaced_indices(n: int, k: int) -> np.ndarray:
    if n <= 0:
        return np.asarray([], dtype=np.int64)
    if n <= k:
        return np.arange(n, dtype=np.int64)
    return np.unique(np.linspace(0, n - 1, k).round().astype(np.int64))


def feature_block_matrix(features: np.ndarray, names: Sequence[str], n_block: int, statistic: str) -> np.ndarray:
    matrix = []
    for i in range(1, n_block + 1):
        name = f"wavelet_block{i}_{statistic}_code"
        if name not in names:
            raise KeyError(f"Missing feature {name}")
        matrix.append(features[:, names.index(name)])
    return np.stack(matrix, axis=1).astype(np.float32)


def normalize_delta(clean: np.ndarray, injected: np.ndarray) -> np.ndarray:
    deltas = []
    for block in range(clean.shape[1]):
        ref = clean[:, block]
        q25, q75 = np.percentile(ref, [25, 75])
        scale = max(float(q75 - q25), 1e-6)
        deltas.append((injected[:, block] - clean[:, block]) / scale)
    return np.stack(deltas, axis=1).astype(np.float32)


def injected_x(x: np.ndarray, kind: str, dataset: str) -> np.ndarray:
    with torch.no_grad():
        xt = torch.from_numpy(x[:, :, None, :].astype(np.float32))
        xi = inject_scale_anomaly_torch(xt, kind, dataset)
        return xi.cpu().numpy()[:, :, 0, :].astype(np.float32)


def scale_eval_one(dataset: str, run_dir: Path, max_train: int = 600, max_eval: int = 220) -> List[Dict[str, object]]:
    args = configure_args(dataset, run_dir)
    set_seed(int(args.seed))
    train, _, eval_split, _ = make_data(args)
    n_block = int(args.n_block)
    train_idx = evenly_spaced_indices(len(train.x), min(max_train, len(train.x)))
    scorer = fit_wavelet_code_scorer(train.x[train_idx], n_block)

    normal_idx = np.where(eval_split.label == 0)[0]
    if len(normal_idx) == 0:
        normal_idx = np.arange(len(eval_split.x))
    normal_idx = normal_idx[evenly_spaced_indices(len(normal_idx), min(max_eval, len(normal_idx)))]
    x_clean = eval_split.x[normal_idx].astype(np.float32)
    clean_features, names = wavelet_code_stat_features(x_clean, scorer)

    rows: List[Dict[str, object]] = []
    specs = [
        ("short_pulse", "短脉冲", "max", [0]),
        ("slow_drift", "缓慢漂移", "topk", [1, 2] if n_block >= 4 else [min(1, n_block - 1)]),
        ("long_degradation", "长期退化", "mean", [n_block - 1]),
    ]
    for kind, label_cn, statistic, expected in specs:
        x_inj = injected_x(x_clean, kind, dataset)
        inj_features, inj_names = wavelet_code_stat_features(x_inj, scorer)
        if statistic == "mean":
            clean_mat = wavelet_code_scores(x_clean, scorer)
            inj_mat = wavelet_code_scores(x_inj, scorer)
        else:
            clean_mat = feature_block_matrix(clean_features, names, n_block, statistic)
            inj_mat = feature_block_matrix(inj_features, inj_names, n_block, statistic)
        delta = normalize_delta(clean_mat, inj_mat)
        dominant = np.argmax(delta, axis=1)
        hit_mask = np.isin(dominant, np.asarray(expected, dtype=np.int64))
        ratios = {f"block{i + 1}_dominant_percent": float(np.mean(dominant == i) * 100.0) for i in range(n_block)}
        medians = {f"block{i + 1}_median_delta": float(np.median(delta[:, i])) for i in range(n_block)}
        rows.append(
            {
                "dataset": dataset,
                "display_name": DISPLAY_NAME.get(dataset, dataset),
                "injection": kind,
                "injection_cn": label_cn,
                "statistic": statistic,
                "expected_blocks": ",".join(str(i + 1) for i in expected),
                "scale_localization_accuracy": float(np.mean(hit_mask)),
                "n_windows": int(len(x_clean)),
                **ratios,
                **medians,
            }
        )
    return rows


def evaluate_scale_localization(out_dir: Path, datasets: Sequence[str]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for dataset in datasets:
        run_dir = result_dir_for(dataset)
        if run_dir is None:
            continue
        try:
            print(f"[scale] {dataset}")
            rows.extend(scale_eval_one(dataset, run_dir))
        except Exception as exc:
            rows.append(
                {
                    "dataset": dataset,
                    "display_name": DISPLAY_NAME.get(dataset, dataset),
                    "injection": "ERROR",
                    "injection_cn": "错误",
                    "statistic": "-",
                    "expected_blocks": "-",
                    "scale_localization_accuracy": np.nan,
                    "n_windows": 0,
                    "error": str(exc),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "all_scale_localization_metrics.csv", index=False)
    return df


def generate_anomaly_figures(out_dir: Path, metrics_df: pd.DataFrame) -> pd.DataFrame:
    fig_dir = out_dir / "visualizations" / "anomaly_scatter"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, str]] = []
    for _, row in metrics_df.iterrows():
        dataset = str(row["dataset"])
        run_dir = Path(str(row["run_dir"]))
        csv_path = run_dir / "eval_anomaly_scores.csv"
        if not csv_path.exists():
            continue
        try:
            df = pd.read_csv(csv_path)
            paths = plot_anomaly_final(df, fig_dir, dataset)
            scatter = [p for p in paths if p.endswith("_anomaly_scatter_final.png")]
            rows.append(
                {
                    "dataset": dataset,
                    "display_name": str(row["display_name"]),
                    "scatter_path": scatter[0] if scatter else "",
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "dataset": dataset,
                    "display_name": str(row["display_name"]),
                    "scatter_path": "",
                    "error": str(exc),
                }
            )
    figure_df = pd.DataFrame(rows)
    figure_df.to_csv(out_dir / "visualization_index.csv", index=False)
    make_contact_sheet([Path(p) for p in figure_df["scatter_path"].dropna() if str(p)], out_dir / "visualizations" / "anomaly_scatter_contact_sheet.png")
    return figure_df


def make_contact_sheet(paths: Sequence[Path], out_path: Path, cols: int = 3) -> None:
    if not paths:
        return
    images = []
    for path in paths:
        if path.exists():
            images.append((path, plt.imread(path)))
    if not images:
        return
    rows = math.ceil(len(images) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5.2, rows * 3.6))
    axes_arr = np.asarray(axes).reshape(rows, cols)
    for ax in axes_arr.ravel():
        ax.axis("off")
    for ax, (path, image) in zip(axes_arr.ravel(), images):
        ax.imshow(image)
        ax.set_title(path.stem.replace("_anomaly_scatter_final", ""), fontsize=8, fontweight="bold")
        ax.axis("off")
    fig.tight_layout(pad=0.25)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def generate_scale_figures(out_dir: Path, scale_df: pd.DataFrame) -> pd.DataFrame:
    fig_dir = out_dir / "visualizations" / "scale_localization"
    fig_dir.mkdir(parents=True, exist_ok=True)
    colors = ["#2c7fb8", "#f2a93b", "#8b63c7", "#c93f3f"]
    injection_names = {
        "short_pulse": "Short pulse",
        "slow_drift": "Slow drift",
        "long_degradation": "Long degradation",
    }
    rows: List[Dict[str, str]] = []
    valid = scale_df[scale_df["injection"] != "ERROR"].copy()
    for dataset in DATASET_ORDER:
        sub = valid[valid["dataset"] == dataset]
        if sub.empty:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.2), sharex=True)
        for ax, injection in zip(axes, ["short_pulse", "slow_drift", "long_degradation"]):
            row = sub[sub["injection"] == injection]
            if row.empty:
                ax.axis("off")
                continue
            r = row.iloc[0]
            values = [float(r.get(f"block{i}_dominant_percent", np.nan)) for i in range(1, 5)]
            y = np.arange(4)
            ax.barh(y, values, color=colors, edgecolor="#111827", linewidth=0.45, alpha=0.92)
            ax.set_yticks(y, [f"Block {i}" for i in range(1, 5)], fontweight="bold", fontfamily="Times New Roman")
            ax.invert_yaxis()
            ax.set_xlim(0, 100)
            ax.set_title(
                f"{injection_names[injection]}\nAcc={float(r['scale_localization_accuracy']) * 100:.1f}%",
                fontsize=11,
                fontweight="bold",
                fontfamily="Times New Roman",
            )
            ax.grid(axis="x", alpha=0.22, linewidth=0.6)
            for idx, val in enumerate(values):
                if np.isfinite(val):
                    ax.text(
                        min(val + 1.4, 96),
                        idx,
                        f"{val:.1f}%",
                        va="center",
                        fontsize=8.5,
                        fontweight="bold",
                        fontfamily="Times New Roman",
                    )
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.9)
                spine.set_color("#111827")
            ax.tick_params(axis="x", labelsize=9)
            for tick in ax.get_xticklabels():
                tick.set_fontfamily("Times New Roman")
                tick.set_fontweight("bold")
        axes[1].set_xlabel(
            "Dominant-response windows (%)",
            fontsize=11,
            fontweight="bold",
            fontfamily="Times New Roman",
        )
        fig.suptitle(
            f"{DISPLAY_NAME.get(dataset, dataset)} Scale Localization",
            fontsize=15,
            fontweight="bold",
            fontfamily="Times New Roman",
            y=1.05,
        )
        fig.tight_layout()
        path = fig_dir / f"{dataset}_scale_localization.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        rows.append({"dataset": dataset, "display_name": DISPLAY_NAME.get(dataset, dataset), "scale_figure_path": str(path)})

    heat_rows = []
    heat_data = []
    for dataset in DATASET_ORDER:
        sub = valid[valid["dataset"] == dataset]
        if sub.empty:
            continue
        vals = []
        for injection in ["short_pulse", "slow_drift", "long_degradation"]:
            v = sub.loc[sub["injection"] == injection, "scale_localization_accuracy"]
            vals.append(float(v.iloc[0]) * 100.0 if len(v) else np.nan)
        heat_rows.append(DISPLAY_NAME.get(dataset, dataset))
        heat_data.append(vals)
    if heat_data:
        mat = np.asarray(heat_data, dtype=float)
        fig_h = max(5.0, 0.31 * len(heat_rows))
        fig, ax = plt.subplots(figsize=(8.2, fig_h))
        im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
        ax.set_xticks([0, 1, 2], ["Short", "Drift", "Long"], fontweight="bold", fontfamily="Times New Roman")
        ax.set_yticks(np.arange(len(heat_rows)), heat_rows, fontweight="bold", fontfamily="Times New Roman")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                if np.isfinite(val):
                    ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=8, fontweight="bold")
        ax.set_title(
            "Injected-Anomaly Time-scale Localization Accuracy (%)",
            fontsize=12,
            fontweight="bold",
            fontfamily="Times New Roman",
        )
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.9)
            spine.set_color("#111827")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cbar.ax.tick_params(labelsize=8)
        fig.tight_layout()
        heat_path = fig_dir / "scale_localization_accuracy_heatmap.png"
        fig.savefig(heat_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        rows.append({"dataset": "ALL", "display_name": "All datasets", "scale_figure_path": str(heat_path)})
    fig_df = pd.DataFrame(rows)
    fig_df.to_csv(out_dir / "scale_visualization_index.csv", index=False)
    return fig_df


def write_markdown(out_dir: Path, det_df: pd.DataFrame, scale_df: pd.DataFrame, fig_df: pd.DataFrame) -> None:
    lines: List[str] = []
    lines.append("# PCoE/PHM 综合异常检测与时间尺度定位评估")
    lines.append("")
    lines.append("本报告汇总已下载且可读取的数据集。异常检测指标来自 1000 step 的多时间尺度 Glow 原始窗口实验；时间尺度定位指标来自三类人工注入异常的 wavelet/detail code-length attribution head。")
    lines.append("")
    lines.append("## 异常检测结果")
    lines.append("")
    lines.append("| 数据集 | AUC | PR-AUC | F1 | Precision | Recall | Accuracy | 正常窗 | 异常窗 | 备注 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for _, row in det_df.iterrows():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["display_name"]),
                    fmt_float(row.get("roc_auc"), 3),
                    fmt_float(row.get("pr_auc"), 3),
                    fmt_float(row.get("f1"), 3),
                    fmt_float(row.get("precision"), 3),
                    fmt_float(row.get("recall"), 3),
                    fmt_float(row.get("accuracy"), 3),
                    fmt_float(row.get("eval_normal_windows"), 0),
                    fmt_float(row.get("eval_anomaly_windows"), 0),
                    fmt_text(row.get("note", "")),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## 异常时间尺度定位结果")
    lines.append("")
    lines.append("该表的准确率表示：注入某一类异常后，码长增量最大的 block 是否落在预期时间尺度 block 上。真实数据集通常没有逐窗口时间尺度标签，因此这里不是官方标签评估。")
    lines.append("")
    lines.append("| 数据集 | 短脉冲定位 | 缓慢漂移定位 | 长期退化定位 | 平均定位 |")
    lines.append("|---|---:|---:|---:|---:|")
    for dataset in DATASET_ORDER:
        sub = scale_df[(scale_df["dataset"] == dataset) & (scale_df["injection"] != "ERROR")]
        if sub.empty:
            continue
        vals = {}
        for injection in ["short_pulse", "slow_drift", "long_degradation"]:
            v = sub.loc[sub["injection"] == injection, "scale_localization_accuracy"]
            vals[injection] = float(v.iloc[0]) if len(v) else np.nan
        avg = np.nanmean(list(vals.values()))
        lines.append(
            f"| {DISPLAY_NAME.get(dataset, dataset)} | "
            f"{vals['short_pulse'] * 100:.1f}% | "
            f"{vals['slow_drift'] * 100:.1f}% | "
            f"{vals['long_degradation'] * 100:.1f}% | "
            f"{avg * 100:.1f}% |"
        )
    lines.append("")
    lines.append("## 可视化")
    lines.append("")
    lines.append(f"- 异常检测散点图目录：`{out_dir / 'visualizations' / 'anomaly_scatter'}`")
    lines.append(f"- 总览拼图：`{out_dir / 'visualizations' / 'anomaly_scatter_contact_sheet.png'}`")
    lines.append(f"- 异常时间尺度定位图目录：`{out_dir / 'visualizations' / 'scale_localization'}`")
    lines.append("")
    lines.append("## 未完成下载/不可匿名访问的数据集")
    lines.append("")
    lines.append("| 数据集 | 原因 |")
    lines.append("|---|---|")
    for item in UNAVAILABLE_DATASETS:
        lines.append(f"| {item['display_name']} | {item['reason']} |")
    lines.append("")
    lines.append("## 结论要点")
    lines.append("")
    lines.append("- C-MAPSS/PHM08、N-CMAPSS、IMS、Algae、Capacitor、HIRF 等数据上异常检测指标较高，说明原始窗口码长对退化后段或分布改变敏感。")
    lines.append("- Milling、NASA Battery、FEMTO、Aluminum Lap Joint、Battery ALT 的结果较弱，主要原因不是模型一定失效，而是标签协议、工况条件、原始信号稳定性和训练/测试分布差异更复杂。")
    lines.append("- 时间尺度定位最适合作为“人工注入可控异常”的归因实验；它能说明码长增量可用于定位主导时间尺度，但不应把该准确率等同于真实设备故障机理的已标注定位准确率。")
    (out_dir / "comprehensive_analysis.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    copy_code_snapshot(REPORT_ROOT)
    det_df = collect_detection_metrics(REPORT_ROOT)
    fig_df = generate_anomaly_figures(REPORT_ROOT, det_df)
    scale_df = evaluate_scale_localization(REPORT_ROOT, [d for d in DATASET_ORDER if result_dir_for(d) is not None])
    generate_scale_figures(REPORT_ROOT, scale_df)
    write_markdown(REPORT_ROOT, det_df, scale_df, fig_df)
    pd.DataFrame(UNAVAILABLE_DATASETS).to_csv(REPORT_ROOT / "unavailable_datasets.csv", index=False)
    print(REPORT_ROOT)


if __name__ == "__main__":
    main()
