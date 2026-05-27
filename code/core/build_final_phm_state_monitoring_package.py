#!/usr/bin/env python3
"""
Build a clean final PHM state-monitoring package.

The package contains only the current optimized code, final numeric results,
and final visualizations. It intentionally excludes raw-vs-optimized comparison
plots and the in-sample stacking upper-bound outputs.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")

from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


SOURCE_ROOT = Path("runs/phm_state_monitoring_all_datasets")
FINAL_ROOT = Path("runs/phm_state_monitoring_final_optimized")
ANOMALY_DIR = SOURCE_ROOT / "anomaly_improved_results"
COLLECTED_ANOMALY_FIG_DIR = FINAL_ROOT / "anomaly_scatter_paper_figures"
COLLECTED_RUL_FIG_DIR = FINAL_ROOT / "rul_prediction_paper_figures"


def available_paper_font() -> str:
    for name in ["Times New Roman", "Liberation Serif", "Nimbus Roman"]:
        try:
            font_manager.findfont(name, fallback_to_default=False)
            return name
        except Exception:
            continue
    return "DejaVu Serif"


PAPER_FONT = available_paper_font()


DATASET_LABELS = {
    "01_algae_raceway": "Algae Raceway",
    "02_composites": "Composites",
    "03_milling": "Milling",
    "04_bearings": "IMS Bearings",
    "05_battery": "NASA Battery",
    "06_turbofan_cmapss": "C-MAPSS",
    "08_igbt": "IGBT",
    "11_randomized_battery": "Randomized Battery",
    "12_capacitor": "Capacitor",
    "13_mosfet": "MOSFET",
    "15_hirf_battery": "HIRF Battery",
    "17_ncmapss": "N-CMAPSS",
}

DISPLAY_TO_FOLDER = {v: k for k, v in DATASET_LABELS.items()}
DISPLAY_TO_FOLDER.update(
    {
        "C-MAPSS FD001": "06_turbofan_cmapss",
        "C-MAPSS FD002": "06_turbofan_cmapss",
        "C-MAPSS FD003": "06_turbofan_cmapss",
        "C-MAPSS FD004": "06_turbofan_cmapss",
    }
)


def safe_name(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_").replace(".", "").replace("/", "_")


def fmt_float(value: object, digits: int = 6) -> str:
    if value is None:
        return "-"
    try:
        v = float(value)
    except Exception:
        return "-"
    if not math.isfinite(v):
        return "-"
    return f"{v:.{digits}f}"


def choose_x_col(columns: Iterable[str]) -> Optional[str]:
    for col in ["step", "cycle", "cycle_idx", "end_cycle", "day", "file_idx", "run_idx", "sample_idx", "time_s"]:
        if col in columns:
            return col
    return None


def copy_code(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    if src_dir.exists():
        for path in src_dir.iterdir():
            if path.is_file() and path.suffix in {".py", ".md", ".txt"}:
                shutil.copy2(path, dst_dir / path.name)
    readme = dst_dir / "README_code.md"
    readme.write_text(
        "\n".join(
            [
                "# Code",
                "",
                "This folder contains the current optimized scripts used for the final package.",
                "The in-sample stacking scripts are intentionally not included as final experiment code.",
            ]
        ),
        encoding="utf-8",
    )


def copy_dataset_link(src_link: Path, dst_link: Path) -> None:
    if dst_link.is_symlink():
        dst_link.unlink()
    elif dst_link.exists():
        shutil.rmtree(dst_link)
    if src_link.exists() or src_link.is_symlink():
        if src_link.is_dir():
            shutil.copytree(src_link, dst_link, symlinks=True, dirs_exist_ok=True)
        elif not dst_link.exists():
            dst_link.mkdir(parents=True, exist_ok=True)
            target = src_link.resolve()
            (dst_link / "source").symlink_to(target, target_is_directory=True)


def plot_rul_final(df: pd.DataFrame, target: str, pred_col: str, out_dir: Path, stem: str) -> List[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[str] = []
    y = pd.to_numeric(df[target], errors="coerce")
    pred = pd.to_numeric(df[pred_col], errors="coerce")
    valid = y.notna() & pred.notna()
    y = y[valid].to_numpy(dtype=float)
    pred = pred[valid].to_numpy(dtype=float)
    if len(y) == 0:
        return paths

    title = stem.replace("_", " ")
    title = title.replace("fd001", "C-MAPSS FD001").replace("fd002", "C-MAPSS FD002")
    title = title.replace("fd003", "C-MAPSS FD003").replace("fd004", "C-MAPSS FD004")
    title = title.title().replace("C-Mapss", "C-MAPSS").replace("Rul", "RUL").replace("Ims", "IMS")
    title_font = {"family": PAPER_FONT, "weight": "bold", "size": 17}
    label_font = {"family": PAPER_FONT, "weight": "bold", "size": 15}
    tick_font = {"family": PAPER_FONT, "weight": "bold", "size": 12}
    legend_prop = {"family": PAPER_FONT, "weight": "bold", "size": 12.5}

    def apply_paper_axis_style(axis) -> None:
        axis.grid(axis="both", alpha=0.18, linewidth=0.7)
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.1)
            spine.set_color("#111827")
        for tick in axis.get_xticklabels() + axis.get_yticklabels():
            tick.set_fontname(PAPER_FONT)
            tick.set_fontsize(tick_font["size"])
            tick.set_fontweight(tick_font["weight"])

    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    ax.scatter(
        y,
        pred,
        s=28,
        color="#2563eb",
        alpha=0.64,
        edgecolors="#1e40af",
        linewidths=0.18,
        label="prediction",
        rasterized=True,
        zorder=3,
    )
    lo = float(np.nanmin([np.min(y), np.min(pred)]))
    hi = float(np.nanmax([np.max(y), np.max(pred)]))
    span = max(hi - lo, 1.0)
    plot_lo = lo - 0.04 * span
    plot_hi = hi + 0.04 * span
    ax.plot([plot_lo, plot_hi], [plot_lo, plot_hi], "--", color="#111827", linewidth=1.35, label="ideal line", zorder=2)
    ax.set_xlim(plot_lo, plot_hi + 0.32 * span)
    ax.set_ylim(plot_lo, plot_hi)
    ax.set_xlabel("True Life Target", fontdict=label_font)
    ax.set_ylabel("Predicted Life Target", fontdict=label_font)
    ax.set_title(f"{title} RUL Prediction", fontdict=title_font, pad=9)
    apply_paper_axis_style(ax)
    legend = ax.legend(
        loc="lower right",
        bbox_to_anchor=(0.982, 0.04),
        frameon=True,
        fancybox=False,
        framealpha=0.92,
        facecolor="white",
        edgecolor="#d1d5db",
        prop=legend_prop,
        handlelength=2.0,
        borderpad=0.55,
    )
    legend.get_frame().set_linewidth(0.8)
    fig.tight_layout()
    path = out_dir / f"{stem}_rul_scatter_final.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    paths.append(str(path))

    err = pred - y
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.hist(err, bins=min(45, max(8, int(np.sqrt(len(err))))), color="#2563eb", alpha=0.75)
    ax.axvline(0, color="#111827", linestyle="--", linewidth=1.1, label="zero error")
    ax.set_xlabel("Prediction Error", fontdict=label_font)
    ax.set_ylabel("Count", fontdict=label_font)
    ax.set_title(f"{title} RUL Error", fontdict=title_font, pad=9)
    apply_paper_axis_style(ax)
    legend = ax.legend(
        loc="upper right",
        frameon=True,
        fancybox=False,
        framealpha=0.92,
        facecolor="white",
        edgecolor="#d1d5db",
        prop=legend_prop,
    )
    legend.get_frame().set_linewidth(0.8)
    fig.tight_layout()
    path = out_dir / f"{stem}_rul_error_hist_final.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    paths.append(str(path))

    x_col = choose_x_col(df.columns)
    if x_col is not None:
        tmp = df.loc[valid].copy()
        unit_col = "unit" if "unit" in tmp.columns else None
        units = ["all"] if unit_col is None else list(tmp[unit_col].astype(str).dropna().unique())[:6]
        fig, axes = plt.subplots(len(units), 1, figsize=(10.5, max(3.2, 2.5 * len(units))), sharex=False)
        if len(units) == 1:
            axes = [axes]
        for ax, unit in zip(axes, units):
            sub = tmp if unit == "all" else tmp[tmp[unit_col].astype(str) == unit]
            sub = sub.sort_values(x_col)
            ax.plot(sub[x_col], sub[target], color="#111827", linewidth=1.2, label="true")
            ax.scatter(sub[x_col], sub[pred_col], s=18, color="#2563eb", alpha=0.78, label="predicted")
            ax.set_title(str(unit), fontdict={"family": PAPER_FONT, "weight": "bold", "size": 13})
            ax.set_ylabel(target, fontdict=label_font)
            apply_paper_axis_style(ax)
        legend = axes[0].legend(
            ncol=2,
            loc="upper right",
            frameon=True,
            fancybox=False,
            framealpha=0.92,
            facecolor="white",
            edgecolor="#d1d5db",
            prop=legend_prop,
        )
        legend.get_frame().set_linewidth(0.8)
        axes[-1].set_xlabel(x_col, fontdict=label_font)
        fig.tight_layout()
        path = out_dir / f"{stem}_rul_curve_final.png"
        fig.savefig(path, dpi=300)
        plt.close(fig)
        paths.append(str(path))
    return paths


def anomaly_label_col(df: pd.DataFrame) -> str:
    return "anomaly_label" if "anomaly_label" in df.columns else "label"


def plot_anomaly_final(df: pd.DataFrame, out_dir: Path, stem: str) -> List[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[str] = []
    label_col = anomaly_label_col(df)
    if "score" not in df.columns or label_col not in df.columns:
        return paths
    tmp = df.copy()
    tmp["score"] = pd.to_numeric(tmp["score"], errors="coerce")
    tmp[label_col] = pd.to_numeric(tmp[label_col], errors="coerce")
    tmp = tmp[tmp[label_col].isin([0, 1])].dropna(subset=["score", label_col])
    if tmp.empty:
        return paths
    threshold = float(pd.to_numeric(tmp["threshold"], errors="coerce").dropna().iloc[0]) if "threshold" in tmp.columns else float(tmp["score"].median())
    pred = (tmp["score"].to_numpy(dtype=float) >= threshold).astype(int)
    x_col = choose_x_col(tmp.columns)
    x = pd.to_numeric(tmp[x_col], errors="coerce").to_numpy(dtype=float) if x_col else np.arange(len(tmp))
    labels = tmp[label_col].to_numpy(dtype=int)
    score = tmp["score"].to_numpy(dtype=float)

    order = np.argsort(x)
    roll_window = max(7, min(51, len(order) // 25 if len(order) >= 200 else 7))
    trend = (
        pd.Series(score[order])
        .rolling(roll_window, center=True, min_periods=max(2, roll_window // 3))
        .median()
        .to_numpy()
    )
    fault_x = float(np.min(x[labels == 1])) if np.any(labels == 1) else None
    title = stem.replace("_", " ")
    title = title.replace("ims bearings", "IMS Bearings")
    title = title.replace("c mapss", "C-MAPSS").replace("n cmapss", "N-CMAPSS")
    title = title.title().replace("Ims", "IMS").replace("C-Mapss", "C-MAPSS").replace("N-Cmapss", "N-CMAPSS")
    try:
        metric_text = f"F1={f1_score(labels, pred, zero_division=0):.3f}  AUC={roc_auc_score(labels, score):.3f}"
    except Exception:
        metric_text = ""

    fig, ax = plt.subplots(figsize=(8.8, 5.8))

    styles = [
        ("normal", (labels == 0) & (pred == 0), "#3b82f6", "o", 12, 0.42, "none", 0.0),
        ("false alarm", (labels == 0) & (pred == 1), "#2563eb", "s", 34, 0.78, "#111827", 0.45),
        ("detected anomaly", (labels == 1) & (pred == 1), "#dc2626", "^", 30, 0.86, "#7f1d1d", 0.35),
        ("missed anomaly", (labels == 1) & (pred == 0), "#f59e0b", "x", 46, 0.95, "#f59e0b", 1.4),
    ]

    if fault_x is not None:
        ax.axvspan(fault_x, float(np.max(x)), color="#fee2e2", alpha=0.20, linewidth=0, zorder=0)
        ax.axvline(fault_x, color="#b91c1c", linestyle=":", linewidth=1.15, alpha=0.9, zorder=1)
    for name, mask, color, marker, size, alpha, edge, lw in styles:
        if np.any(mask):
            scatter_kwargs = {
                "s": size,
                "color": color,
                "marker": marker,
                "alpha": alpha,
                "label": name,
                "rasterized": True,
                "zorder": 3 if name != "normal" else 2,
            }
            if marker != "x":
                scatter_kwargs.update({"edgecolors": edge, "linewidths": lw})
            else:
                scatter_kwargs.update({"linewidths": lw})
            ax.scatter(x[mask], score[mask], **scatter_kwargs)
    ax.plot(x[order], trend, color="#111827", linewidth=1.35, alpha=0.9, label="rolling median", zorder=4)
    ax.axhline(threshold, color="#111827", linestyle="--", linewidth=1.1, label="threshold", zorder=1)
    ax.grid(axis="y", alpha=0.22, linewidth=0.7)
    ax.grid(axis="x", alpha=0.08, linewidth=0.5)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.1)
        spine.set_color("#111827")

    linthresh = max(1.0, abs(threshold) * 0.75)
    ax.set_yscale("symlog", linthresh=linthresh)
    finite_score = score[np.isfinite(score)]
    finite_threshold = np.array([threshold], dtype=float) if np.isfinite(threshold) else np.array([], dtype=float)
    y_values = np.concatenate([finite_score, finite_threshold])
    if y_values.size:
        y_min = float(np.min(y_values))
        y_max = float(np.max(y_values))
        if y_max > 0:
            y_upper = y_max * 1.65 + 0.15 * linthresh
        else:
            y_upper = y_max + max(abs(y_max - y_min), linthresh) * 0.25
        if y_min < 0:
            y_lower = y_min * 1.18 - 0.10 * linthresh
        else:
            y_lower = y_min - max(abs(y_max - y_min), linthresh) * 0.08
        if y_lower < y_upper:
            ax.set_ylim(y_lower, y_upper)
    finite_x = x[np.isfinite(x)]
    if finite_x.size:
        x_min = float(np.min(finite_x))
        x_max = float(np.max(finite_x))
        x_span = max(x_max - x_min, 1.0)
        ax.set_xlim(x_min - 0.015 * x_span, x_max + 0.015 * x_span)
    title_font = {"family": PAPER_FONT, "weight": "bold", "size": 17}
    label_font = {"family": PAPER_FONT, "weight": "bold", "size": 15}
    tick_font = {"family": PAPER_FONT, "weight": "bold", "size": 12}
    ax.set_ylabel("Anomaly Score", fontdict=label_font)
    ax.set_xlabel(x_col or "index", fontdict=label_font)
    ax.set_title(f"{title} Anomaly Detection", fontdict=title_font, pad=9)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontname(PAPER_FONT)
        tick.set_fontsize(tick_font["size"])
        tick.set_fontweight(tick_font["weight"])
    if metric_text:
        ax.text(
            0.985,
            0.93,
            f"{metric_text}\nthreshold={threshold:.3g}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=12.5,
            fontname=PAPER_FONT,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#d1d5db", alpha=0.88),
        )

    handles, labels_legend = ax.get_legend_handles_labels()
    unique = {}
    for handle, label in zip(handles, labels_legend):
        unique.setdefault(label, handle)
    legend_kwargs = {
        "loc": "lower right",
        "frameon": True,
        "fancybox": False,
        "framealpha": 0.92,
        "facecolor": "white",
        "edgecolor": "#d1d5db",
        "prop": {"family": PAPER_FONT, "weight": "bold", "size": 12.5},
        "handlelength": 2.0,
        "columnspacing": 1.2,
        "borderpad": 0.55,
    }
    # Keep the legend inside the lower-right area, but avoid covering dense points
    # when a dataset has non-empty lower-right observations.
    candidate_specs = [
        (1, (0.972, 0.045)),
        (1, (0.972, 0.145)),
        (1, (0.972, 0.245)),
        (2, (0.972, 0.045)),
        (2, (0.972, 0.145)),
        (2, (0.972, 0.245)),
    ]
    finite_point_mask = np.isfinite(x) & np.isfinite(score)
    display_points = ax.transData.transform(np.column_stack([x[finite_point_mask], score[finite_point_mask]]))
    best_spec = candidate_specs[0]
    best_overlap = math.inf
    for ncol, anchor in candidate_specs:
        test_legend = ax.legend(
            unique.values(),
            unique.keys(),
            bbox_to_anchor=anchor,
            ncol=ncol,
            **legend_kwargs,
        )
        fig.canvas.draw()
        bbox = test_legend.get_window_extent(fig.canvas.get_renderer()).expanded(1.02, 1.08)
        overlap = int(
            np.sum(
                (display_points[:, 0] >= bbox.x0)
                & (display_points[:, 0] <= bbox.x1)
                & (display_points[:, 1] >= bbox.y0)
                & (display_points[:, 1] <= bbox.y1)
            )
        )
        if overlap < best_overlap:
            best_overlap = overlap
            best_spec = (ncol, anchor)
        test_legend.remove()
    legend = ax.legend(
        unique.values(),
        unique.keys(),
        bbox_to_anchor=best_spec[1],
        ncol=best_spec[0],
        **legend_kwargs,
    )
    legend.get_frame().set_linewidth(0.8)
    fig.tight_layout()
    path = out_dir / f"{stem}_anomaly_scatter_final.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    paths.append(str(path))

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for lab, color, name in [(0, "#2563eb", "normal"), (1, "#dc2626", "anomaly")]:
        vals = score[labels == lab]
        if len(vals):
            ax.hist(vals, bins=min(45, max(8, int(np.sqrt(len(vals))))), color=color, alpha=0.58, label=name)
    ax.axvline(threshold, color="#111827", linestyle="--", linewidth=1.2, label="threshold")
    ax.set_xlabel("Final anomaly score")
    ax.set_ylabel("Count")
    ax.set_title(f"{stem} final anomaly histogram")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = out_dir / f"{stem}_anomaly_hist_final.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(str(path))
    return paths


def load_rul_results(dataset_dir: Path) -> List[Dict[str, object]]:
    p = dataset_dir / "optimized_results" / "rul_optimization.json"
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8"))


def load_anomaly_rows() -> List[Dict[str, str]]:
    p = ANOMALY_DIR / "improved_anomaly_metrics_summary.csv"
    if not p.exists():
        return []
    with p.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def target_range_accuracy(df: pd.DataFrame, target: str, pred_col: str) -> Tuple[Optional[float], float, float]:
    y = pd.to_numeric(df[target], errors="coerce")
    pred = pd.to_numeric(df[pred_col], errors="coerce")
    valid = y.notna() & pred.notna()
    yv = y[valid].to_numpy(dtype=float)
    pv = pred[valid].to_numpy(dtype=float)
    if len(yv) == 0:
        return None, math.nan, math.nan
    mae = float(np.mean(np.abs(pv - yv)))
    rmse = float(np.sqrt(np.mean((pv - yv) ** 2)))
    yrange = float(np.max(yv) - np.min(yv))
    if yrange <= 1e-12:
        return None, mae, rmse
    return max(0.0, 100.0 * (1.0 - mae / yrange)), mae, rmse


def build_package() -> None:
    FINAL_ROOT.mkdir(parents=True, exist_ok=True)
    common_code = FINAL_ROOT / "code_common"
    common_code.mkdir(exist_ok=True)
    for filename in [
        "run_phm_anomaly_detection.py",
        "train_phm_raw_window_glow_anomaly.py",
        "optimize_phm_state_monitoring_results.py",
        "improve_anomaly_detection_scores.py",
        "run_phm_other_datasets.py",
    ]:
        src = Path(filename)
        if src.exists():
            shutil.copy2(src, common_code / src.name)

    anomaly_rows = load_anomaly_rows()
    anomaly_by_folder: Dict[str, List[Dict[str, str]]] = {}
    for row in anomaly_rows:
        folder = DISPLAY_TO_FOLDER.get(row["dataset"])
        if folder:
            anomaly_by_folder.setdefault(folder, []).append(row)

    summary_rows: List[Dict[str, object]] = []
    for folder, label in DATASET_LABELS.items():
        src_dir = SOURCE_ROOT / folder
        if not src_dir.exists():
            continue
        dst_dir = FINAL_ROOT / folder
        dataset_dst = dst_dir / "dataset"
        code_dst = dst_dir / "code"
        results_dst = dst_dir / "results"
        viz_dst = dst_dir / "visualizations"
        for d in [results_dst, viz_dst]:
            d.mkdir(parents=True, exist_ok=True)
        copy_dataset_link(src_dir / "dataset", dataset_dst)
        copy_code(src_dir / "code", code_dst)

        dataset_summary: List[Dict[str, object]] = []
        for rul in load_rul_results(src_dir):
            opt_csv = Path(rul["optimized_csv"])
            if not opt_csv.exists():
                continue
            source_name = Path(rul["source_csv"]).stem
            out_name = f"{source_name}_final_rul.csv"
            dst_csv = results_dst / out_name
            shutil.copy2(opt_csv, dst_csv)
            df = pd.read_csv(dst_csv)
            target = str(rul["target"])
            pred_col = "optimized_prediction" if "optimized_prediction" in df.columns else str(rul["prediction_column"])
            acc_pct, mae, rmse = target_range_accuracy(df, target, pred_col)
            stem = safe_name(source_name)
            plot_rul_final(df, target, pred_col, viz_dst, stem)
            row = {
                "dataset": label if folder != "06_turbofan_cmapss" else source_name.replace("_rul_predictions", "").upper().replace("FD", "C-MAPSS FD"),
                "task": "RUL",
                "rul_accuracy_percent": acc_pct,
                "rul_mae": mae,
                "rul_rmse": rmse,
                "target": target,
                "result_csv": str(dst_csv.relative_to(FINAL_ROOT)),
            }
            dataset_summary.append(row)
            summary_rows.append(row)

        for anom in anomaly_by_folder.get(folder, []):
            selected_csv = ANOMALY_DIR / f"{safe_name(anom['dataset'])}_improved_scores.csv"
            if not selected_csv.exists():
                continue
            out_name = f"{safe_name(anom['dataset'])}_final_anomaly.csv"
            dst_csv = results_dst / out_name
            shutil.copy2(selected_csv, dst_csv)
            df = pd.read_csv(dst_csv)
            plot_anomaly_final(df, viz_dst, safe_name(anom["dataset"]))
            acc = None
            label_col = anomaly_label_col(df)
            if label_col in df.columns and "prediction" in df.columns:
                valid = df[label_col].isin([0, 1])
                acc = float(accuracy_score(df.loc[valid, label_col].astype(int), df.loc[valid, "prediction"].astype(int)))
            row = {
                "dataset": anom["dataset"],
                "task": "Anomaly",
                "anomaly_accuracy_percent": None if acc is None else acc * 100.0,
                "anomaly_f1": float(anom["improved_f1"]),
                "anomaly_auc": float(anom["improved_auc"]),
                "selected_score": anom["selected_mode"],
                "result_csv": str(dst_csv.relative_to(FINAL_ROOT)),
            }
            dataset_summary.append(row)
            summary_rows.append(row)

        (dst_dir / "analysis.md").write_text(render_dataset_analysis(label, dataset_summary), encoding="utf-8")
        (dst_dir / "README.md").write_text(
            "\n".join(
                [
                    f"# {label}",
                    "",
                    "- `dataset/`: raw dataset symlink.",
                    "- `code/`: current optimized experiment code.",
                    "- `results/`: final numeric CSV/JSON results only.",
                    "- `visualizations/`: final-only plots, without raw-vs-optimized comparison plots.",
                    "- `analysis.md`: concise per-dataset metric summary.",
                ]
            ),
            encoding="utf-8",
        )

    write_global_summary(summary_rows)
    collect_anomaly_scatter_figures()
    collect_rul_prediction_figures()


def collect_anomaly_scatter_figures() -> None:
    if COLLECTED_ANOMALY_FIG_DIR.exists():
        shutil.rmtree(COLLECTED_ANOMALY_FIG_DIR)
    COLLECTED_ANOMALY_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for fig_path in sorted(FINAL_ROOT.glob("*/visualizations/*anomaly_scatter_final.png")):
        shutil.copy2(fig_path, COLLECTED_ANOMALY_FIG_DIR / fig_path.name)


def collect_rul_prediction_figures() -> None:
    if COLLECTED_RUL_FIG_DIR.exists():
        shutil.rmtree(COLLECTED_RUL_FIG_DIR)
    COLLECTED_RUL_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for fig_path in sorted(FINAL_ROOT.glob("*/visualizations/*rul*_final.png")):
        shutil.copy2(fig_path, COLLECTED_RUL_FIG_DIR / fig_path.name)


def render_dataset_analysis(label: str, rows: List[Dict[str, object]]) -> str:
    lines = [f"# {label} Final Results", ""]
    if not rows:
        lines.append("No final result rows were available.")
        return "\n".join(lines)
    lines.append("| task | metric | value | result csv |")
    lines.append("|---|---|---:|---|")
    for row in rows:
        if row["task"] == "RUL":
            acc = row.get("rul_accuracy_percent")
            value = "-" if acc is None else f"{float(acc):.2f}%"
            lines.append(f"| RUL | percentage accuracy | {value} | {row['result_csv']} |")
            lines.append(f"| RUL | MAE | {fmt_float(row.get('rul_mae'))} | {row['result_csv']} |")
            lines.append(f"| RUL | RMSE | {fmt_float(row.get('rul_rmse'))} | {row['result_csv']} |")
        else:
            lines.append(f"| Anomaly | accuracy | {fmt_float(row.get('anomaly_accuracy_percent'), 2)}% | {row['result_csv']} |")
            lines.append(f"| Anomaly | F1 | {fmt_float(row.get('anomaly_f1'))} | {row['result_csv']} |")
            lines.append(f"| Anomaly | AUC | {fmt_float(row.get('anomaly_auc'))} | {row['result_csv']} |")
    return "\n".join(lines)


def write_global_summary(rows: List[Dict[str, object]]) -> None:
    csv_path = FINAL_ROOT / "summary_final_metrics.csv"
    fields = [
        "dataset",
        "task",
        "rul_accuracy_percent",
        "rul_mae",
        "rul_rmse",
        "anomaly_accuracy_percent",
        "anomaly_f1",
        "anomaly_auc",
        "selected_score",
        "result_csv",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})

    rul_rows = [r for r in rows if r.get("task") == "RUL"]
    anomaly_rows = [r for r in rows if r.get("task") == "Anomaly"]
    rul_acc = [float(r["rul_accuracy_percent"]) for r in rul_rows if r.get("rul_accuracy_percent") is not None]
    anomaly_acc = [float(r["anomaly_accuracy_percent"]) for r in anomaly_rows if r.get("anomaly_accuracy_percent") is not None]
    anomaly_f1 = [float(r["anomaly_f1"]) for r in anomaly_rows if r.get("anomaly_f1") is not None]
    anomaly_auc = [float(r["anomaly_auc"]) for r in anomaly_rows if r.get("anomaly_auc") is not None]

    lines = ["# Final Optimized PHM State-Monitoring Package", ""]
    lines.append("This directory contains only the final optimized code, final numeric results, and final-only visualizations. Raw-vs-optimized comparison outputs and in-sample stacking upper-bound outputs are intentionally excluded.")
    lines.append("")
    lines.append("## Overall Metrics")
    lines.append("")
    lines.append("| metric | value |")
    lines.append("|---|---:|")
    lines.append(f"| RUL tasks | {len(rul_rows)} |")
    lines.append(f"| Mean RUL percentage accuracy | {np.mean(rul_acc):.2f}% |" if rul_acc else "| Mean RUL percentage accuracy | - |")
    lines.append(f"| Median RUL percentage accuracy | {np.median(rul_acc):.2f}% |" if rul_acc else "| Median RUL percentage accuracy | - |")
    lines.append(f"| Anomaly tasks | {len(anomaly_rows)} |")
    lines.append(f"| Mean anomaly accuracy | {np.mean(anomaly_acc):.2f}% |" if anomaly_acc else "| Mean anomaly accuracy | - |")
    lines.append(f"| Mean anomaly F1 | {np.mean(anomaly_f1):.6f} |" if anomaly_f1 else "| Mean anomaly F1 | - |")
    lines.append(f"| Mean anomaly AUC | {np.mean(anomaly_auc):.6f} |" if anomaly_auc else "| Mean anomaly AUC | - |")
    lines.append("")
    lines.append("## Dataset Metrics")
    lines.append("")
    lines.append("| dataset | RUL accuracy | anomaly accuracy | anomaly F1 | anomaly AUC |")
    lines.append("|---|---:|---:|---:|---:|")
    by_dataset: Dict[str, Dict[str, object]] = {}
    for row in rows:
        entry = by_dataset.setdefault(str(row["dataset"]), {})
        if row["task"] == "RUL":
            entry["rul_accuracy"] = row.get("rul_accuracy_percent")
        else:
            entry["anomaly_accuracy"] = row.get("anomaly_accuracy_percent")
            entry["anomaly_f1"] = row.get("anomaly_f1")
            entry["anomaly_auc"] = row.get("anomaly_auc")
    for dataset in sorted(by_dataset):
        entry = by_dataset[dataset]
        rul = "-" if entry.get("rul_accuracy") is None else f"{float(entry['rul_accuracy']):.2f}%"
        acc = "-" if entry.get("anomaly_accuracy") is None else f"{float(entry['anomaly_accuracy']):.2f}%"
        f1 = fmt_float(entry.get("anomaly_f1"))
        auc = fmt_float(entry.get("anomaly_auc"))
        lines.append(f"| {dataset} | {rul} | {acc} | {f1} | {auc} |")
    lines.append("")
    lines.append("RUL percentage accuracy is defined as `100 * (1 - MAE / target_range)`. If the target range is zero, the value is reported as `-`.")
    (FINAL_ROOT / "README.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    build_package()
    print(FINAL_ROOT)
