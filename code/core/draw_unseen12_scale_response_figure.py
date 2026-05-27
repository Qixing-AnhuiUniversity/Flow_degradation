#!/usr/bin/env python3
"""Draw intuitive response figures for 12 unseen injected anomalies.

Each row follows the requested visual logic:
  1. injected signal and its intended time scale;
  2. block-wise code-length increment distribution;
  3. most frequent dominant-response block.

The figure uses the full-input epoch-1000 run folders and the 12 unseen
injection variants from the 48-train/12-unseen attribution experiment.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import evaluate_wavelet_detail_supervised_attribution_48train_12unseen_full_input as eval12
from evaluate_wavelet_detail_supervised_attribution_multi_injection import _time_grid
from run_pcoe_comprehensive_eval_report import DATASET_ORDER, DISPLAY_NAME, configure_args
from train_phm_raw_window_glow_anomaly import (
    fit_wavelet_code_scorer,
    make_data,
    set_seed,
    wavelet_code_scores,
    wavelet_code_stat_features,
)


ROOT = Path("runs/full_input_epoch1000_reaudit_20260513")
OUT_DIR = ROOT / "scale_attribution_48train_12unseen" / "figures"
RESPONSE_CSV = ROOT / "scale_attribution_48train_12unseen" / "unseen_12_block_response_long.csv"
VARIANT_CSV = ROOT / "scale_attribution_48train_12unseen" / "variant_scale_attribution_metrics.csv"

BLOCKS = [
    ("Block 1", "short"),
    ("Block 2", "mid-short"),
    ("Block 3", "mid-long"),
    ("Block 4", "long"),
]
BLOCK_COLORS = ["#2C7FB8", "#F2A93B", "#8B62C6", "#C93F3A"]
SCALE_TARGET_BLOCKS = {
    "short": [0],
    "middle": [1, 2],
    "long": [3],
}
SCALE_STATISTIC = {
    "short": "max",
    "middle": "topk",
    "long": "mean",
}
SCALE_TITLE = {
    "short": "short time scale",
    "middle": "middle time scale",
    "long": "long time scale",
}
SCALE_PANEL_TITLE = {
    "short": "short",
    "middle": "medium",
    "long": "long",
}


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
            "axes.titleweight": "bold",
            "axes.labelweight": "bold",
            "axes.linewidth": 1.25,
            "xtick.major.width": 1.1,
            "ytick.major.width": 1.1,
            "figure.dpi": 180,
            "savefig.dpi": 300,
        }
    )


def evenly_spaced_indices(n: int, k: int) -> np.ndarray:
    if n <= 0:
        return np.asarray([], dtype=np.int64)
    if n <= k:
        return np.arange(n, dtype=np.int64)
    return np.unique(np.linspace(0, n - 1, k).round().astype(np.int64))


def choose_clean_windows(split, max_samples: int) -> np.ndarray:
    idx = np.where(split.label == 0)[0]
    if len(idx) == 0:
        idx = np.where(split.label != 1)[0]
    if len(idx) == 0:
        idx = np.arange(len(split.x))
    idx = idx[evenly_spaced_indices(len(idx), min(max_samples, len(idx)))]
    return split.x[idx].astype(np.float32)


def feature_block_matrix(features: np.ndarray, names: Sequence[str], n_block: int, statistic: str) -> np.ndarray:
    cols = []
    for i in range(1, n_block + 1):
        name = f"wavelet_block{i}_{statistic}_code"
        if name not in names:
            raise KeyError(f"Missing feature {name}")
        cols.append(features[:, names.index(name)])
    return np.stack(cols, axis=1).astype(np.float32)


def normalize_delta(clean: np.ndarray, injected: np.ndarray) -> np.ndarray:
    out = []
    for block in range(clean.shape[1]):
        ref = clean[:, block]
        q25, q75 = np.percentile(ref, [25, 75])
        scale = max(float(q75 - q25), 1e-6)
        out.append((injected[:, block] - clean[:, block]) / scale)
    return np.stack(out, axis=1).astype(np.float32)


def compute_response_rows(max_eval_per_dataset: int = 60, max_train_per_dataset: int = 160) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    specs = eval12.UNSEEN_INJECTIONS_12
    for dataset in DATASET_ORDER:
        run_dir = eval12.result_dir_for_full_input(dataset)
        if run_dir is None:
            continue
        print(f"[unseen12-response] {dataset}", flush=True)
        args = configure_args(dataset, run_dir)
        set_seed(int(args.seed))
        train, _, eval_split, _ = make_data(args)
        train_clean = choose_clean_windows(train, max_train_per_dataset)
        eval_clean = choose_clean_windows(eval_split, max_eval_per_dataset)
        if len(train_clean) < 3 or len(eval_clean) < 3:
            continue
        scorer = fit_wavelet_code_scorer(train_clean, int(args.n_block))
        clean_features, names = wavelet_code_stat_features(eval_clean, scorer)
        for spec in specs:
            inj = spec.fn(eval_clean)
            inj_features, inj_names = wavelet_code_stat_features(inj, scorer)
            statistic = SCALE_STATISTIC[spec.scale]
            if statistic == "mean":
                clean_mat = wavelet_code_scores(eval_clean, scorer)
                inj_mat = wavelet_code_scores(inj, scorer)
            else:
                clean_mat = feature_block_matrix(clean_features, names, int(args.n_block), statistic)
                inj_mat = feature_block_matrix(inj_features, inj_names, int(args.n_block), statistic)
            delta = normalize_delta(clean_mat, inj_mat)
            if delta.shape[1] < 4:
                padded = np.zeros((delta.shape[0], 4), dtype=np.float32)
                padded[:, : delta.shape[1]] = delta
                delta = padded
            dominant = np.argmax(delta[:, :4], axis=1)
            for i in range(delta.shape[0]):
                rows.append(
                    {
                        "dataset": dataset,
                        "display_name": DISPLAY_NAME.get(dataset, dataset),
                        "variant": spec.name,
                        "scale": spec.scale,
                        "description": spec.description,
                        "statistic": statistic,
                        "dominant_block": int(dominant[i] + 1),
                        "block1_delta": float(delta[i, 0]),
                        "block2_delta": float(delta[i, 1]),
                        "block3_delta": float(delta[i, 2]),
                        "block4_delta": float(delta[i, 3]),
                    }
                )
    df = pd.DataFrame(rows)
    RESPONSE_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESPONSE_CSV, index=False)
    return df


def signed_log(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log1p(np.abs(values))


def normalize_signal(y: np.ndarray) -> np.ndarray:
    y = y.astype(np.float32)
    y = y - np.nanmean(y)
    denom = max(float(np.nanmax(np.abs(y))), 1e-6)
    return y / denom


def signal_for_spec(spec, length: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    x0 = np.zeros((1, 1, length), dtype=np.float32)
    y = spec.fn(x0)[0, 0]
    return np.linspace(0.0, 1.0, length), normalize_signal(y)


def active_span_from_signal(t: np.ndarray, y: np.ndarray, *, threshold: float = 0.06, pad: float = 0.018) -> Tuple[float, float]:
    active = np.flatnonzero(np.abs(y) >= threshold * max(float(np.nanmax(np.abs(y))), 1e-6))
    if len(active) == 0:
        return 0.46, 0.56
    start = max(0.0, float(t[int(active[0])]) - pad)
    end = min(1.0, float(t[int(active[-1])]) + pad)
    if end - start < 0.018:
        mid = 0.5 * (start + end)
        start, end = max(0.0, mid - 0.018), min(1.0, mid + 0.018)
    return start, end


def shade_signal(ax: plt.Axes, scale: str, t: np.ndarray, y: np.ndarray) -> None:
    if scale == "short":
        start, end = active_span_from_signal(t, y)
        ax.axvspan(start, end, color="#FDE68A", alpha=0.75, zorder=-1)
    elif scale == "middle":
        ax.axvspan(0.22, 0.78, color="#FDE68A", alpha=0.45, zorder=-1)
    else:
        ax.axvspan(0.00, 1.00, color="#FDE68A", alpha=0.30, zorder=-1)


def variant_accuracy_map() -> Dict[str, float]:
    if not VARIANT_CSV.exists():
        return {}
    df = pd.read_csv(VARIANT_CSV)
    sub = df[df["protocol"] == "unseen_12_generalization"].copy()
    return sub.groupby("variant")["accuracy"].mean().to_dict()


def short_label(name: str) -> str:
    return name.replace("unseen_", "").replace("_", " ")


def draw_full_figure(response: pd.DataFrame) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    acc_map = variant_accuracy_map()
    specs = eval12.UNSEEN_INJECTIONS_12
    n_rows = len(specs)
    fig, axes = plt.subplots(
        nrows=n_rows,
        ncols=3,
        figsize=(17.2, 3.15 * n_rows),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.05, 1.25, 1.0]},
    )
    fig.suptitle(
        "Unseen Injected Signal Time Scale and Multiscale Glow Code-length Response",
        fontsize=20,
        fontweight="bold",
        y=1.003,
    )

    for row, spec in enumerate(specs):
        sub = response[response["variant"] == spec.name].copy()
        ax_sig, ax_box, ax_bar = axes[row, 0], axes[row, 1], axes[row, 2]

        t, y = signal_for_spec(spec)
        ax_sig.plot(t, y, color="#111827", linewidth=2.1)
        ax_sig.axhline(0, color="#64748B", linestyle="--", linewidth=1.0)
        shade_signal(ax_sig, spec.scale, t, y)
        ax_sig.text(
            0.03,
            0.90,
            f"{spec.description}\n{SCALE_TITLE[spec.scale]}",
            transform=ax_sig.transAxes,
            ha="left",
            va="top",
            fontsize=9.3,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#CBD5E1", alpha=0.93),
        )
        ax_sig.set_title(short_label(spec.name).title(), fontsize=12.5, fontweight="bold", pad=5)
        ax_sig.set_xlabel("Normalized window time", fontsize=10.5, fontweight="bold")
        ax_sig.set_ylabel("Injected amplitude", fontsize=10.5, fontweight="bold")
        ax_sig.grid(True, color="#D1D5DB", alpha=0.50)

        arrays_raw = [sub[f"block{i}_delta"].to_numpy(dtype=float) for i in range(1, 5)]
        arrays = [signed_log(a) for a in arrays_raw]
        positions = np.arange(1, 5)
        box = ax_box.boxplot(
            arrays,
            positions=positions,
            widths=0.58,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="#111827", linewidth=1.45),
            boxprops=dict(linewidth=1.0, color="#111827"),
            whiskerprops=dict(linewidth=0.95, color="#111827"),
            capprops=dict(linewidth=0.95, color="#111827"),
        )
        for patch, color in zip(box["boxes"], BLOCK_COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.68)
        for idx in SCALE_TARGET_BLOCKS[spec.scale]:
            ax_box.axvspan(idx + 0.55, idx + 1.45, color="#DCFCE7", alpha=0.55, zorder=-1)
        med = np.asarray([np.nanmedian(a) for a in arrays_raw])
        best = int(np.nanargmax(med))
        ax_box.scatter(
            [best + 1],
            [np.nanmedian(arrays[best])],
            marker="*",
            s=180,
            color="#111827",
            edgecolor="white",
            linewidth=0.8,
            zorder=4,
        )
        ax_box.text(
            0.02,
            0.96,
            f"largest median response: {BLOCKS[best][0]} ({BLOCKS[best][1]})",
            transform=ax_box.transAxes,
            ha="left",
            va="top",
            fontsize=8.9,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#CBD5E1", alpha=0.93),
        )
        ax_box.text(
            0.02,
            0.06,
            f"scale-aware statistic: {SCALE_STATISTIC[spec.scale]} block code length",
            transform=ax_box.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#CBD5E1", alpha=0.88),
        )
        ax_box.set_title("How much each block code length increases", fontsize=11.8, fontweight="bold", pad=5)
        ax_box.set_xticks(positions)
        ax_box.set_xticklabels([f"{name}\n{scale}" for name, scale in BLOCKS], fontsize=8.8, fontweight="bold")
        ax_box.set_ylabel("Block Δ code length\nsigned log scale", fontsize=9.8, fontweight="bold")
        ax_box.grid(axis="y", color="#D1D5DB", alpha=0.55)

        pcts = np.asarray([(sub["dominant_block"] == i).mean() * 100.0 for i in range(1, 5)], dtype=float)
        display_order = [3, 2, 1, 0]
        yy = np.arange(4)
        bars = ax_bar.barh(
            yy,
            pcts[display_order],
            color=[BLOCK_COLORS[i] for i in display_order],
            edgecolor="#111827",
            linewidth=0.9,
        )
        for bar, idx in zip(bars, display_order):
            if idx in SCALE_TARGET_BLOCKS[spec.scale]:
                bar.set_edgecolor("#16A34A")
                bar.set_linewidth(2.4)
        best_dom = int(np.nanargmax(pcts))
        best_y = display_order.index(best_dom)
        ax_bar.scatter(
            [min(pcts[best_dom] + 2.0, 96.0)],
            [best_y],
            marker="*",
            s=160,
            color="#111827",
            zorder=5,
        )
        for yi, idx in enumerate(display_order):
            value = pcts[idx]
            ax_bar.text(min(value + 1.5, 94.0), yi, f"{value:.1f}%", ha="left", va="center", fontsize=8.8, fontweight="bold")
        acc = acc_map.get(spec.name, np.nan)
        if np.isfinite(acc):
            ax_bar.text(
                0.98,
                0.08,
                f"Head accuracy={acc * 100:.1f}%",
                transform=ax_bar.transAxes,
                ha="right",
                va="bottom",
                fontsize=9.0,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#CBD5E1", alpha=0.90),
            )
        ax_bar.set_xlim(0, 100)
        ax_bar.set_yticks(yy)
        ax_bar.set_yticklabels([f"{BLOCKS[i][0]}\n{BLOCKS[i][1]}" for i in display_order], fontsize=8.8, fontweight="bold")
        ax_bar.set_xlabel("Dominant-response windows (%)", fontsize=10.3, fontweight="bold")
        ax_bar.set_title("Which block is most often dominant", fontsize=11.8, fontweight="bold", pad=5)
        ax_bar.grid(axis="x", color="#D1D5DB", alpha=0.55)

        for ax in [ax_sig, ax_box, ax_bar]:
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(1.20)
                spine.set_color("#111827")
            for tick in ax.get_xticklabels() + ax.get_yticklabels():
                tick.set_fontweight("bold")

    handles = [
        mpl.patches.Patch(facecolor=BLOCK_COLORS[i], edgecolor="#111827", label=f"{name} {scale}")
        for i, (name, scale) in enumerate(BLOCKS)
    ]
    handles.append(mpl.patches.Patch(facecolor="white", edgecolor="#16A34A", linewidth=2.3, label="expected scale"))
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, -0.005),
        frameon=True,
        prop={"weight": "bold", "size": 9.0},
    )

    out = OUT_DIR / "unseen_12_injected_signal_code_length_response.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def draw_separate_figures(response: pd.DataFrame) -> List[Path]:
    separate_dir = OUT_DIR / "unseen_12_separate_figures"
    separate_dir.mkdir(parents=True, exist_ok=True)
    setup_style()
    acc_map = variant_accuracy_map()
    outputs: List[Path] = []

    for spec in eval12.UNSEEN_INJECTIONS_12:
        sub = response[response["variant"] == spec.name].copy()
        if sub.empty:
            continue
        fig, axes = plt.subplots(
            nrows=1,
            ncols=2,
            figsize=(11.6, 4.2),
            constrained_layout=True,
            gridspec_kw={"width_ratios": [1.05, 1.0]},
        )
        ax_sig, ax_bar = axes

        t, y = signal_for_spec(spec)
        ax_sig.plot(t, y, color="#111827", linewidth=2.2)
        ax_sig.axhline(0, color="#64748B", linestyle="--", linewidth=1.0)
        shade_signal(ax_sig, spec.scale, t, y)
        ax_sig.text(
            0.03,
            0.90,
            f"{spec.description}\n{SCALE_TITLE[spec.scale]}",
            transform=ax_sig.transAxes,
            ha="left",
            va="top",
            fontsize=10.3,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#CBD5E1", alpha=0.93),
        )
        ax_sig.set_title(f"Injected signal: {SCALE_PANEL_TITLE[spec.scale]}", fontsize=14, fontweight="bold", pad=6)
        ax_sig.set_xlabel("Normalized window time", fontsize=12, fontweight="bold")
        ax_sig.set_ylabel("Injected amplitude", fontsize=12, fontweight="bold")
        ax_sig.grid(True, color="#D1D5DB", alpha=0.50)

        pcts = np.asarray([(sub["dominant_block"] == i).mean() * 100.0 for i in range(1, 5)], dtype=float)
        display_order = [3, 2, 1, 0]
        yy = np.arange(4)
        bars = ax_bar.barh(
            yy,
            pcts[display_order],
            color=[BLOCK_COLORS[i] for i in display_order],
            edgecolor="#111827",
            linewidth=1.0,
        )
        for bar, idx in zip(bars, display_order):
            if idx in SCALE_TARGET_BLOCKS[spec.scale]:
                bar.set_edgecolor("#16A34A")
                bar.set_linewidth(2.6)
        best_dom = int(np.nanargmax(pcts))
        for yi, idx in enumerate(display_order):
            if idx == best_dom:
                continue
            value = pcts[idx]
            ax_bar.text(min(value + 1.6, 94.0), yi, f"{value:.1f}%", ha="left", va="center", fontsize=10.3, fontweight="bold")
        ax_bar.set_xlim(0, 100)
        ax_bar.set_yticks(yy)
        ax_bar.set_yticklabels([f"{BLOCKS[i][0]}\n{BLOCKS[i][1]}" for i in display_order], fontsize=10.2, fontweight="bold")
        ax_bar.set_xlabel("Dominant-response windows (%)", fontsize=12, fontweight="bold")
        ax_bar.set_title("Dominant block", fontsize=14, fontweight="bold", pad=6)
        ax_bar.grid(axis="x", color="#D1D5DB", alpha=0.55)

        for ax in axes:
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(1.30)
                spine.set_color("#111827")
            for tick in ax.get_xticklabels() + ax.get_yticklabels():
                tick.set_fontweight("bold")

        out = separate_dir / f"{spec.name}_code_length_response.png"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
        outputs.append(out)
    return outputs


def main() -> None:
    if RESPONSE_CSV.exists():
        response = pd.read_csv(RESPONSE_CSV)
    else:
        response = compute_response_rows()
    out = draw_full_figure(response)
    separate = draw_separate_figures(response)
    print(out)
    print(f"saved {len(separate)} separate figures to {OUT_DIR / 'unseen_12_separate_figures'}")


if __name__ == "__main__":
    main()
