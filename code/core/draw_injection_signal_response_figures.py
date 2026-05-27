#!/usr/bin/env python3
"""Direct visual explanation of injected anomaly time scale and block response.

This script is intentionally more explanatory than compact:
each row follows the same causal chain

    injected perturbation -> block-wise code-length increase -> dominant block ratio

so the reader can see both the artificial signal time scale and the observed
Glow block that most often responds.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("runs/injected_scale_response")
OUT = ROOT / "paper_attribution_figures"

INJECTION_ORDER = ["short_pulse", "slow_drift", "long_degradation"]
INJECTION_TITLES = {
    "short_pulse": "Short pulse anomaly",
    "slow_drift": "Slow drift anomaly",
    "long_degradation": "Long degradation anomaly",
}
INJECTION_NOTES = {
    "short_pulse": "localized impulse\nshort time scale",
    "slow_drift": "smooth S-shaped drift\nmiddle time scale",
    "long_degradation": "sustained state shift\nlong time scale",
}
BLOCKS = [
    ("block1_short_delta_excess", "Block 1", "short"),
    ("block2_middle-short_delta_excess", "Block 2", "mid-short"),
    ("block3_middle-long_delta_excess", "Block 3", "mid-long"),
    ("block4_long_delta_excess", "Block 4", "long"),
]
BLOCK_COLORS = ["#2878B5", "#F2A93B", "#8A5FBF", "#C43C39"]
TARGET_BLOCKS = {
    "short_pulse": [0],
    "slow_drift": [1, 2],
    "long_degradation": [3],
}


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "axes.titleweight": "bold",
            "axes.labelweight": "bold",
            "axes.linewidth": 1.35,
            "xtick.major.width": 1.1,
            "ytick.major.width": 1.1,
            "figure.dpi": 180,
            "savefig.dpi": 300,
        }
    )


def injected_patterns(length: int = 128) -> dict[str, np.ndarray]:
    t = np.linspace(0.0, 1.0, length)
    pulse = np.zeros(length)
    pulse[length // 2] = 3.0

    grid = np.linspace(-1.0, 1.0, length, dtype=np.float32)
    drift = np.tanh(2.5 * grid)
    drift = drift - drift.mean()
    taper = np.exp(-0.5 * (grid / 0.72) ** 2)
    drift = 2.8 * drift * taper

    degradation = np.ones(length) * 0.8
    return {
        "short_pulse": pulse,
        "slow_drift": drift,
        "long_degradation": degradation,
    }


def signed_log(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log1p(np.abs(values))


def block_response_arrays(win: pd.DataFrame, injection: str) -> list[np.ndarray]:
    sub = win[win["injection"] == injection]
    return [sub[col].to_numpy(dtype=float) for col, _, _ in BLOCKS]


def dominant_percentages(win: pd.DataFrame, injection: str) -> np.ndarray:
    sub = win[win["injection"] == injection]
    out = []
    for _, _, scale in BLOCKS:
        if scale == "mid-short":
            scale_name = "middle-short"
        elif scale == "mid-long":
            scale_name = "middle-long"
        else:
            scale_name = scale
        out.append(float(np.mean(sub["dominant_scale"] == scale_name) * 100.0))
    return np.asarray(out)


def draw_signal_to_response() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    setup_style()
    win = pd.read_csv(ROOT / "injected_window_scale_response.csv")
    patterns = injected_patterns()

    fig, axes = plt.subplots(
        nrows=3,
        ncols=3,
        figsize=(14.5, 9.2),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.05, 1.25, 1.0]},
    )
    fig.suptitle(
        "Injected Signal Time Scale and Multiscale Glow Code-length Response",
        fontsize=17,
        fontweight="bold",
        y=1.02,
    )

    t = np.linspace(0.0, 1.0, len(next(iter(patterns.values()))))
    x_pos = np.arange(1, len(BLOCKS) + 1)

    for row, injection in enumerate(INJECTION_ORDER):
        pattern = patterns[injection]

        ax_sig = axes[row, 0]
        ax_sig.plot(t, pattern, color="#111827", linewidth=2.2)
        ax_sig.axhline(0, color="#64748B", linestyle="--", linewidth=1.0)
        if injection == "short_pulse":
            ax_sig.axvspan(0.49, 0.51, color="#FDE68A", alpha=0.75, zorder=-1)
        elif injection == "slow_drift":
            ax_sig.axvspan(0.24, 0.76, color="#FDE68A", alpha=0.45, zorder=-1)
        else:
            ax_sig.axvspan(0.0, 1.0, color="#FDE68A", alpha=0.28, zorder=-1)
        ax_sig.text(
            0.03,
            0.92,
            INJECTION_NOTES[injection],
            transform=ax_sig.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
        )
        ax_sig.set_title(INJECTION_TITLES[injection], fontsize=13, fontweight="bold")
        ax_sig.set_xlabel("Normalized window time", fontsize=10.5, fontweight="bold")
        ax_sig.set_ylabel("Injected amplitude", fontsize=10.5, fontweight="bold")
        ax_sig.grid(True, color="#D1D5DB", alpha=0.45)

        ax_box = axes[row, 1]
        arrays = block_response_arrays(win, injection)
        arrays_log = [signed_log(a) for a in arrays]
        bp = ax_box.boxplot(
            arrays_log,
            positions=x_pos,
            widths=0.58,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="#111827", linewidth=1.5),
            boxprops=dict(linewidth=1.1, color="#111827"),
            whiskerprops=dict(linewidth=1.0, color="#111827"),
            capprops=dict(linewidth=1.0, color="#111827"),
        )
        for patch, color in zip(bp["boxes"], BLOCK_COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.68)
        for target_idx in TARGET_BLOCKS[injection]:
            ax_box.axvspan(target_idx + 0.55, target_idx + 1.45, color="#DCFCE7", alpha=0.48, zorder=-1)
        medians = np.asarray([np.median(a) for a in arrays])
        best_idx = int(np.argmax(medians))
        ax_box.scatter(
            [best_idx + 1],
            [np.median(arrays_log[best_idx])],
            marker="*",
            s=220,
            color="#111827",
            edgecolor="white",
            linewidth=0.8,
            zorder=4,
        )
        ax_box.text(
            0.02,
            0.95,
            f"largest median response: {BLOCKS[best_idx][1]} ({BLOCKS[best_idx][2]})",
            transform=ax_box.transAxes,
            ha="left",
            va="top",
            fontsize=9.4,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
        )
        ax_box.set_xticks(x_pos)
        ax_box.set_xticklabels([f"{name}\n{scale}" for _, name, scale in BLOCKS], fontsize=9.2, fontweight="bold")
        ax_box.set_ylabel("Block Δ code length\nsigned log scale", fontsize=10.5, fontweight="bold")
        ax_box.set_title("How much each block code length increases", fontsize=12, fontweight="bold")
        ax_box.grid(axis="y", color="#D1D5DB", alpha=0.5)

        ax_dom = axes[row, 2]
        pct = dominant_percentages(win, injection)
        bars = ax_dom.barh(x_pos, pct, color=BLOCK_COLORS, edgecolor="#111827", linewidth=0.7)
        for target_idx in TARGET_BLOCKS[injection]:
            bars[target_idx].set_edgecolor("#16A34A")
            bars[target_idx].set_linewidth(2.2)
        best_dom = int(np.argmax(pct))
        ax_dom.scatter(
            [pct[best_dom] + 2.0],
            [best_dom + 1],
            marker="*",
            s=150,
            color="#111827",
            zorder=5,
        )
        for yi, value in zip(x_pos, pct):
            ax_dom.text(
                min(value + 1.5, 97.0),
                yi,
                f"{value:.1f}%",
                va="center",
                ha="left",
                fontsize=9.2,
                fontweight="bold",
            )
        ax_dom.set_xlim(0, 100)
        ax_dom.set_yticks(x_pos)
        ax_dom.set_yticklabels([f"{name}\n{scale}" for _, name, scale in BLOCKS], fontsize=9.2, fontweight="bold")
        ax_dom.set_xlabel("Dominant-response windows (%)", fontsize=10.5, fontweight="bold")
        ax_dom.set_title("Which block is most often dominant", fontsize=12, fontweight="bold")
        ax_dom.grid(axis="x", color="#D1D5DB", alpha=0.5)

        for ax in (ax_sig, ax_box, ax_dom):
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(1.2)
                spine.set_color("#111827")
            for tick in ax.get_xticklabels() + ax.get_yticklabels():
                tick.set_fontweight("bold")

    out = OUT / "injected_signal_to_block_response.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def draw_dataset_dominance_table() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    setup_style()
    dom = pd.read_csv(ROOT / "injected_dominant_scale_summary.csv")
    datasets = list(dom["dataset"].drop_duplicates())
    rows = []
    labels = []
    for dataset in datasets:
        for injection in INJECTION_ORDER:
            r = dom[(dom["dataset"] == dataset) & (dom["injection"] == injection)].iloc[0]
            rows.append(
                [
                    r["short_dominance_ratio"] * 100.0,
                    r["middle-short_dominance_ratio"] * 100.0,
                    r["middle-long_dominance_ratio"] * 100.0,
                    r["long_dominance_ratio"] * 100.0,
                ]
            )
            labels.append(f"{dataset}\n{INJECTION_TITLES[injection].replace(' anomaly', '')}")
    arr = np.asarray(rows)

    fig, ax = plt.subplots(figsize=(8.6, 7.2), constrained_layout=True)
    im = ax.imshow(arr, aspect="auto", cmap="YlOrRd", vmin=0, vmax=100)
    ax.set_title("Dataset-specific Dominant Block Ratio After Injection", fontsize=14, fontweight="bold")
    ax.set_xticks(np.arange(len(BLOCKS)))
    ax.set_xticklabels([f"{name}\n{scale}" for _, name, scale in BLOCKS], fontsize=10, fontweight="bold")
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=8.8, fontweight="bold")
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            color = "white" if arr[i, j] > 58 else "#111827"
            ax.text(j, i, f"{arr[i, j]:.0f}%", ha="center", va="center", fontsize=9, fontweight="bold", color=color)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.2)
        spine.set_color("#111827")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.015)
    cbar.set_label("Dominant-response windows (%)", fontsize=10.5, fontweight="bold")
    for tick in cbar.ax.get_yticklabels():
        tick.set_fontweight("bold")

    out = OUT / "injected_dataset_specific_dominant_block_ratio.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def draw_simple_signal_dominance() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    setup_style()
    win = pd.read_csv(ROOT / "injected_window_scale_response.csv")
    patterns = injected_patterns()

    fig, axes = plt.subplots(
        nrows=2,
        ncols=3,
        figsize=(13.2, 5.9),
        constrained_layout=True,
        gridspec_kw={"height_ratios": [1.0, 1.25]},
    )
    fig.suptitle(
        "Injected Time-scale Patterns and Most Frequent Dominant Glow Block",
        fontsize=15,
        fontweight="bold",
    )

    t = np.linspace(0.0, 1.0, len(next(iter(patterns.values()))))
    for col, injection in enumerate(INJECTION_ORDER):
        ax = axes[0, col]
        pattern = patterns[injection]
        ax.plot(t, pattern, color="#111827", linewidth=2.2)
        ax.axhline(0, color="#64748B", linestyle="--", linewidth=1.0)
        if injection == "short_pulse":
            ax.axvspan(0.49, 0.51, color="#FDE68A", alpha=0.75, zorder=-1)
        elif injection == "slow_drift":
            ax.axvspan(0.24, 0.76, color="#FDE68A", alpha=0.45, zorder=-1)
        else:
            ax.axvspan(0.0, 1.0, color="#FDE68A", alpha=0.28, zorder=-1)
        ax.set_title(INJECTION_TITLES[injection], fontsize=12.5, fontweight="bold")
        ax.set_xlabel("Normalized window time", fontsize=9.6, fontweight="bold")
        if col == 0:
            ax.set_ylabel("Injected amplitude", fontsize=9.6, fontweight="bold")
        ax.text(
            0.04,
            0.90,
            INJECTION_NOTES[injection].replace("\n", ", "),
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
        )
        ax.grid(True, color="#D1D5DB", alpha=0.45)

        axb = axes[1, col]
        pct = dominant_percentages(win, injection)
        y = np.arange(len(BLOCKS))
        bars = axb.barh(y, pct, color=BLOCK_COLORS, edgecolor="#111827", linewidth=0.8)
        for idx in TARGET_BLOCKS[injection]:
            bars[idx].set_edgecolor("#16A34A")
            bars[idx].set_linewidth(2.5)
        best = int(np.argmax(pct))
        axb.scatter([pct[best] + 2.0], [best], marker="*", s=190, color="#111827", zorder=5)
        axb.text(
            0.02,
            0.96,
            f"Observed most frequent: {BLOCKS[best][1]} ({BLOCKS[best][2]})",
            transform=axb.transAxes,
            va="top",
            ha="left",
            fontsize=8.6,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
        )
        for yi, value in zip(y, pct):
            axb.text(min(value + 1.5, 94), yi, f"{value:.1f}%", va="center", fontsize=8.6, fontweight="bold")
        axb.set_xlim(0, 100)
        axb.set_yticks(y)
        axb.set_yticklabels([f"{name}\n{scale}" for _, name, scale in BLOCKS], fontsize=8.4, fontweight="bold")
        axb.set_xlabel("Dominant-response windows (%)", fontsize=9.6, fontweight="bold")
        if col == 0:
            axb.set_ylabel("Glow block / scale", fontsize=9.6, fontweight="bold")
        axb.grid(axis="x", color="#D1D5DB", alpha=0.5)

        for axis in (ax, axb):
            for spine in axis.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(1.1)
                spine.set_color("#111827")
            for tick in axis.get_xticklabels() + axis.get_yticklabels():
                tick.set_fontweight("bold")

    handles = [
        mpl.patches.Patch(facecolor=BLOCK_COLORS[i], edgecolor="#111827", label=f"{name} {scale}")
        for i, (_, name, scale) in enumerate(BLOCKS)
    ]
    handles.append(mpl.patches.Patch(facecolor="white", edgecolor="#16A34A", linewidth=2.2, label="expected scale"))
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, -0.035),
        frameon=True,
        prop={"weight": "bold", "size": 8.1},
    )
    out = OUT / "injected_signal_and_dominant_block_simple.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    paths = [draw_simple_signal_dominance(), draw_signal_to_response(), draw_dataset_dominance_table()]
    print("Generated figures:")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
