#!/usr/bin/env python3
"""Draw a publication-style framework diagram for multiscale conditional Glow.

The figure intentionally keeps the wording compact.  Details that are easy to
explain in the caption are encoded visually: repeated Glow blocks, scale
separation, condition injection, exact likelihood, and two monitoring heads.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


OUT_DIR = Path("runs/phm_state_monitoring_final_optimized/algorithm_figures")
BASE_NAME = "multiscale_conditional_glow_framework"

plt.rcParams.update(
    {
        "font.family": "Liberation Serif",
        "mathtext.fontset": "dejavuserif",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


INK = "#111827"
MUTED = "#64748b"
GRID = "#e2e8f0"
PANEL = "#f8fafc"
BLUE = "#2563eb"
BLUE_L = "#eff6ff"
TEAL = "#0f766e"
TEAL_L = "#ecfdf5"
ORANGE = "#ea580c"
ORANGE_L = "#fff7ed"
PURPLE = "#6d28d9"
PURPLE_L = "#f5f3ff"
ROSE = "#e11d48"
ROSE_L = "#fff1f2"
AMBER = "#d97706"
AMBER_L = "#fffbeb"


def rounded_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str = "",
    *,
    fc: str = "white",
    ec: str = INK,
    lw: float = 1.2,
    radius: float = 0.012,
    fs: float = 10.0,
    weight: str = "normal",
    color: str = INK,
    ha: str = "center",
    va: str = "center",
    z: int = 2,
    linespacing: float = 1.15,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.010,rounding_size={radius}",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
        zorder=z,
    )
    ax.add_patch(patch)
    if text:
        tx = x + w / 2 if ha == "center" else x + 0.018
        ax.text(
            tx,
            y + h / 2,
            text,
            ha=ha,
            va=va,
            fontsize=fs,
            fontweight=weight,
            color=color,
            linespacing=linespacing,
            zorder=z + 1,
        )
    return patch


def arrow(
    ax,
    p0,
    p1,
    *,
    color: str = INK,
    lw: float = 1.45,
    ms: float = 11.0,
    rad: float = 0.0,
    style: str = "-|>",
    alpha: float = 1.0,
    z: int = 5,
    ls: str = "-",
):
    patch = FancyArrowPatch(
        p0,
        p1,
        arrowstyle=style,
        mutation_scale=ms,
        linewidth=lw,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=2,
        shrinkB=2,
        alpha=alpha,
        linestyle=ls,
        zorder=z,
    )
    ax.add_patch(patch)
    return patch


def panel_title(ax, x, y, letter, title):
    circ = Circle((x, y), 0.017, facecolor=INK, edgecolor=INK, zorder=5)
    ax.add_patch(circ)
    ax.text(x, y - 0.0005, letter, ha="center", va="center", color="white", fontsize=10.5, fontweight="bold", zorder=6)
    ax.text(x + 0.025, y, title, ha="left", va="center", color=INK, fontsize=13.5, fontweight="bold", zorder=6)


def draw_window(ax, x, y, w, h, *, color, label, sublabel):
    rounded_box(ax, x, y, w, h, fc="white", ec=color, lw=1.65, radius=0.014)
    ax.text(x + 0.018, y + h - 0.016, label, ha="left", va="top", fontsize=10.2, fontweight="bold", color=INK, zorder=4)
    ax.text(x + 0.018, y + h - 0.040, sublabel, ha="left", va="top", fontsize=8.0, color=MUTED, zorder=4)
    xs = np.linspace(x + 0.022, x + w - 0.020, 80)
    baseline = y + 0.017
    rng = np.random.default_rng(7)
    for i, amp in enumerate([0.006, 0.008, 0.006]):
        yy = baseline + i * 0.013 + amp * np.sin(np.linspace(0, 2.2 * np.pi + i, xs.size))
        yy += rng.normal(0.0, 0.0012, xs.size)
        ax.plot(xs, yy, color=color, lw=1.25, alpha=0.92, zorder=4)
    ax.add_patch(Rectangle((x + 0.022, y + 0.010), w - 0.042, 0.048, fill=False, edgecolor=GRID, linewidth=0.75, zorder=3))


def draw_block(ax, x, y, w, h, *, name, scale):
    rounded_box(ax, x, y, w, h, fc=ORANGE_L, ec=ORANGE, lw=1.55, radius=0.012)
    ax.text(x + 0.018, y + h - 0.018, name, ha="left", va="top", fontsize=11.2, fontweight="bold", color=INK, zorder=4)
    ax.text(x + 0.018, y + h - 0.043, scale, ha="left", va="top", fontsize=8.8, color=MUTED, zorder=4)

    chip_y = y + 0.019
    chip_h = 0.026
    chips = [
        ("Squeeze", x + 0.018, 0.065),
        ("Flow x K", x + 0.090, 0.070),
        ("Prior", x + 0.168, 0.048),
    ]
    for text, cx, cw in chips:
        rounded_box(ax, cx, chip_y, cw, chip_h, text, fc="white", ec="#fdba74", lw=0.9, radius=0.007, fs=7.8, weight="bold", color=INK, z=4)


def draw_latent(ax, x, y, text, subtitle):
    rounded_box(ax, x, y, 0.066, 0.052, text, fc=PURPLE_L, ec=PURPLE, lw=1.45, radius=0.014, fs=14.0, weight="bold")
    ax.text(x + 0.033, y - 0.014, subtitle, ha="center", va="top", fontsize=7.8, color=MUTED, zorder=5)


def draw_badge(ax, x, y, w, text, color):
    rounded_box(ax, x, y, w, 0.040, text, fc="white", ec=color, lw=1.0, radius=0.016, fs=8.8, weight="bold", color=INK)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13.6, 7.2))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.955,
        "Multi-time-scale Conditional Normalizing Flow for PHM State Monitoring",
        ha="center",
        va="center",
        fontsize=15.4,
        fontweight="bold",
        color=INK,
    )

    # Main panel containers.
    rounded_box(ax, 0.035, 0.135, 0.205, 0.735, fc=PANEL, ec="#cbd5e1", lw=1.1, radius=0.016)
    rounded_box(ax, 0.270, 0.135, 0.450, 0.735, fc="#ffffff", ec="#cbd5e1", lw=1.1, radius=0.016)
    rounded_box(ax, 0.750, 0.135, 0.215, 0.735, fc="#ffffff", ec="#cbd5e1", lw=1.1, radius=0.016)

    panel_title(ax, 0.060, 0.850, "A", "Windowed inputs")
    panel_title(ax, 0.295, 0.850, "B", "Invertible multiscale Glow backbone")
    panel_title(ax, 0.775, 0.850, "C", "Monitoring heads")

    # Inputs.
    draw_window(ax, 0.065, 0.680, 0.145, 0.112, color=BLUE, label="Sensor window", sublabel=r"$X\in\mathbb{R}^{C_x\times T}$")
    draw_window(ax, 0.065, 0.520, 0.145, 0.112, color=TEAL, label="Condition window", sublabel=r"$Y\in\mathbb{R}^{C_y\times T}$")
    rounded_box(
        ax,
        0.070,
        0.355,
        0.135,
        0.075,
        "Sliding window\nnormalization",
        fc="white",
        ec="#64748b",
        lw=1.15,
        radius=0.012,
        fs=10.2,
        weight="bold",
    )
    rounded_box(
        ax,
        0.070,
        0.235,
        0.135,
        0.060,
        "Optional labels\nRUL / anomaly",
        fc="white",
        ec="#94a3b8",
        lw=1.0,
        radius=0.012,
        fs=9.0,
        color=MUTED,
    )
    arrow(ax, (0.137, 0.680), (0.137, 0.640), color=BLUE, lw=1.3, ms=10)
    arrow(ax, (0.137, 0.520), (0.137, 0.430), color=TEAL, lw=1.3, ms=10)

    # Glow blocks.
    block_x = 0.342
    block_w = 0.230
    block_h = 0.088
    block_ys = [0.705, 0.565, 0.425, 0.285]
    block_meta = [
        ("Block 1", "short-term dynamics", r"$z_1$", "short"),
        ("Block 2", "local degradation trend", r"$z_2$", "local"),
        ("Block 3", "medium-scale evolution", r"$z_3$", "medium"),
        (r"Block $L$", "top latent: long-scale health", r"$z_L$", "long"),
    ]
    for y, (name, scale, ztext, zsub) in zip(block_ys, block_meta):
        draw_block(ax, block_x, y, block_w, block_h, name=name, scale=scale)
        draw_latent(ax, 0.610, y + 0.018, ztext, zsub)
        arrow(ax, (block_x + block_w, y + block_h / 2), (0.610, y + 0.044), color=PURPLE, lw=1.35, ms=10)

    # Sensor stream through the invertible blocks.
    arrow(ax, (0.210, 0.735), (block_x, block_ys[0] + block_h / 2), color=BLUE, lw=1.65, ms=12, rad=-0.05)
    for i in range(len(block_ys) - 1):
        y0 = block_ys[i]
        y1 = block_ys[i + 1]
        arrow(ax, (block_x + block_w / 2, y0), (block_x + block_w / 2, y1 + block_h), color=INK, lw=1.25, ms=10)
        ax.text(block_x + block_w / 2 + 0.018, (y0 + y1 + block_h) / 2, r"$T\downarrow,\ C\uparrow$", fontsize=8.8, color=MUTED, ha="left", va="center")

    # Condition injection as a neat dashed spine.
    cond_x = 0.306
    ax.plot([cond_x, cond_x], [0.282, 0.755], color=TEAL, lw=1.3, ls=(0, (3, 3)), zorder=3)
    arrow(ax, (0.210, 0.575), (cond_x, 0.735), color=TEAL, lw=1.45, ms=11, rad=0.15)
    for y in block_ys:
        arrow(ax, (cond_x, y + block_h / 2), (block_x, y + block_h / 2), color=TEAL, lw=1.0, ms=8, ls=(0, (3, 3)))
    ax.text(cond_x - 0.012, 0.260, "condition", ha="center", va="top", fontsize=8.2, color=TEAL, rotation=90)

    # Multiscale and likelihood annotations.
    ax.text(0.696, 0.660, "time scale", ha="center", va="center", fontsize=8.6, color=MUTED)
    arrow(ax, (0.696, 0.625), (0.696, 0.345), color=MUTED, lw=1.1, ms=10)
    ax.text(0.703, 0.365, "longer", ha="left", va="center", fontsize=8.2, color=MUTED, rotation=90)

    rounded_box(
        ax,
        0.320,
        0.178,
        0.335,
        0.065,
        r"$\log p(X|Y)=\sum_l \log p(z_l|h_l,Y_l)+\sum_l\log|\det J_l|$",
        fc=PANEL,
        ec="#475569",
        lw=1.05,
        radius=0.012,
        fs=10.2,
        weight="bold",
    )
    ax.text(
        0.488,
        0.148,
        r"Flow step: ActNorm $\rightarrow$ invertible 1$\times$1 conv $\rightarrow$ condition-aware affine coupling",
        ha="center",
        va="center",
        fontsize=8.7,
        color=MUTED,
    )

    # Heads.
    # Multiscale latent set avoids crossed routing lines.
    rounded_box(
        ax,
        0.775,
        0.707,
        0.155,
        0.060,
        r"multiscale latent set $\{z_l\}$",
        fc=PURPLE_L,
        ec=PURPLE,
        lw=1.35,
        radius=0.014,
        fs=10.0,
        weight="bold",
    )

    rounded_box(
        ax,
        0.790,
        0.585,
        0.128,
        0.100,
        "RUL regression\n" + r"$g_{\phi}(\{z_l\})$",
        fc=ROSE_L,
        ec=ROSE,
        lw=1.55,
        radius=0.014,
        fs=11.0,
        weight="bold",
    )
    rounded_box(ax, 0.804, 0.500, 0.100, 0.052, r"$\widehat{RUL}$", fc="white", ec=ROSE, lw=1.25, radius=0.012, fs=14.0, weight="bold")
    ax.text(0.853, 0.468, r"$\mathcal{L}=\lambda_{nll}BPD+\lambda_{rul}MSE$", ha="center", va="center", fontsize=8.4, color=ROSE, fontweight="bold")

    rounded_box(
        ax,
        0.790,
        0.325,
        0.128,
        0.112,
        "Anomaly scoring\nNLL + latent NLL",
        fc=AMBER_L,
        ec=AMBER,
        lw=1.55,
        radius=0.014,
        fs=10.6,
        weight="bold",
    )
    rounded_box(ax, 0.804, 0.246, 0.100, 0.052, r"score $>\tau$", fc="white", ec="#94a3b8", lw=1.10, radius=0.012, fs=10.5, weight="bold")
    rounded_box(ax, 0.804, 0.172, 0.100, 0.048, "alarm\nF1 / AUC", fc="white", ec=AMBER, lw=1.10, radius=0.012, fs=9.2, weight="bold")

    # Latent-to-head routing.
    # Route all latent variables to one compact latent set, then split cleanly.
    bus_x = 0.695
    ax.plot([bus_x, bus_x], [0.345, 0.732], color=PURPLE, lw=1.8, zorder=4)
    for y in [v + 0.044 for v in block_ys]:
        arrow(ax, (0.676, y), (bus_x, y), color=PURPLE, lw=1.15, ms=8)
    arrow(ax, (bus_x, 0.732), (0.775, 0.737), color=PURPLE, lw=1.35, ms=10)
    # A small side manifold keeps task routing outside the boxes.
    hub_x = 0.765
    ax.plot([0.852, hub_x], [0.707, 0.707], color=PURPLE, lw=1.35, zorder=4)
    ax.plot([hub_x, hub_x], [0.370, 0.707], color=PURPLE, lw=1.35, zorder=4)
    arrow(ax, (hub_x, 0.635), (0.790, 0.635), color=PURPLE, lw=1.20, ms=9)
    arrow(ax, (hub_x, 0.382), (0.790, 0.382), color=PURPLE, lw=1.20, ms=9)
    arrow(ax, (0.854, 0.585), (0.854, 0.552), color=INK, lw=1.1, ms=9)
    arrow(ax, (0.854, 0.325), (0.854, 0.298), color=INK, lw=1.1, ms=9)
    arrow(ax, (0.854, 0.246), (0.854, 0.220), color=INK, lw=1.1, ms=9)

    # Key property badges.
    draw_badge(ax, 0.070, 0.074, 0.160, "lossless invertible mapping", BLUE)
    draw_badge(ax, 0.330, 0.074, 0.170, "exact likelihood / NLL score", TEAL)
    draw_badge(ax, 0.570, 0.074, 0.170, "scale-separated latent states", PURPLE)
    draw_badge(ax, 0.790, 0.074, 0.150, "RUL + anomaly", AMBER)

    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT_DIR / f"{BASE_NAME}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUT_DIR / f"{BASE_NAME}.png")


if __name__ == "__main__":
    main()
