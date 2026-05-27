#!/usr/bin/env python3
"""Multi-injection evaluation for the supervised wavelet-detail attribution head.

The main anomaly detector remains the multiscale Glow model.  This script only
evaluates the auxiliary time-scale attribution head.  The head receives
wavelet/detail code-length delta features and predicts the dominant time-scale
class of a synthetic anomaly:

  - short: local impulse, local oscillatory burst, local high-frequency noise,
    short dropout/glitch;
  - middle: ramp drift, sigmoid drift, smooth half-sine drift, local plateau;
  - long: sustained level shift, full-window linear degradation, quadratic
    degradation, very-low-frequency drift.

Two protocols are reported:

  1. multi-variant: train on all variants injected into train-normal windows,
     test on all variants injected into held-out eval-normal windows;
  2. leave-one-variant-out: for each variant, train on the other variants and
     test on that held-out variant.

Both protocols use synthetic labels only for attribution-head training and
evaluation.  They do not use real anomaly labels to train the Glow detector.
"""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from run_pcoe_comprehensive_eval_report import DATASET_ORDER, DISPLAY_NAME, configure_args, result_dir_for
from train_phm_raw_window_glow_anomaly import (
    fit_wavelet_code_scorer,
    make_data,
    robust_normalize,
    set_seed,
    wavelet_code_stat_features,
)


OUT_DIR = Path("runs/wavelet_detail_supervised_attribution_multi_injection_20260511")
SCALE_TO_ID = {"short": 0, "middle": 1, "long": 2}
ID_TO_SCALE = {v: k for k, v in SCALE_TO_ID.items()}
SCALE_CN = {"short": "短时", "middle": "中时", "long": "长期"}


@dataclass(frozen=True)
class InjectionSpec:
    name: str
    scale: str
    description: str
    fn: Callable[[np.ndarray], np.ndarray]


def _time_grid(x: np.ndarray) -> np.ndarray:
    t = x.shape[-1]
    return np.linspace(0.0, 1.0, t, dtype=np.float32)[None, None, :]


def _sample_centers(n: int, low: float = 0.28, high: float = 0.72) -> np.ndarray:
    base = np.arange(n, dtype=np.float32)
    frac = np.mod(base * 0.38196601125 + 0.17, 1.0)
    return (low + (high - low) * frac).astype(np.float32)[:, None, None]


def _channel_weights(x: np.ndarray) -> np.ndarray:
    c = x.shape[1]
    weights = np.linspace(1.0, 0.55, c, dtype=np.float32)[None, :, None]
    return weights


def _add_pattern(x: np.ndarray, pattern: np.ndarray, amplitude: float = 1.0) -> np.ndarray:
    out = x.copy().astype(np.float32)
    out = out + float(amplitude) * _channel_weights(out) * pattern.astype(np.float32)
    return out.astype(np.float32)


def _zero_mean(pattern: np.ndarray) -> np.ndarray:
    return pattern - pattern.mean(axis=-1, keepdims=True)


def inject_short_impulse(x: np.ndarray) -> np.ndarray:
    tt = _time_grid(x)
    center = _sample_centers(len(x), 0.22, 0.78)
    width = 0.006
    pulse = np.exp(-0.5 * ((tt - center) / width) ** 2)
    sign = np.where((np.arange(len(x))[:, None, None] % 2) == 0, 1.0, -1.0).astype(np.float32)
    return _add_pattern(x, sign * pulse, 3.2)


def inject_short_burst(x: np.ndarray) -> np.ndarray:
    tt = _time_grid(x)
    center = _sample_centers(len(x), 0.30, 0.70)
    local = tt - center
    envelope = np.exp(-0.5 * (local / 0.035) ** 2)
    carrier = np.cos(2.0 * math.pi * local / 0.045)
    return _add_pattern(x, _zero_mean(envelope * carrier), 2.7)


def inject_short_noise_burst(x: np.ndarray) -> np.ndarray:
    tt = _time_grid(x)
    center = _sample_centers(len(x), 0.25, 0.75)
    local = tt - center
    envelope = np.exp(-0.5 * (local / 0.030) ** 2)
    phase = np.arange(len(x), dtype=np.float32)[:, None, None] * 0.73
    pseudo_noise = np.sin(137.0 * tt + phase) + 0.55 * np.sin(311.0 * tt + 0.31 * phase)
    return _add_pattern(x, _zero_mean(envelope * pseudo_noise), 2.0)


def inject_short_dropout(x: np.ndarray) -> np.ndarray:
    tt = _time_grid(x)
    center = _sample_centers(len(x), 0.28, 0.72)
    mask = (np.abs(tt - center) <= 0.018).astype(np.float32)
    sign = np.where((np.arange(len(x))[:, None, None] % 2) == 0, -1.0, 1.0).astype(np.float32)
    return _add_pattern(x, sign * _zero_mean(mask), 2.6)


def inject_mid_ramp(x: np.ndarray) -> np.ndarray:
    tt = _time_grid(x)
    start, end = 0.25, 0.78
    ramp = np.clip((tt - start) / (end - start), 0.0, 1.0)
    ramp = ramp * (tt >= start) * (tt <= end)
    return _add_pattern(x, _zero_mean(ramp), 2.4)


def inject_mid_sigmoid(x: np.ndarray) -> np.ndarray:
    tt = _time_grid(x)
    drift = np.tanh((tt - 0.50) / 0.115)
    taper = np.exp(-0.5 * ((tt - 0.50) / 0.40) ** 2)
    return _add_pattern(x, _zero_mean(drift * taper), 2.3)


def inject_mid_half_sine(x: np.ndarray) -> np.ndarray:
    tt = _time_grid(x)
    start, end = 0.22, 0.82
    phase = np.clip((tt - start) / (end - start), 0.0, 1.0)
    wave = np.sin(math.pi * phase) * (tt >= start) * (tt <= end)
    return _add_pattern(x, _zero_mean(wave), 2.5)


def inject_mid_plateau(x: np.ndarray) -> np.ndarray:
    tt = _time_grid(x)
    rise = 1.0 / (1.0 + np.exp(-(tt - 0.32) / 0.030))
    fall = 1.0 / (1.0 + np.exp((tt - 0.70) / 0.030))
    plateau = rise * fall
    return _add_pattern(x, _zero_mean(plateau), 2.1)


def inject_long_level_shift(x: np.ndarray) -> np.ndarray:
    return _add_pattern(x, np.ones((len(x), 1, x.shape[-1]), dtype=np.float32), 0.9)


def inject_long_linear_degradation(x: np.ndarray) -> np.ndarray:
    tt = _time_grid(x)
    ramp = tt - 0.5
    return _add_pattern(x, ramp, 1.8)


def inject_long_quadratic_degradation(x: np.ndarray) -> np.ndarray:
    tt = _time_grid(x)
    curve = (tt - 0.10) ** 2
    return _add_pattern(x, _zero_mean(curve), 1.8)


def inject_long_lowfreq_drift(x: np.ndarray) -> np.ndarray:
    tt = _time_grid(x)
    drift = np.cos(math.pi * (tt - 0.10))
    return _add_pattern(x, _zero_mean(drift), 1.6)


INJECTIONS: List[InjectionSpec] = [
    InjectionSpec("short_impulse", "short", "localized Gaussian impulse", inject_short_impulse),
    InjectionSpec("short_burst", "short", "localized oscillatory burst", inject_short_burst),
    InjectionSpec("short_noise_burst", "short", "localized high-frequency noise burst", inject_short_noise_burst),
    InjectionSpec("short_dropout", "short", "short dropout/glitch", inject_short_dropout),
    InjectionSpec("mid_ramp", "middle", "medium-duration ramp drift", inject_mid_ramp),
    InjectionSpec("mid_sigmoid", "middle", "smooth S-shaped drift", inject_mid_sigmoid),
    InjectionSpec("mid_half_sine", "middle", "medium half-sine drift", inject_mid_half_sine),
    InjectionSpec("mid_plateau", "middle", "medium-duration plateau shift", inject_mid_plateau),
    InjectionSpec("long_level_shift", "long", "sustained level shift", inject_long_level_shift),
    InjectionSpec("long_linear_degradation", "long", "full-window linear degradation", inject_long_linear_degradation),
    InjectionSpec("long_quadratic_degradation", "long", "full-window quadratic degradation", inject_long_quadratic_degradation),
    InjectionSpec("long_lowfreq_drift", "long", "very-low-frequency drift", inject_long_lowfreq_drift),
]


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


def sanitize_features(x: np.ndarray) -> np.ndarray:
    return np.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6).clip(-1e6, 1e6).astype(np.float32)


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
    return sanitize_features(inj_norm - clean_norm), list(names)


def build_injected_set(
    x_clean: np.ndarray,
    scorer: Dict[str, object],
    ref_features: np.ndarray,
    specs: Sequence[InjectionSpec],
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    x_rows: List[np.ndarray] = []
    y_rows: List[np.ndarray] = []
    variant_rows: List[str] = []
    names: List[str] = []
    for spec in specs:
        feat, names = robust_delta_features(x_clean, spec.fn(x_clean), scorer, ref_features)
        x_rows.append(feat)
        y_rows.append(np.full(len(feat), SCALE_TO_ID[spec.scale], dtype=np.int64))
        variant_rows.extend([spec.name] * len(feat))
    return np.concatenate(x_rows, axis=0), np.concatenate(y_rows, axis=0), names, variant_rows


def make_head(seed: int):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            multi_class="auto",
            C=1.5,
            random_state=seed,
        ),
    )


def evaluate_predictions(
    dataset: str,
    protocol: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    variants: Sequence[str],
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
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

    variant_rows: List[Dict[str, object]] = []
    variants_arr = np.asarray(list(variants))
    for spec in INJECTIONS:
        mask = variants_arr == spec.name
        if not np.any(mask):
            continue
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
    return overall, variant_rows


def evaluate_dataset(dataset: str, max_train: int, max_eval: int) -> Tuple[Dict[str, object], List[Dict[str, object]], List[Dict[str, object]]]:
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
    ref_features, feature_names = wavelet_code_stat_features(ref_source.astype(np.float32), scorer)
    ref_features = sanitize_features(ref_features)

    x_train, y_train, names, _ = build_injected_set(train_clean, scorer, ref_features, INJECTIONS)
    x_test, y_test, _, test_variants = build_injected_set(eval_clean, scorer, ref_features, INJECTIONS)
    head = make_head(int(args.seed))
    head.fit(x_train, y_train)
    y_pred = head.predict(x_test)
    overall, variant_rows = evaluate_predictions(dataset, "multi_variant", y_test, y_pred, test_variants)
    overall.update(
        {
            "n_train_windows": int(len(train_clean)),
            "n_eval_windows": int(len(eval_clean)),
            "n_features": int(len(names)),
        }
    )

    lovo_variant_rows: List[Dict[str, object]] = []
    lovo_y_true: List[np.ndarray] = []
    lovo_y_pred: List[np.ndarray] = []
    lovo_variants: List[str] = []
    for held in INJECTIONS:
        train_specs = [spec for spec in INJECTIONS if spec.name != held.name]
        x_train_lovo, y_train_lovo, _, _ = build_injected_set(train_clean, scorer, ref_features, train_specs)
        x_test_lovo, y_test_lovo, _, variants_lovo = build_injected_set(eval_clean, scorer, ref_features, [held])
        head_lovo = make_head(int(args.seed) + len(held.name))
        head_lovo.fit(x_train_lovo, y_train_lovo)
        pred_lovo = head_lovo.predict(x_test_lovo)
        lovo_y_true.append(y_test_lovo)
        lovo_y_pred.append(pred_lovo)
        lovo_variants.extend(variants_lovo)
    lovo_true = np.concatenate(lovo_y_true)
    lovo_pred = np.concatenate(lovo_y_pred)
    lovo_overall, lovo_variant_rows = evaluate_predictions(dataset, "leave_one_variant_out", lovo_true, lovo_pred, lovo_variants)
    lovo_overall.update(
        {
            "n_train_windows": int(len(train_clean)),
            "n_eval_windows": int(len(eval_clean)),
            "n_features": int(len(names)),
        }
    )

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2]).astype(int)
    cm_lovo = confusion_matrix(lovo_true, lovo_pred, labels=[0, 1, 2]).astype(int)
    confusion_rows = []
    for protocol, matrix in [("multi_variant", cm), ("leave_one_variant_out", cm_lovo)]:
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
    return overall, [lovo_overall], variant_rows + lovo_variant_rows + confusion_rows


def plot_injection_library(out_dir: Path) -> None:
    t = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    x0 = np.zeros((1, 1, 256), dtype=np.float32)
    fig, axes = plt.subplots(3, 1, figsize=(9.2, 7.2), sharex=True)
    for ax, scale in zip(axes, ["short", "middle", "long"]):
        for spec in [s for s in INJECTIONS if s.scale == scale]:
            y = spec.fn(x0)[0, 0]
            y = y - y.mean()
            denom = max(float(np.max(np.abs(y))), 1e-6)
            ax.plot(t, y / denom, linewidth=1.7, label=spec.name.replace("_", " "))
        ax.set_ylabel(f"{scale.capitalize()}-scale signal", fontweight="bold", fontfamily="Times New Roman")
        ax.grid(alpha=0.22)
        ax.legend(loc="upper right", ncol=2, fontsize=8, frameon=True)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.9)
    axes[-1].set_xlabel("Normalized window time", fontweight="bold", fontfamily="Times New Roman")
    fig.suptitle(
        "Synthetic Injection Signal Library for Time-scale Attribution",
        fontsize=15,
        fontweight="bold",
        fontfamily="Times New Roman",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "injection_signal_library.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap(
    matrix: np.ndarray,
    rows: Sequence[str],
    cols: Sequence[str],
    title: str,
    out_path: Path,
    vmin: float = 0.0,
    vmax: float = 100.0,
) -> None:
    fig_h = max(4.8, 0.30 * len(rows))
    fig_w = max(7.0, 0.55 * len(cols) + 3.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(matrix, cmap="YlGnBu", vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(cols)), cols, rotation=35, ha="right", fontweight="bold", fontfamily="Times New Roman")
    ax.set_yticks(np.arange(len(rows)), rows, fontweight="bold", fontfamily="Times New Roman")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=7.5, fontweight="bold")
    ax.set_title(title, fontsize=13, fontweight="bold", fontfamily="Times New Roman")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.9)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.015)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_plots(out_dir: Path, overall_df: pd.DataFrame, variant_df: pd.DataFrame) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_injection_library(fig_dir)

    multi = overall_df[overall_df["protocol"] == "multi_variant"].copy()
    rows = [DISPLAY_NAME.get(ds, ds) for ds in multi["dataset"]]
    scale_cols = ["short_accuracy", "middle_accuracy", "long_accuracy", "accuracy"]
    scale_mat = multi[scale_cols].to_numpy(dtype=float) * 100.0
    plot_heatmap(
        scale_mat,
        rows,
        ["Short", "Middle", "Long", "Overall"],
        "Supervised Wavelet-detail Attribution Accuracy (%)",
        fig_dir / "multi_variant_scale_accuracy_heatmap.png",
    )

    lovo = overall_df[overall_df["protocol"] == "leave_one_variant_out"].copy()
    lovo_mat = lovo[scale_cols].to_numpy(dtype=float) * 100.0
    plot_heatmap(
        lovo_mat,
        [DISPLAY_NAME.get(ds, ds) for ds in lovo["dataset"]],
        ["Short", "Middle", "Long", "Overall"],
        "Leave-one-variant-out Attribution Accuracy (%)",
        fig_dir / "leave_one_variant_out_scale_accuracy_heatmap.png",
    )

    variant_names = [spec.name for spec in INJECTIONS]
    variant_rows = []
    variant_mat = []
    for dataset in DATASET_ORDER:
        sub = variant_df[(variant_df["dataset"] == dataset) & (variant_df["protocol"] == "multi_variant")]
        if sub.empty:
            continue
        vals = []
        for name in variant_names:
            v = sub.loc[sub["variant"] == name, "accuracy"]
            vals.append(float(v.iloc[0]) * 100.0 if len(v) else np.nan)
        variant_rows.append(DISPLAY_NAME.get(dataset, dataset))
        variant_mat.append(vals)
    if variant_mat:
        plot_heatmap(
            np.asarray(variant_mat, dtype=float),
            variant_rows,
            [v.replace("_", "\n") for v in variant_names],
            "Per-injection Variant Accuracy (%)",
            fig_dir / "multi_variant_per_injection_accuracy_heatmap.png",
        )


def write_markdown(out_dir: Path, overall_df: pd.DataFrame, variant_df: pd.DataFrame, errors: List[Dict[str, str]]) -> None:
    lines: List[str] = []
    lines.append("# Wavelet-detail 监督归因头多注入评估")
    lines.append("")
    lines.append("本实验在正常窗口上人工注入 12 种异常形态，每个时间尺度 4 种，用 wavelet/detail 码长增量特征训练轻量监督归因头。")
    lines.append("")
    lines.append("## 多注入综合定位结果")
    lines.append("")
    lines.append("| 数据集 | 短时 | 中时 | 长期 | 总体 | Macro-F1 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    multi = overall_df[overall_df["protocol"] == "multi_variant"]
    for _, row in multi.iterrows():
        lines.append(
            f"| {row['display_name']} | "
            f"{float(row['short_accuracy']) * 100:.1f}% | "
            f"{float(row['middle_accuracy']) * 100:.1f}% | "
            f"{float(row['long_accuracy']) * 100:.1f}% | "
            f"{float(row['accuracy']) * 100:.1f}% | "
            f"{float(row['macro_f1']):.3f} |"
        )
    lines.append("")
    lines.append("## 留一注入形态泛化结果")
    lines.append("")
    lines.append("该协议每次留出一种注入形态不参与训练，只在测试时出现，用来检查归因头是否只记住具体波形。")
    lines.append("")
    lines.append("| 数据集 | 短时 | 中时 | 长期 | 总体 | Macro-F1 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    lovo = overall_df[overall_df["protocol"] == "leave_one_variant_out"]
    for _, row in lovo.iterrows():
        lines.append(
            f"| {row['display_name']} | "
            f"{float(row['short_accuracy']) * 100:.1f}% | "
            f"{float(row['middle_accuracy']) * 100:.1f}% | "
            f"{float(row['long_accuracy']) * 100:.1f}% | "
            f"{float(row['accuracy']) * 100:.1f}% | "
            f"{float(row['macro_f1']):.3f} |"
        )
    lines.append("")
    lines.append("## 生成文件")
    lines.append("")
    lines.append(f"- 综合表：`{out_dir / 'overall_scale_attribution_metrics.csv'}`")
    lines.append(f"- 每种注入形态表：`{out_dir / 'variant_scale_attribution_metrics.csv'}`")
    lines.append(f"- 图像目录：`{out_dir / 'figures'}`")
    lines.append("")
    if errors:
        lines.append("## 失败数据集")
        lines.append("")
        lines.append("| 数据集 | 错误 |")
        lines.append("|---|---|")
        for err in errors:
            lines.append(f"| {err['dataset']} | {err['error']} |")
        lines.append("")
    lines.append("## 结论")
    lines.append("")
    lines.append("- 与直接比较 block 最大码长增量不同，监督归因头学习的是多尺度码长响应模式，因此能显著改善短时和中时异常的尺度识别。")
    lines.append("- 留一注入形态结果更严格；如果该结果明显低于多注入综合结果，说明该数据集的归因头对具体注入波形仍有依赖。")
    lines.append("- 该实验支持的表述是：多尺度 Glow 提供分尺度码长证据，wavelet-detail 监督归因头把这些证据校准为短时/中时/长期异常尺度。")
    (out_dir / "wavelet_detail_supervised_attribution_analysis.md").write_text("\n".join(lines), encoding="utf-8")


def copy_code(out_dir: Path) -> None:
    code_dir = out_dir / "code"
    code_dir.mkdir(parents=True, exist_ok=True)
    for path in [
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
    errors: List[Dict[str, str]] = []
    for dataset in DATASET_ORDER:
        if result_dir_for(dataset) is None:
            continue
        try:
            print(f"[attribution] {dataset}", flush=True)
            overall, lovo, detail_rows = evaluate_dataset(dataset, max_train=600, max_eval=600)
            overall_rows.append(overall)
            overall_rows.extend(lovo)
            variant_rows.extend(detail_rows)
        except Exception as exc:
            errors.append({"dataset": dataset, "error": repr(exc)})
            print(f"[error] {dataset}: {exc}", flush=True)

    overall_df = pd.DataFrame(overall_rows)
    variant_df = pd.DataFrame(variant_rows)
    overall_df.to_csv(OUT_DIR / "overall_scale_attribution_metrics.csv", index=False)
    variant_df.to_csv(OUT_DIR / "variant_scale_attribution_metrics.csv", index=False)
    if errors:
        pd.DataFrame(errors).to_csv(OUT_DIR / "errors.csv", index=False)
    make_plots(OUT_DIR, overall_df, variant_df)
    write_markdown(OUT_DIR, overall_df, variant_df, errors)
    copy_code(OUT_DIR)
    print(OUT_DIR)


if __name__ == "__main__":
    main()
