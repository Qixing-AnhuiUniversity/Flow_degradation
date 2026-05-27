#!/usr/bin/env python3
"""Wavelet-detail supervised attribution with 48 training injections.

This script evaluates whether the wavelet/detail supervised attribution head can
generalize from a large synthetic training library to unseen anomaly waveforms.

Protocol:
  - train the attribution head with 48 synthetic injection variants
    (16 short-scale, 16 middle-scale, 16 long-scale);
  - evaluate on held-out normal windows injected with both
    (a) the seen 48 variants and
    (b) a separate unseen library of 18 variants.

The Glow detector itself is not retrained here. The script reuses the completed
raw-window Glow data adapters and wavelet code-length statistics, then trains
only the lightweight supervised attribution head.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from evaluate_wavelet_detail_supervised_attribution_multi_injection import (
    ID_TO_SCALE,
    SCALE_TO_ID,
    InjectionSpec,
    _add_pattern,
    _sample_centers,
    _time_grid,
    _zero_mean,
    build_injected_set,
    choose_clean_windows,
    plot_heatmap,
    robust_delta_features,
    sanitize_features,
)
from run_pcoe_comprehensive_eval_report import DATASET_ORDER, DISPLAY_NAME, configure_args, result_dir_for
from train_phm_raw_window_glow_anomaly import (
    fit_wavelet_code_scorer,
    make_data,
    set_seed,
    wavelet_code_stat_features,
)


OUT_DIR = Path("runs/wavelet_detail_supervised_attribution_48train_unseen_20260511")


def _clip_width(width: float) -> float:
    return max(0.002, min(0.48, float(width)))


def _window_mask(tt: np.ndarray, start: float, end: float, softness: float = 0.015) -> np.ndarray:
    start = float(start)
    end = float(end)
    softness = max(float(softness), 1e-4)
    rise = 1.0 / (1.0 + np.exp(-(tt - start) / softness))
    fall = 1.0 / (1.0 + np.exp((tt - end) / softness))
    return (rise * fall).astype(np.float32)


def make_short_gaussian(name: str, width: float, amp: float, low: float, high: float) -> InjectionSpec:
    width = _clip_width(width)

    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        center = _sample_centers(len(x), low, high)
        pulse = np.exp(-0.5 * ((tt - center) / width) ** 2)
        sign = np.where((np.arange(len(x))[:, None, None] % 2) == 0, 1.0, -1.0).astype(np.float32)
        return _add_pattern(x, sign * pulse, amp)

    return InjectionSpec(name, "short", f"Gaussian impulse width={width:.3f}", fn)


def make_short_biphasic(name: str, width: float, amp: float, low: float, high: float) -> InjectionSpec:
    width = _clip_width(width)

    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        center = _sample_centers(len(x), low, high)
        left = np.exp(-0.5 * ((tt - (center - 1.8 * width)) / width) ** 2)
        right = np.exp(-0.5 * ((tt - (center + 1.8 * width)) / width) ** 2)
        return _add_pattern(x, _zero_mean(left - right), amp)

    return InjectionSpec(name, "short", f"biphasic impulse width={width:.3f}", fn)


def make_short_osc_burst(name: str, sigma: float, period: float, amp: float, low: float, high: float) -> InjectionSpec:
    sigma = _clip_width(sigma)
    period = max(float(period), 0.006)

    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        center = _sample_centers(len(x), low, high)
        local = tt - center
        envelope = np.exp(-0.5 * (local / sigma) ** 2)
        carrier = np.cos(2.0 * math.pi * local / period)
        return _add_pattern(x, _zero_mean(envelope * carrier), amp)

    return InjectionSpec(name, "short", f"oscillatory burst sigma={sigma:.3f}", fn)


def make_short_dropout(name: str, half_width: float, amp: float, low: float, high: float) -> InjectionSpec:
    half_width = _clip_width(half_width)

    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        center = _sample_centers(len(x), low, high)
        mask = (np.abs(tt - center) <= half_width).astype(np.float32)
        sign = np.where((np.arange(len(x))[:, None, None] % 2) == 0, -1.0, 1.0).astype(np.float32)
        return _add_pattern(x, sign * _zero_mean(mask), amp)

    return InjectionSpec(name, "short", f"short dropout half_width={half_width:.3f}", fn)


def make_mid_ramp(name: str, start: float, end: float, amp: float) -> InjectionSpec:
    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        ramp = np.clip((tt - start) / max(end - start, 1e-3), 0.0, 1.0)
        ramp = ramp * (tt >= start) * (tt <= end)
        return _add_pattern(x, _zero_mean(ramp), amp)

    return InjectionSpec(name, "middle", f"medium ramp {start:.2f}-{end:.2f}", fn)


def make_mid_sigmoid(name: str, center: float, sharpness: float, amp: float) -> InjectionSpec:
    sharpness = max(float(sharpness), 0.02)

    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        drift = np.tanh((tt - center) / sharpness)
        taper = np.exp(-0.5 * ((tt - center) / 0.42) ** 2)
        return _add_pattern(x, _zero_mean(drift * taper), amp)

    return InjectionSpec(name, "middle", f"S-shaped drift sharpness={sharpness:.3f}", fn)


def make_mid_half_sine(name: str, start: float, end: float, amp: float) -> InjectionSpec:
    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        phase = np.clip((tt - start) / max(end - start, 1e-3), 0.0, 1.0)
        wave = np.sin(math.pi * phase) * (tt >= start) * (tt <= end)
        return _add_pattern(x, _zero_mean(wave), amp)

    return InjectionSpec(name, "middle", f"half-sine drift {start:.2f}-{end:.2f}", fn)


def make_mid_plateau(name: str, start: float, end: float, softness: float, amp: float) -> InjectionSpec:
    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        plateau = _window_mask(tt, start, end, softness)
        return _add_pattern(x, _zero_mean(plateau), amp)

    return InjectionSpec(name, "middle", f"medium plateau {start:.2f}-{end:.2f}", fn)


def make_long_level(name: str, amp: float) -> InjectionSpec:
    def fn(x: np.ndarray) -> np.ndarray:
        return _add_pattern(x, np.ones((len(x), 1, x.shape[-1]), dtype=np.float32), amp)

    return InjectionSpec(name, "long", f"full-window level shift amp={amp:.2f}", fn)


def make_long_linear(name: str, slope: float, curvature: float = 0.0) -> InjectionSpec:
    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        trend = slope * (tt - 0.5) + curvature * ((tt - 0.5) ** 2 - 1.0 / 12.0)
        return _add_pattern(x, trend, 1.0)

    return InjectionSpec(name, "long", f"full-window trend slope={slope:.2f}", fn)


def make_long_lowfreq(name: str, cycles: float, phase: float, amp: float) -> InjectionSpec:
    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        drift = np.sin(2.0 * math.pi * cycles * tt + phase)
        return _add_pattern(x, _zero_mean(drift), amp)

    return InjectionSpec(name, "long", f"low-frequency drift cycles={cycles:.2f}", fn)


def make_long_exp(name: str, tau: float, amp: float) -> InjectionSpec:
    tau = max(float(tau), 0.08)

    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        curve = 1.0 - np.exp(-tt / tau)
        return _add_pattern(x, _zero_mean(curve), amp)

    return InjectionSpec(name, "long", f"exponential degradation tau={tau:.2f}", fn)


def make_unseen_short_double_impulse() -> InjectionSpec:
    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        c1 = _sample_centers(len(x), 0.22, 0.36)
        c2 = c1 + 0.22
        pulse = np.exp(-0.5 * ((tt - c1) / 0.008) ** 2) - 0.8 * np.exp(-0.5 * ((tt - c2) / 0.010) ** 2)
        return _add_pattern(x, _zero_mean(pulse), 3.0)

    return InjectionSpec("unseen_short_double_impulse", "short", "two separated narrow impulses", fn)


def make_unseen_short_chirp() -> InjectionSpec:
    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        center = _sample_centers(len(x), 0.35, 0.65)
        local = tt - center
        envelope = np.exp(-0.5 * (local / 0.050) ** 2)
        chirp = np.sin(2.0 * math.pi * (18.0 * local + 65.0 * local**2))
        return _add_pattern(x, _zero_mean(envelope * chirp), 2.4)

    return InjectionSpec("unseen_short_chirp_burst", "short", "localized chirp burst", fn)


def make_unseen_short_triangular() -> InjectionSpec:
    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        center = _sample_centers(len(x), 0.25, 0.75)
        width = 0.032
        tri = np.maximum(1.0 - np.abs(tt - center) / width, 0.0)
        return _add_pattern(x, _zero_mean(tri), 2.8)

    return InjectionSpec("unseen_short_triangular_spike", "short", "triangular local spike", fn)


def make_unseen_short_square_train() -> InjectionSpec:
    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        center = _sample_centers(len(x), 0.30, 0.70)
        local = tt - center
        envelope = (np.abs(local) <= 0.055).astype(np.float32)
        square = np.where(np.sin(2.0 * math.pi * local / 0.018) >= 0, 1.0, -1.0)
        return _add_pattern(x, _zero_mean(envelope * square), 2.2)

    return InjectionSpec("unseen_short_square_burst", "short", "local square-wave burst", fn)


def make_unseen_short_edge_glitch() -> InjectionSpec:
    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        c = _sample_centers(len(x), 0.12, 0.25)
        glitch = np.exp(-0.5 * ((tt - c) / 0.010) ** 2)
        return _add_pattern(x, _zero_mean(glitch), 3.1)

    return InjectionSpec("unseen_short_edge_glitch", "short", "narrow edge glitch", fn)


def make_unseen_short_spike_drop() -> InjectionSpec:
    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        c = _sample_centers(len(x), 0.40, 0.60)
        spike = np.exp(-0.5 * ((tt - c) / 0.006) ** 2)
        drop = (np.abs(tt - (c + 0.025)) <= 0.012).astype(np.float32)
        return _add_pattern(x, _zero_mean(spike - 0.6 * drop), 2.8)

    return InjectionSpec("unseen_short_spike_drop", "short", "spike followed by local dropout", fn)


def make_unseen_mid_triangle() -> InjectionSpec:
    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        center = 0.52
        width = 0.34
        tri = np.maximum(1.0 - np.abs(tt - center) / width, 0.0)
        return _add_pattern(x, _zero_mean(tri), 2.2)

    return InjectionSpec("unseen_mid_triangle_drift", "middle", "medium triangular drift", fn)


def make_unseen_mid_cosine_bump() -> InjectionSpec:
    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        start, end = 0.18, 0.76
        phase = np.clip((tt - start) / (end - start), 0.0, 1.0)
        bump = 0.5 - 0.5 * np.cos(2.0 * math.pi * phase)
        bump = bump * (tt >= start) * (tt <= end)
        return _add_pattern(x, _zero_mean(bump), 2.2)

    return InjectionSpec("unseen_mid_cosine_bump", "middle", "raised-cosine medium bump", fn)


def make_unseen_mid_two_stage_ramp() -> InjectionSpec:
    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        ramp1 = np.clip((tt - 0.18) / 0.22, 0.0, 1.0)
        ramp2 = 0.6 * np.clip((tt - 0.54) / 0.20, 0.0, 1.0)
        trend = ramp1 - ramp2
        mask = (tt >= 0.18) * (tt <= 0.78)
        return _add_pattern(x, _zero_mean(trend * mask), 2.0)

    return InjectionSpec("unseen_mid_two_stage_ramp", "middle", "two-stage medium ramp", fn)


def make_unseen_mid_asym_plateau() -> InjectionSpec:
    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        plateau = _window_mask(tt, 0.22, 0.68, 0.040) * (1.0 + 0.35 * (tt - 0.45))
        return _add_pattern(x, _zero_mean(plateau), 2.1)

    return InjectionSpec("unseen_mid_asymmetric_plateau", "middle", "asymmetric medium plateau", fn)


def make_unseen_mid_local_lowfreq() -> InjectionSpec:
    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        window = _window_mask(tt, 0.16, 0.84, 0.035)
        wave = window * np.sin(2.0 * math.pi * 1.7 * tt + 0.4)
        return _add_pattern(x, _zero_mean(wave), 2.0)

    return InjectionSpec("unseen_mid_windowed_lowfreq", "middle", "windowed low-frequency medium drift", fn)


def make_unseen_mid_smooth_decay() -> InjectionSpec:
    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        start, end = 0.26, 0.82
        decay = np.exp(-np.clip(tt - start, 0.0, None) / 0.25)
        decay = decay * (tt >= start) * (tt <= end)
        return _add_pattern(x, _zero_mean(decay), 2.1)

    return InjectionSpec("unseen_mid_smooth_decay", "middle", "medium smooth decay", fn)


def make_unseen_long_logarithmic() -> InjectionSpec:
    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        curve = np.log1p(7.0 * tt)
        return _add_pattern(x, _zero_mean(curve), 1.6)

    return InjectionSpec("unseen_long_logarithmic_degradation", "long", "full-window logarithmic degradation", fn)


def make_unseen_long_piecewise() -> InjectionSpec:
    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        trend = np.where(tt < 0.35, -0.25 * tt, 0.70 * (tt - 0.35) - 0.0875)
        return _add_pattern(x, _zero_mean(trend), 2.0)

    return InjectionSpec("unseen_long_piecewise_trend", "long", "piecewise long trend", fn)


def make_unseen_long_half_cycle() -> InjectionSpec:
    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        wave = np.sin(math.pi * (tt - 0.1))
        return _add_pattern(x, _zero_mean(wave), 1.7)

    return InjectionSpec("unseen_long_half_cycle", "long", "long half-cycle wave", fn)


def make_unseen_long_saturation() -> InjectionSpec:
    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        sat = np.tanh((tt - 0.30) / 0.30)
        return _add_pattern(x, _zero_mean(sat), 1.6)

    return InjectionSpec("unseen_long_saturation", "long", "slow saturation trend", fn)


def make_unseen_long_linear_plus_ripple() -> InjectionSpec:
    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        trend = 1.4 * (tt - 0.5) + 0.18 * np.sin(2.0 * math.pi * 2.0 * tt)
        return _add_pattern(x, _zero_mean(trend), 1.3)

    return InjectionSpec("unseen_long_linear_plus_ripple", "long", "long trend with weak low-frequency ripple", fn)


def make_unseen_long_delayed_degradation() -> InjectionSpec:
    def fn(x: np.ndarray) -> np.ndarray:
        tt = _time_grid(x)
        trend = np.clip((tt - 0.18) / 0.82, 0.0, 1.0) ** 1.6
        return _add_pattern(x, _zero_mean(trend), 1.9)

    return InjectionSpec("unseen_long_delayed_degradation", "long", "delayed full-window degradation", fn)


TRAIN_INJECTIONS_48: List[InjectionSpec] = [
    make_short_gaussian("train_short_gauss_w004", 0.004, 3.4, 0.18, 0.82),
    make_short_gaussian("train_short_gauss_w007", 0.007, 3.2, 0.20, 0.80),
    make_short_gaussian("train_short_gauss_w011", 0.011, 3.0, 0.22, 0.78),
    make_short_gaussian("train_short_gauss_w016", 0.016, 2.8, 0.24, 0.76),
    make_short_biphasic("train_short_biphasic_w006", 0.006, 3.0, 0.20, 0.80),
    make_short_biphasic("train_short_biphasic_w010", 0.010, 2.8, 0.22, 0.78),
    make_short_biphasic("train_short_biphasic_w015", 0.015, 2.6, 0.24, 0.76),
    make_short_biphasic("train_short_biphasic_w020", 0.020, 2.4, 0.26, 0.74),
    make_short_osc_burst("train_short_osc_s020_p020", 0.020, 0.020, 2.5, 0.25, 0.75),
    make_short_osc_burst("train_short_osc_s030_p028", 0.030, 0.028, 2.4, 0.24, 0.76),
    make_short_osc_burst("train_short_osc_s040_p036", 0.040, 0.036, 2.3, 0.23, 0.77),
    make_short_osc_burst("train_short_osc_s055_p050", 0.055, 0.050, 2.2, 0.22, 0.78),
    make_short_dropout("train_short_dropout_w010", 0.010, 2.9, 0.25, 0.75),
    make_short_dropout("train_short_dropout_w018", 0.018, 2.7, 0.23, 0.77),
    make_short_dropout("train_short_dropout_w026", 0.026, 2.5, 0.21, 0.79),
    make_short_dropout("train_short_dropout_w036", 0.036, 2.3, 0.20, 0.80),
    make_mid_ramp("train_mid_ramp_18_58", 0.18, 0.58, 2.4),
    make_mid_ramp("train_mid_ramp_24_70", 0.24, 0.70, 2.3),
    make_mid_ramp("train_mid_ramp_30_82", 0.30, 0.82, 2.2),
    make_mid_ramp("train_mid_ramp_12_74", 0.12, 0.74, 2.1),
    make_mid_sigmoid("train_mid_sigmoid_c42_s070", 0.42, 0.070, 2.3),
    make_mid_sigmoid("train_mid_sigmoid_c50_s095", 0.50, 0.095, 2.3),
    make_mid_sigmoid("train_mid_sigmoid_c58_s120", 0.58, 0.120, 2.2),
    make_mid_sigmoid("train_mid_sigmoid_c50_s160", 0.50, 0.160, 2.1),
    make_mid_half_sine("train_mid_half_sine_16_56", 0.16, 0.56, 2.5),
    make_mid_half_sine("train_mid_half_sine_22_70", 0.22, 0.70, 2.4),
    make_mid_half_sine("train_mid_half_sine_30_84", 0.30, 0.84, 2.3),
    make_mid_half_sine("train_mid_half_sine_12_82", 0.12, 0.82, 2.1),
    make_mid_plateau("train_mid_plateau_22_52", 0.22, 0.52, 0.020, 2.2),
    make_mid_plateau("train_mid_plateau_28_66", 0.28, 0.66, 0.030, 2.1),
    make_mid_plateau("train_mid_plateau_34_78", 0.34, 0.78, 0.040, 2.0),
    make_mid_plateau("train_mid_plateau_16_74", 0.16, 0.74, 0.050, 1.9),
    make_long_level("train_long_level_055", 0.55),
    make_long_level("train_long_level_075", 0.75),
    make_long_level("train_long_level_095", 0.95),
    make_long_level("train_long_level_115", 1.15),
    make_long_linear("train_long_linear_s120", 1.20),
    make_long_linear("train_long_linear_s160", 1.60),
    make_long_linear("train_long_linear_s200", 2.00),
    make_long_linear("train_long_linear_s240", 2.40),
    make_long_linear("train_long_curved_pos", 1.45, 1.60),
    make_long_linear("train_long_curved_neg", 1.45, -1.60),
    make_long_exp("train_long_exp_tau018", 0.18, 1.5),
    make_long_exp("train_long_exp_tau035", 0.35, 1.6),
    make_long_lowfreq("train_long_lowfreq_c040", 0.40, 0.2, 1.8),
    make_long_lowfreq("train_long_lowfreq_c060", 0.60, 0.5, 1.7),
    make_long_lowfreq("train_long_lowfreq_c080", 0.80, 0.8, 1.6),
    make_long_lowfreq("train_long_lowfreq_c100", 1.00, 1.1, 1.5),
]


UNSEEN_INJECTIONS: List[InjectionSpec] = [
    make_unseen_short_double_impulse(),
    make_unseen_short_chirp(),
    make_unseen_short_triangular(),
    make_unseen_short_square_train(),
    make_unseen_short_edge_glitch(),
    make_unseen_short_spike_drop(),
    make_unseen_mid_triangle(),
    make_unseen_mid_cosine_bump(),
    make_unseen_mid_two_stage_ramp(),
    make_unseen_mid_asym_plateau(),
    make_unseen_mid_local_lowfreq(),
    make_unseen_mid_smooth_decay(),
    make_unseen_long_logarithmic(),
    make_unseen_long_piecewise(),
    make_unseen_long_half_cycle(),
    make_unseen_long_saturation(),
    make_unseen_long_linear_plus_ripple(),
    make_unseen_long_delayed_degradation(),
]


def make_head(seed: int):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            C=2.0,
            multi_class="auto",
            random_state=seed,
        ),
    )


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
    ref_features, feature_names = wavelet_code_stat_features(ref_source.astype(np.float32), scorer)
    ref_features = sanitize_features(ref_features)

    x_train, y_train, feat_names, _ = build_injected_set(train_clean, scorer, ref_features, TRAIN_INJECTIONS_48)
    head = make_head(int(args.seed))
    head.fit(x_train, y_train)

    rows: List[Dict[str, object]] = []
    variant_rows: List[Dict[str, object]] = []
    confusion_rows: List[Dict[str, object]] = []

    for protocol, specs in [
        ("seen_48_eval_windows", TRAIN_INJECTIONS_48),
        ("unseen_18_generalization", UNSEEN_INJECTIONS),
    ]:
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
    t = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    x0 = np.zeros((1, 1, 256), dtype=np.float32)
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.0), sharex=True)
    for ax, scale in zip(axes, ["short", "middle", "long"]):
        train_specs = [s for s in TRAIN_INJECTIONS_48 if s.scale == scale]
        unseen_specs = [s for s in UNSEEN_INJECTIONS if s.scale == scale]
        for spec in train_specs:
            y = spec.fn(x0)[0, 0]
            y = y - y.mean()
            y = y / max(float(np.max(np.abs(y))), 1e-6)
            ax.plot(t, y, color="#9CA3AF", linewidth=0.9, alpha=0.45)
        for spec in unseen_specs:
            y = spec.fn(x0)[0, 0]
            y = y - y.mean()
            y = y / max(float(np.max(np.abs(y))), 1e-6)
            ax.plot(t, y, linewidth=1.8, alpha=0.95, label=spec.name.replace("unseen_", "").replace("_", " "))
        ax.set_ylabel(f"{scale.capitalize()} signal", fontweight="bold", fontfamily="Times New Roman")
        ax.grid(alpha=0.22)
        ax.legend(loc="upper right", ncol=2, fontsize=7.5, frameon=True)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.0)
    axes[-1].set_xlabel("Normalized window time", fontweight="bold", fontfamily="Times New Roman")
    fig.suptitle(
        "Training Library and Unseen Injection Signals for Time-scale Attribution",
        fontsize=15,
        fontweight="bold",
        fontfamily="Times New Roman",
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "injection_library_48train_unseen.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_plots(out_dir: Path, overall_df: pd.DataFrame, variant_df: pd.DataFrame) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_injection_library(out_dir)

    scale_cols = ["short_accuracy", "middle_accuracy", "long_accuracy", "accuracy"]
    for protocol, title, filename in [
        ("seen_48_eval_windows", "Seen 48-variant Attribution Accuracy on Held-out Windows (%)", "seen_48_scale_accuracy_heatmap.png"),
        ("unseen_18_generalization", "Unseen Injection Generalization Accuracy (%)", "unseen_18_scale_accuracy_heatmap.png"),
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
        ("unseen_18_generalization", UNSEEN_INJECTIONS, "unseen_18_variant_accuracy_heatmap.png", "Unseen Variant Accuracy (%)"),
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


def write_markdown(out_dir: Path, overall_df: pd.DataFrame, variant_df: pd.DataFrame, errors: List[Dict[str, str]]) -> None:
    lines: List[str] = []
    lines.append("# 48 种训练注入 + 未见注入的 wavelet-detail 监督归因头评估")
    lines.append("")
    lines.append("本实验用 48 种人工注入异常训练归因头，其中短时/中时/长期各 16 种。测试分两类：")
    lines.append("")
    lines.append("1. `seen_48_eval_windows`：同 48 种注入形态，但注入到独立评估窗口，用来检查归因头是否能学会训练库。")
    lines.append("2. `unseen_18_generalization`：18 种训练阶段从未出现过的注入形态，短时/中时/长期各 6 种，用来评估泛化能力。")
    lines.append("")
    for protocol, heading in [
        ("seen_48_eval_windows", "见过的 48 种注入在独立窗口上的结果"),
        ("unseen_18_generalization", "未见过的 18 种注入泛化结果"),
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
    lines.append("")
    if errors:
        lines.append("## 失败数据集")
        lines.append("")
        lines.append("| 数据集 | 错误 |")
        lines.append("|---|---|")
        for err in errors:
            lines.append(f"| {err['dataset']} | {err['error']} |")
        lines.append("")
    lines.append("## 结论解释")
    lines.append("")
    lines.append("- 如果 `seen_48_eval_windows` 很高，说明归因头有足够能力从 wavelet/detail 码长特征中学习短/中/长尺度模式。")
    lines.append("- 如果 `unseen_18_generalization` 明显下降，说明归因头仍依赖注入波形族；这更接近论文中应报告的保守泛化结果。")
    lines.append("- 因此，严谨表述应是：多尺度 Glow/小波码长提供分尺度证据，监督归因头经过多形态注入校准后，可以对未知异常的主导时间尺度进行估计。")
    (out_dir / "wavelet_detail_48train_unseen_analysis.md").write_text("\n".join(lines), encoding="utf-8")


def copy_code(out_dir: Path) -> None:
    code_dir = out_dir / "code"
    code_dir.mkdir(parents=True, exist_ok=True)
    for path in [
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
        if result_dir_for(dataset) is None:
            continue
        try:
            print(f"[48train-unseen] {dataset}", flush=True)
            rows, v_rows, c_rows = evaluate_dataset(dataset, max_train=1200, max_eval=800)
            overall_rows.extend(rows)
            variant_rows.extend(v_rows)
            confusion_rows.extend(c_rows)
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
    write_markdown(OUT_DIR, overall_df, variant_df, errors)
    copy_code(OUT_DIR)
    print(OUT_DIR)


if __name__ == "__main__":
    main()
