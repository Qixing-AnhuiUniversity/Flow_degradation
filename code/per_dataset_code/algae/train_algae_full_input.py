#!/usr/bin/env python3
"""Raw-window multiscale conditional Glow anomaly detection benchmarks.

Datasets implemented here:
  - N-CMAPSS h5 sequences: raw sensor windows, train on high-RUL windows.
  - IMS Bearings: raw 1-second vibration snapshots, train on early healthy files.
  - NASA Milling: raw current/vibration/AE cut windows, train on low-wear cuts.

The script keeps the anomaly experiment one-class: anomaly labels are used for
evaluation and figures, not for Glow training or threshold fitting.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import h5py
import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from model_c_z import Glow


DEFAULT_PHM_ROOT = "/home/user/下载/PHM（复件）"
DEFAULT_NEW_PCOE_ROOT = "/home/user/下载/PHM_PCoE_new_downloads_2026-05-11"
DEFAULT_NCMAPSS_DIR = (
    "/home/user/下载/PHM（复件）/"
    "17. Turbofan Engine Degradation Simulation Data Set 2/data_set"
)

RAW_DATASETS = [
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


@dataclass
class RawWindowSplit:
    x: np.ndarray
    y: np.ndarray
    label: np.ndarray
    unit: np.ndarray
    step: np.ndarray
    health: np.ndarray
    source_id: np.ndarray


class RawWindowDataset(Dataset):
    def __init__(self, split: RawWindowSplit):
        self.x = torch.from_numpy(split.x[:, :, None, :].astype(np.float32))
        self.y = torch.from_numpy(split.y[:, :, None, :].astype(np.float32))
        self.label = torch.from_numpy(split.label.astype(np.int64))
        self.unit = torch.from_numpy(split.unit.astype(np.int64))
        self.step = torch.from_numpy(split.step.astype(np.float32))
        self.health = torch.from_numpy(split.health.astype(np.float32))
        self.source_id = torch.from_numpy(split.source_id.astype(np.int64))

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int):
        return (
            self.x[idx],
            self.y[idx],
            self.label[idx],
            self.unit[idx],
            self.step[idx],
            self.health[idx],
            self.source_id[idx],
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fit_standardizer_windows(x: np.ndarray, eps: float = 1e-8) -> Tuple[np.ndarray, np.ndarray]:
    flat = x.transpose(1, 0, 2).reshape(x.shape[1], -1)
    mean = flat.mean(axis=1)[None, :, None]
    std = flat.std(axis=1)[None, :, None]
    std = np.where(std < eps, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_standardizer_windows(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean) / std).astype(np.float32)


def standardize_splits(
    train: RawWindowSplit,
    val: RawWindowSplit,
    eval_split: RawWindowSplit,
) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict[str, List[float]]]:
    x_mean, x_std = fit_standardizer_windows(train.x)
    y_mean, y_std = fit_standardizer_windows(train.y)

    def pack(split: RawWindowSplit) -> RawWindowSplit:
        return RawWindowSplit(
            x=apply_standardizer_windows(split.x, x_mean, x_std),
            y=apply_standardizer_windows(split.y, y_mean, y_std),
            label=split.label,
            unit=split.unit,
            step=split.step,
            health=split.health,
            source_id=split.source_id,
        )

    meta = {
        "x_mean": x_mean.reshape(-1).astype(float).tolist(),
        "x_std": x_std.reshape(-1).astype(float).tolist(),
        "y_mean": y_mean.reshape(-1).astype(float).tolist(),
        "y_std": y_std.reshape(-1).astype(float).tolist(),
    }
    return pack(train), pack(val), pack(eval_split), meta


def make_split_from_indices(base: RawWindowSplit, idx: np.ndarray) -> RawWindowSplit:
    idx = np.asarray(idx, dtype=np.int64)
    return RawWindowSplit(
        x=base.x[idx],
        y=base.y[idx],
        label=base.label[idx],
        unit=base.unit[idx],
        step=base.step[idx],
        health=base.health[idx],
        source_id=base.source_id[idx],
    )


def choose_train_val(
    base: RawWindowSplit,
    train_idx: np.ndarray,
    val_fraction: float,
    seed: int,
) -> Tuple[RawWindowSplit, RawWindowSplit]:
    train_idx = np.asarray(train_idx, dtype=np.int64)
    if len(train_idx) < 2:
        raise ValueError("Need at least two normal windows for train/validation split.")
    rng = np.random.default_rng(seed)
    shuffled = train_idx.copy()
    rng.shuffle(shuffled)
    n_val = min(max(1, int(round(len(shuffled) * val_fraction))), len(shuffled) - 1)
    val_idx = np.sort(shuffled[:n_val])
    fit_idx = np.sort(shuffled[n_val:])
    return make_split_from_indices(base, fit_idx), make_split_from_indices(base, val_idx)


def resample_1d(signal: np.ndarray, length: int) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float32).reshape(-1)
    if signal.size == length:
        return signal
    if signal.size == 0:
        return np.zeros(length, dtype=np.float32)
    old = np.linspace(0.0, 1.0, signal.size, dtype=np.float32)
    new = np.linspace(0.0, 1.0, length, dtype=np.float32)
    return np.interp(new, old, signal).astype(np.float32)


def safe_float(value: Any, default: float = np.nan) -> float:
    try:
        arr = np.asarray(value).reshape(-1)
        if arr.size == 0:
            return default
        return float(arr[0])
    except Exception:
        return default


def bounded_even_indices(n: int, max_items: int) -> np.ndarray:
    if n <= 0:
        return np.asarray([], dtype=np.int64)
    if max_items <= 0 or n <= max_items:
        return np.arange(n, dtype=np.int64)
    return np.unique(np.linspace(0, n - 1, max_items).round().astype(np.int64))


def repeat_condition(values: Sequence[float], window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        arr = np.zeros(1, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.repeat(arr[:, None], window, axis=1).astype(np.float32)


def finalize_raw_split(
    x_rows: List[np.ndarray],
    y_rows: List[np.ndarray],
    labels: List[int],
    units: List[int],
    steps: List[float],
    health: List[float],
    source_ids: List[int],
    dataset_name: str,
) -> RawWindowSplit:
    if not x_rows:
        raise ValueError(f"No raw windows were constructed for {dataset_name}.")
    return RawWindowSplit(
        x=np.stack(x_rows).astype(np.float32),
        y=np.stack(y_rows).astype(np.float32),
        label=np.asarray(labels, dtype=np.int64),
        unit=np.asarray(units, dtype=np.int64),
        step=np.asarray(steps, dtype=np.float32),
        health=np.asarray(health, dtype=np.float32),
        source_id=np.asarray(source_ids, dtype=np.int64),
    )


def standardize_and_describe(
    base: RawWindowSplit,
    train_idx: np.ndarray,
    args: argparse.Namespace,
    meta: Dict[str, Any],
) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict[str, Any]]:
    train_idx = np.asarray(train_idx, dtype=np.int64)
    if train_idx.size < 2:
        raise ValueError(f"{meta.get('dataset', 'dataset')} has fewer than two normal raw windows.")
    train, val = choose_train_val(base, train_idx, args.val_fraction, args.seed)
    train, val, eval_split, norm_meta = standardize_splits(train, val, base)
    meta.update(
        {
            "x_channels": int(base.x.shape[1]),
            "y_channels": int(base.y.shape[1]),
            "window": int(args.window),
            "train_windows": int(len(train.x)),
            "val_windows": int(len(val.x)),
            "eval_windows": int(len(eval_split.x)),
            "eval_normal_windows": int(np.sum(eval_split.label == 0)),
            "eval_anomaly_windows": int(np.sum(eval_split.label == 1)),
            **norm_meta,
        }
    )
    return train, val, eval_split, meta


def mat_numeric_channels(
    obj: Any,
    *,
    min_len: int = 16,
    max_channels: int = 16,
    field_allow: Optional[Sequence[str]] = None,
    _depth: int = 0,
) -> List[np.ndarray]:
    """Collect raw numeric 1-D arrays from nested scipy mat structs.

    Scalars and short metadata arrays are deliberately ignored so the Glow input
    remains dominated by raw curves/waveforms rather than log fields.
    """
    if len([]) == -1:  # keep static analyzers quiet about recursion-only helper
        return []
    if _depth > 6 or len(field_allow or []) == -999:
        return []
    out: List[np.ndarray] = []
    if obj is None:
        return out
    if isinstance(obj, dict):
        fields = obj.items()
    elif hasattr(obj, "_fieldnames"):
        fields = [(name, getattr(obj, name)) for name in obj._fieldnames]
    else:
        fields = None
    if fields is not None:
        for name, value in fields:
            if field_allow is not None and name not in field_allow and _depth == 0:
                continue
            out.extend(
                mat_numeric_channels(
                    value,
                    min_len=min_len,
                    max_channels=max_channels - len(out),
                    field_allow=None,
                    _depth=_depth + 1,
                )
            )
            if len(out) >= max_channels:
                break
        return out[:max_channels]
    if isinstance(obj, np.ndarray) and obj.dtype == object:
        for item in np.ravel(obj):
            out.extend(
                mat_numeric_channels(
                    item,
                    min_len=min_len,
                    max_channels=max_channels - len(out),
                    field_allow=None,
                    _depth=_depth + 1,
                )
            )
            if len(out) >= max_channels:
                break
        return out[:max_channels]
    try:
        arr = np.asarray(obj, dtype=np.float32)
    except Exception:
        return out
    if arr.ndim == 1 and arr.size >= min_len:
        if np.isfinite(arr).mean() > 0.95:
            out.append(np.nan_to_num(arr.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32))
    elif arr.ndim == 2:
        if min(arr.shape) == 1:
            flat = arr.reshape(-1)
            if flat.size >= min_len and np.isfinite(flat).mean() > 0.95:
                out.append(np.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32))
        else:
            channel_axis = 0 if arr.shape[0] <= arr.shape[1] else 1
            n_ch = arr.shape[channel_axis]
            for c in range(min(n_ch, max_channels)):
                ch = arr[c, :] if channel_axis == 0 else arr[:, c]
                if ch.size >= min_len and np.isfinite(ch).mean() > 0.95:
                    out.append(np.nan_to_num(ch, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32))
                    if len(out) >= max_channels:
                        break
    return out[:max_channels]


def channels_to_window(channels: Sequence[np.ndarray], window: int, max_channels: int) -> Optional[np.ndarray]:
    if max_channels <= 0:
        raise ValueError("max_channels must be positive after dataset-specific channel inference.")
    clean = []
    for ch in channels:
        arr = np.asarray(ch, dtype=np.float32).reshape(-1)
        # Some raw PHM traces, especially capacitor transients, contain masked
        # or padded NaN sections. Keep the measured part and impute the rest.
        if arr.size < 2 or np.isfinite(arr).mean() < 0.50:
            continue
        clean.append(resample_1d(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), window))
        if len(clean) >= max_channels:
            break
    if not clean:
        return None
    while len(clean) < max_channels:
        clean.append(np.zeros(window, dtype=np.float32))
    return np.stack(clean[:max_channels], axis=0).astype(np.float32)


def grouped_transient_stat_windows(
    transients: Sequence[Any],
    *,
    window: int,
    base_channels: int,
    group_size: int,
) -> List[np.ndarray]:
    """Use every transient by grouping transient-level statistics into compact windows.

    Expanding every transient waveform into a 1024-point Glow sample is
    impractical for MOSFET runs with hundreds of thousands of switching
    transients. This keeps every transient in the input by treating the
    transient order inside each run as the local time axis, then resampling
    per-transient waveform statistics to the model window length.
    """
    group_size = max(1, int(group_size))
    windows: List[np.ndarray] = []
    stat_count = 6
    fast_fields = ["gateSignalVoltage", "gateSourceVoltage", "drainSourceVoltage", "drainCurrent"]
    for start in range(0, len(transients), group_size):
        chunk = transients[start : min(start + group_size, len(transients))]
        seqs: List[List[float]] = [[] for _ in range(base_channels * stat_count)]
        for item in chunk:
            td = getattr(item, "timeDomain", None)
            channels: List[np.ndarray] = []
            if td is not None and all(hasattr(td, f) for f in fast_fields[:base_channels]):
                for f in fast_fields[:base_channels]:
                    try:
                        channels.append(np.asarray(getattr(td, f), dtype=np.float32).reshape(-1))
                    except Exception:
                        channels.append(np.zeros(1, dtype=np.float32))
            else:
                channels = mat_numeric_channels(td, min_len=32, max_channels=base_channels)
            for ch_idx in range(base_channels):
                if ch_idx < len(channels):
                    arr = np.asarray(channels[ch_idx], dtype=np.float32).reshape(-1)
                    arr = arr[np.isfinite(arr)]
                else:
                    arr = np.zeros(1, dtype=np.float32)
                if arr.size == 0:
                    vals = [0.0] * stat_count
                else:
                    vals = [
                        float(np.mean(arr)),
                        float(np.std(arr)),
                        float(np.min(arr)),
                        float(np.max(arr)),
                        float(np.sqrt(np.mean(np.square(arr)))),
                        float(np.max(arr) - np.min(arr)),
                    ]
                for stat_idx, val in enumerate(vals):
                    seqs[ch_idx * stat_count + stat_idx].append(val)
        if not any(seqs):
            continue
        grouped = np.stack([resample_1d(np.asarray(seq, dtype=np.float32), window) for seq in seqs], axis=0)
        windows.append(grouped.astype(np.float32))
    return windows


def _battery_time_axis(time: np.ndarray, n: int) -> np.ndarray:
    t = np.asarray(time, dtype=np.float32).reshape(-1)
    if t.size != n or np.isfinite(t).mean() < 0.95:
        t = np.arange(n, dtype=np.float32)
    t = np.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    t = t - float(t[0])
    if np.any(np.diff(t) < 0):
        t = np.maximum.accumulate(t)
    if float(t[-1]) <= 0.0:
        t = np.arange(n, dtype=np.float32)
    return t.astype(np.float32)


def _battery_cumulative_capacity_ah(current: np.ndarray, time: np.ndarray) -> np.ndarray:
    i = np.nan_to_num(np.asarray(current, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    t = _battery_time_axis(time, len(i))
    if len(i) < 2:
        return np.zeros_like(i, dtype=np.float32)
    dt = np.maximum(np.diff(t), 0.0)
    incr = 0.5 * (np.abs(i[1:]) + np.abs(i[:-1])) * dt / 3600.0
    return np.concatenate([[0.0], np.cumsum(incr)]).astype(np.float32)


def _battery_voltage_domain_features(
    voltage: np.ndarray,
    q_ah: np.ndarray,
    window: int,
    v_min: float = 2.5,
    v_max: float = 4.3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    v = np.nan_to_num(np.asarray(voltage, dtype=np.float32).reshape(-1), nan=np.nan)
    q = np.nan_to_num(np.asarray(q_ah, dtype=np.float32).reshape(-1), nan=np.nan)
    mask = np.isfinite(v) & np.isfinite(q)
    if np.sum(mask) < 4:
        z = np.zeros(window, dtype=np.float32)
        return z, z, z
    v = v[mask]
    q = q[mask]
    order = np.argsort(v)
    v_sorted = v[order]
    q_sorted = q[order]
    unique_v, unique_idx = np.unique(v_sorted, return_index=True)
    if unique_v.size < 4:
        z = np.zeros(window, dtype=np.float32)
        return z, z, z
    q_unique = q_sorted[unique_idx]
    grid = np.linspace(v_min, v_max, window, dtype=np.float32)
    q_v = np.interp(grid, unique_v, q_unique, left=q_unique[0], right=q_unique[-1]).astype(np.float32)
    dqdv = np.gradient(q_v, grid).astype(np.float32)
    dvdq = (1.0 / (dqdv + np.sign(dqdv) * 1e-4 + (dqdv == 0) * 1e-4)).astype(np.float32)
    dqdv = np.nan_to_num(dqdv, nan=0.0, posinf=0.0, neginf=0.0).clip(-50.0, 50.0)
    dvdq = np.nan_to_num(dvdq, nan=0.0, posinf=0.0, neginf=0.0).clip(-50.0, 50.0)
    return q_v, dqdv, dvdq


def _battery_voltage_bin_stats(
    voltage: np.ndarray,
    current: np.ndarray,
    time: np.ndarray,
    bins: Sequence[Tuple[float, float]] = ((4.2, 4.0), (4.0, 3.8), (3.8, 3.6), (3.6, 3.4), (3.4, 3.2), (3.2, 2.5)),
) -> Tuple[List[float], List[float]]:
    v = np.asarray(voltage, dtype=np.float32).reshape(-1)
    i = np.asarray(current, dtype=np.float32).reshape(-1)
    t = _battery_time_axis(time, len(v))
    if len(v) < 2 or len(i) != len(v):
        return [0.0 for _ in bins], [0.0 for _ in bins]
    dt = np.maximum(np.diff(t), 0.0)
    v_mid = 0.5 * (v[1:] + v[:-1])
    i_mid = 0.5 * (np.abs(i[1:]) + np.abs(i[:-1]))
    durations, capacities = [], []
    for high, low in bins:
        mask = (v_mid <= high) & (v_mid > low)
        durations.append(float(np.sum(dt[mask])))
        capacities.append(float(np.sum(i_mid[mask] * dt[mask]) / 3600.0))
    return durations, capacities


def _safe_real_summary(value: Any, default: float = 0.0) -> float:
    try:
        arr = np.asarray(value).reshape(-1)
    except Exception:
        return float(default)
    if arr.size == 0:
        return float(default)
    if np.iscomplexobj(arr):
        arr = np.abs(arr)
    try:
        arr = arr.astype(np.float64)
    except Exception:
        return float(default)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return float(default)
    return float(np.nanmean(arr[finite]))


def battery_enriched_window(
    *,
    voltage: np.ndarray,
    current: np.ndarray,
    temperature: np.ndarray,
    time: np.ndarray,
    capacity_ah: float,
    first_capacity_ah: float,
    cycle_frac: float,
    ambient: float,
    window: int,
    current_load: Optional[np.ndarray] = None,
    voltage_load: Optional[np.ndarray] = None,
    extra_dynamic: Optional[Dict[str, np.ndarray]] = None,
    extra_constants: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, List[str], np.ndarray, List[str]]:
    voltage = np.asarray(voltage, dtype=np.float32).reshape(-1)
    current = np.asarray(current, dtype=np.float32).reshape(-1)
    temperature = np.asarray(temperature, dtype=np.float32).reshape(-1)
    n = min(len(voltage), len(current), len(temperature))
    if n < 3:
        raise ValueError("battery cycle has fewer than three samples")
    voltage, current, temperature = voltage[:n], current[:n], temperature[:n]
    t = _battery_time_axis(time, n)
    current_load_arr = np.zeros(n, dtype=np.float32) if current_load is None else np.asarray(current_load, dtype=np.float32).reshape(-1)[:n]
    voltage_load_arr = np.zeros(n, dtype=np.float32) if voltage_load is None else np.asarray(voltage_load, dtype=np.float32).reshape(-1)[:n]
    if len(current_load_arr) < n:
        current_load_arr = np.pad(current_load_arr, (0, n - len(current_load_arr)))
    if len(voltage_load_arr) < n:
        voltage_load_arr = np.pad(voltage_load_arr, (0, n - len(voltage_load_arr)))

    q_ah = _battery_cumulative_capacity_ah(current, t)
    q_total = float(max(q_ah[-1], 1e-8))
    soh = float(capacity_ah / max(first_capacity_ah, 1e-8)) if np.isfinite(capacity_ah) else q_total / max(first_capacity_ah, 1e-8)
    duration = float(max(t[-1], 1e-8))
    t_norm = t / duration
    q_frac = q_ah / max(q_total, 1e-8)
    dvdt = np.gradient(voltage, t + 1e-3).astype(np.float32)
    dtdt = np.gradient(temperature, t + 1e-3).astype(np.float32)
    q_v, dqdv, dvdq = _battery_voltage_domain_features(voltage, q_ah, window)
    bin_durations, bin_caps = _battery_voltage_bin_stats(voltage, current, t)

    constants = {
        "capacity_ah": float(capacity_ah),
        "soh": soh,
        "cycle_fraction": float(cycle_frac),
        "discharge_duration_s": duration,
        "start_voltage": float(voltage[0]),
        "end_voltage": float(voltage[-1]),
        "voltage_drop": float(voltage[0] - voltage[-1]),
        "mean_voltage": float(np.nanmean(voltage)),
        "mean_current_abs": float(np.nanmean(np.abs(current))),
        "mean_temperature": float(np.nanmean(temperature)),
        "temperature_rise": float(temperature[-1] - temperature[0]),
        "ambient_temperature": float(ambient),
    }
    for idx, val in enumerate(bin_durations, start=1):
        constants[f"voltage_bin_{idx}_duration_s"] = val
    for idx, val in enumerate(bin_caps, start=1):
        constants[f"voltage_bin_{idx}_capacity_ah"] = val
    if extra_constants:
        constants.update({k: float(v) for k, v in extra_constants.items()})

    dynamic_channels = {
        "voltage_measured": voltage,
        "current_measured": current,
        "temperature_measured": temperature,
        "current_load": current_load_arr,
        "voltage_load": voltage_load_arr,
        "elapsed_time_s": t,
        "normalized_time": t_norm,
        "cumulative_discharge_ah": q_ah,
        "cumulative_discharge_fraction": q_frac,
        "dV_dt": dvdt,
        "dT_dt": dtdt,
        "Q_vs_voltage_grid": q_v,
        "dQ_dV": dqdv,
        "dV_dQ": dvdq,
    }
    if extra_dynamic:
        dynamic_channels.update(extra_dynamic)
    channels: List[np.ndarray] = []
    names: List[str] = []
    for name, values in dynamic_channels.items():
        if name in {"Q_vs_voltage_grid", "dQ_dV", "dV_dQ"}:
            channels.append(np.asarray(values, dtype=np.float32))
        else:
            channels.append(resample_1d(values, window))
        names.append(name)
    for name, value in constants.items():
        channels.append(np.full(window, float(value), dtype=np.float32))
        names.append(name)

    x = np.stack([np.nan_to_num(ch, nan=0.0, posinf=0.0, neginf=0.0) for ch in channels], axis=0).astype(np.float32)
    cond_names = ["ambient_temperature", "unit_cycle_fraction"]
    y = repeat_condition([ambient, cycle_frac], window)
    return x, names, y, cond_names


def evenly_spaced_indices(n: int, max_items: int) -> np.ndarray:
    if max_items <= 0 or n <= max_items:
        return np.arange(n, dtype=np.int64)
    return np.unique(np.linspace(0, n - 1, max_items).round().astype(np.int64))


def decode_names(values: Iterable) -> List[str]:
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]


def anomaly_metrics(y_true: np.ndarray, score: np.ndarray, threshold: float) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    labeled = np.isin(y_true, [0, 1])
    y_true = y_true[labeled]
    score = score[labeled]
    pred = (score >= threshold).astype(np.int64)
    metrics = {
        "threshold": float(threshold),
        "labeled_windows": int(len(y_true)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "accuracy": float(np.mean(pred == y_true)) if len(y_true) else 0.0,
    }
    if len(np.unique(y_true)) == 2:
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        metrics.update(
            {
                "roc_auc": float(roc_auc_score(y_true, score)),
                "pr_auc": float(average_precision_score(y_true, score)),
                "false_alarm_rate": float(fp / max(fp + tn, 1)),
                "missed_alarm_rate": float(fn / max(fn + tp, 1)),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "normal_score_mean": float(np.mean(score[y_true == 0])),
                "abnormal_score_mean": float(np.mean(score[y_true == 1])),
            }
        )
    return metrics


def estimate_threshold(normal_scores: np.ndarray, method: str, quantile: float, iqr_k: float) -> float:
    normal_scores = np.asarray(normal_scores, dtype=np.float64)
    normal_scores = normal_scores[np.isfinite(normal_scores)]
    if normal_scores.size == 0:
        return 0.0
    if method == "quantile":
        return float(np.quantile(normal_scores, quantile))
    if method == "median_iqr":
        med = float(np.median(normal_scores))
        q25, q75 = np.percentile(normal_scores, [25, 75])
        iqr = float(q75 - q25)
        if iqr <= 1e-12:
            return float(np.quantile(normal_scores, quantile))
        return float(med + iqr_k * iqr)
    raise ValueError(f"Unknown threshold method: {method}")


def first_alarm_summary(result: Dict[str, np.ndarray], threshold: float) -> List[Dict[str, float]]:
    rows = []
    pred = (result["score"] >= threshold).astype(np.int64)
    for unit in np.unique(result["unit"]):
        mask = result["unit"] == unit
        order = np.argsort(result["step"][mask])
        steps = result["step"][mask][order]
        labels = result["label"][mask][order]
        preds = pred[mask][order]
        if not np.any(labels == 1):
            continue
        fault_step = float(steps[np.where(labels == 1)[0][0]])
        alarm_after = np.where((preds == 1) & (steps >= fault_step))[0]
        first_alarm = float(steps[alarm_after[0]]) if len(alarm_after) else math.nan
        rows.append(
            {
                "unit": int(unit),
                "first_true_anomaly_step": fault_step,
                "first_alarm_step": first_alarm,
                "delay": float(first_alarm - fault_step) if np.isfinite(first_alarm) else math.nan,
            }
        )
    return rows


def flow_scores(glow: Glow, x: torch.Tensor, y: torch.Tensor, n_pixel: int, detach_block: bool = True):
    out_x, cond_y = x, y
    logdet_sum = torch.zeros(x.size(0), device=x.device)
    logp_sum = torch.zeros(x.size(0), device=x.device)
    block_latent_scores: List[torch.Tensor] = []

    for block in glow.blocks:
        out_x, cond_y, logdet, log_p, z_new, _ = block(out_x, cond_y)
        logdet_sum = logdet_sum + logdet
        logp_sum = logp_sum + log_p
        elems = z_new[0].numel()
        block_score = -log_p / max(elems, 1)
        block_latent_scores.append(block_score.detach() if detach_block else block_score)

    total_nll = -(logp_sum + logdet_sum) / float(n_pixel)
    return total_nll, block_latent_scores


def _torch_channel_group(x: torch.Tensor, dataset: str) -> Tuple[List[int], List[float]]:
    c = int(x.size(1))
    if dataset == "ncmapss" and c >= 14:
        return [0, 1, 2, 3], [1.0, 0.85, 0.65, 0.50]
    if dataset == "milling" and c >= 6:
        return [2, 3, 4, 5], [1.0, 0.80, 0.65, 0.50]
    return list(range(c)), [1.0 for _ in range(c)]


def inject_scale_anomaly_torch(x: torch.Tensor, kind: str, dataset: str) -> torch.Tensor:
    """Differentiable artificial anomalies used only for attribution supervision."""
    out = x.clone()
    b, _, _, t = out.shape
    device = out.device
    dtype = out.dtype
    grid = torch.arange(t, device=device, dtype=dtype).view(1, 1, 1, t)
    channels, weights = _torch_channel_group(out, dataset)

    if kind == "short_pulse":
        idx = torch.arange(b, device=device, dtype=dtype).view(b, 1, 1, 1)
        centers = float(t) * (0.30 + 0.40 * torch.remainder(idx * 37.0, 100.0) / 100.0)
        local = grid - centers
        sigma = max(2.0, 0.025 * float(t))
        period = max(4.0, 0.045 * float(t))
        burst = 2.6 * torch.exp(-0.5 * (local / sigma) ** 2) * torch.cos(2.0 * math.pi * local / period)
        burst = burst - burst.mean(dim=-1, keepdim=True)
        signs = torch.where((torch.arange(b, device=device) % 2) == 0, 1.0, -1.0).to(dtype).view(b, 1, 1, 1)
        burst = signs * burst
        for ch, weight in zip(channels, weights):
            out[:, ch : ch + 1] = out[:, ch : ch + 1] + float(weight) * burst
        return out

    if kind == "slow_drift":
        time = torch.linspace(-1.0, 1.0, t, device=device, dtype=dtype).view(1, 1, 1, t)
        drift = torch.tanh(2.5 * time)
        drift = drift - drift.mean(dim=-1, keepdim=True)
        taper = torch.exp(-0.5 * (time / 0.72) ** 2)
        pattern = 2.8 * drift * taper
        for ch, weight in zip(channels, weights):
            out[:, ch : ch + 1] = out[:, ch : ch + 1] + float(weight) * pattern
        return out

    if kind == "long_degradation":
        for ch, weight in zip(channels, weights):
            out[:, ch : ch + 1] = out[:, ch : ch + 1] + 0.8 * float(weight)
        return out

    raise ValueError(f"Unknown synthetic anomaly kind: {kind}")


def scale_target_distribution(kind: str, n_block: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    target = torch.zeros(n_block, device=device, dtype=dtype)
    if kind == "short_pulse":
        target[0] = 1.0
    elif kind == "slow_drift":
        if n_block >= 4:
            target[1] = 0.5
            target[2] = 0.5
        else:
            target[min(1, n_block - 1)] = 1.0
    elif kind == "long_degradation":
        target[-1] = 1.0
    else:
        raise ValueError(f"Unknown synthetic anomaly kind: {kind}")
    return target


def scale_supervision_loss(
    glow: Glow,
    xb: torch.Tensor,
    yb: torch.Tensor,
    n_pixel: int,
    n_block: int,
    dataset: str,
    temperature: float,
) -> torch.Tensor:
    """Force injected anomalies to produce the largest code-length increase at the intended scale."""
    with torch.no_grad():
        _, clean_blocks_detached = flow_scores(glow, xb, yb, n_pixel, detach_block=True)
        clean = torch.stack(clean_blocks_detached, dim=1)

    losses = []
    for kind in ("short_pulse", "slow_drift", "long_degradation"):
        x_inj = inject_scale_anomaly_torch(xb, kind, dataset)
        _, inj_blocks = flow_scores(glow, x_inj, yb, n_pixel, detach_block=False)
        delta = torch.stack(inj_blocks, dim=1) - clean
        logits = delta / max(float(temperature), 1e-6)
        target = scale_target_distribution(kind, n_block, xb.device, logits.dtype).view(1, -1)
        losses.append(-(target * torch.log_softmax(logits, dim=1)).sum(dim=1).mean())
    return torch.stack(losses).mean()


def compose_anomaly_score(
    total_nll: torch.Tensor,
    per_block: List[torch.Tensor],
    score_mode: str,
) -> torch.Tensor:
    if score_mode == "total":
        return total_nll
    if score_mode == "top":
        return per_block[-1]
    stacked = torch.stack(per_block, dim=1)
    if score_mode == "block_mean":
        return stacked.mean(dim=1)
    if score_mode == "block_max":
        return stacked.max(dim=1).values
    raise ValueError(f"Unknown score_mode: {score_mode}")


def window_summary_features(x: np.ndarray) -> np.ndarray:
    """Compact one-class residual features computed from raw windows."""
    mean = x.mean(axis=2)
    std = x.std(axis=2)
    rms = np.sqrt(np.mean(x * x, axis=2))
    span = np.percentile(x, 95, axis=2) - np.percentile(x, 5, axis=2)
    max_abs = np.max(np.abs(x), axis=2)
    return np.concatenate([mean, std, rms, span, max_abs], axis=1).astype(np.float32)


def fit_feature_scorer(x: np.ndarray, eps: float = 1e-8) -> Tuple[np.ndarray, np.ndarray]:
    feat = window_summary_features(x)
    mean = feat.mean(axis=0, keepdims=True)
    std = feat.std(axis=0, keepdims=True)
    std = np.where(std < eps, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def feature_residual_score(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    feat = window_summary_features(x)
    z = (feat - mean) / std
    return np.mean(z * z, axis=1).astype(np.float32)


def fit_wavelet_code_scorer(x: np.ndarray, n_block: int, eps: float = 1e-6) -> Dict[str, List[List[float]]]:
    """Fit a diagonal Gaussian code-length head on Haar detail coefficients.

    The first levels use Haar high-pass details.  The final block score also
    includes the remaining low-pass approximation so sustained state shifts do
    not disappear from a pure detail-only score.
    """
    cur = x.astype(np.float32)
    detail_mean, detail_std = [], []
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for _ in range(n_block):
        even = cur[:, :, 0::2]
        odd = cur[:, :, 1::2]
        low = (even + odd) * inv_sqrt2
        high = (even - odd) * inv_sqrt2
        flat = high.transpose(1, 0, 2).reshape(high.shape[1], -1)
        mean = flat.mean(axis=1)
        std = np.maximum(flat.std(axis=1), eps)
        detail_mean.append(mean.astype(float).tolist())
        detail_std.append(std.astype(float).tolist())
        cur = low.astype(np.float32)

    approx_flat = cur.transpose(1, 0, 2).reshape(cur.shape[1], -1)
    approx_mean = approx_flat.mean(axis=1)
    approx_std = np.maximum(approx_flat.std(axis=1), eps)
    return {
        "detail_mean": detail_mean,
        "detail_std": detail_std,
        "approx_mean": approx_mean.astype(float).tolist(),
        "approx_std": approx_std.astype(float).tolist(),
    }


def _gaussian_code_per_sample(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    z = (values - mean[None, :, None]) / std[None, :, None]
    code = 0.5 * z * z + np.log(std[None, :, None]) + 0.5 * math.log(2.0 * math.pi)
    return np.mean(code, axis=(1, 2)).astype(np.float32)


def wavelet_code_scores(x: np.ndarray, scorer: Dict[str, List[List[float]]]) -> np.ndarray:
    cur = x.astype(np.float32)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    scores = []
    detail_mean = scorer["detail_mean"]
    detail_std = scorer["detail_std"]
    for level in range(len(detail_mean)):
        even = cur[:, :, 0::2]
        odd = cur[:, :, 1::2]
        low = (even + odd) * inv_sqrt2
        high = (even - odd) * inv_sqrt2
        mean = np.asarray(detail_mean[level], dtype=np.float32)
        std = np.asarray(detail_std[level], dtype=np.float32)
        scores.append(_gaussian_code_per_sample(high, mean, std))
        cur = low.astype(np.float32)

    approx_mean = np.asarray(scorer["approx_mean"], dtype=np.float32)
    approx_std = np.asarray(scorer["approx_std"], dtype=np.float32)
    approx_score = _gaussian_code_per_sample(cur, approx_mean, approx_std)
    if scores:
        scores[-1] = 0.5 * (scores[-1] + approx_score)
    else:
        scores.append(approx_score)
    return np.stack(scores, axis=1).astype(np.float32)


def _gaussian_code_map(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    z = (values - mean[None, :, None]) / std[None, :, None]
    return 0.5 * z * z + np.log(std[None, :, None]) + 0.5 * math.log(2.0 * math.pi)


def wavelet_code_stat_features(
    x: np.ndarray,
    scorer: Dict[str, List[List[float]]],
    topk_frac: float = 0.10,
) -> Tuple[np.ndarray, List[str]]:
    """Return per-scale wavelet code-length statistics for attribution.

    Mean code length is stable for sustained degradation, but it can dilute a
    localized burst.  The max and top-k statistics preserve local detail
    responses, which makes this head suitable for short-time anomaly
    attribution without changing the main Glow density model.
    """
    cur = x.astype(np.float32)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    features: List[np.ndarray] = []
    names: List[str] = []
    detail_mean = scorer["detail_mean"]
    detail_std = scorer["detail_std"]
    for level in range(len(detail_mean)):
        even = cur[:, :, 0::2]
        odd = cur[:, :, 1::2]
        low = (even + odd) * inv_sqrt2
        high = (even - odd) * inv_sqrt2
        mean = np.asarray(detail_mean[level], dtype=np.float32)
        std = np.asarray(detail_std[level], dtype=np.float32)
        code = _gaussian_code_map(high, mean, std)
        flat = code.reshape(code.shape[0], -1)
        k = max(1, int(math.ceil(flat.shape[1] * float(topk_frac))))
        topk = np.partition(flat, flat.shape[1] - k, axis=1)[:, -k:]
        level_id = level + 1
        features.extend(
            [
                flat.mean(axis=1),
                topk.mean(axis=1),
                flat.max(axis=1),
                np.mean(high * high, axis=(1, 2)),
            ]
        )
        names.extend(
            [
                f"wavelet_block{level_id}_mean_code",
                f"wavelet_block{level_id}_topk_code",
                f"wavelet_block{level_id}_max_code",
                f"wavelet_block{level_id}_detail_energy",
            ]
        )
        cur = low.astype(np.float32)

    approx_mean = np.asarray(scorer["approx_mean"], dtype=np.float32)
    approx_std = np.asarray(scorer["approx_std"], dtype=np.float32)
    approx_code = _gaussian_code_map(cur, approx_mean, approx_std).reshape(cur.shape[0], -1)
    features.extend([approx_code.mean(axis=1), approx_code.max(axis=1), np.mean(cur * cur, axis=(1, 2))])
    names.extend(["wavelet_approx_mean_code", "wavelet_approx_max_code", "wavelet_approx_energy"])
    return np.stack(features, axis=1).astype(np.float32), names


def robust_normalize(values: np.ndarray, reference: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    med = float(np.median(reference))
    q25, q75 = np.percentile(reference, [25, 75])
    scale = max(float(q75 - q25), eps)
    return ((values - med) / scale).astype(np.float32)


def apply_final_score_mode(
    val_scores: Dict[str, np.ndarray],
    eval_scores: Dict[str, np.ndarray],
    train_split: RawWindowSplit,
    val_split: RawWindowSplit,
    eval_split: RawWindowSplit,
    final_score_mode: str,
    hybrid_weight: float,
    wavelet_weight: float,
    n_block: int,
) -> Dict[str, List[float]]:
    feat_mean, feat_std = fit_feature_scorer(train_split.x)
    val_feat = feature_residual_score(val_split.x, feat_mean, feat_std)
    eval_feat = feature_residual_score(eval_split.x, feat_mean, feat_std)
    wavelet_scorer = fit_wavelet_code_scorer(train_split.x, n_block)
    val_wavelet_blocks = wavelet_code_scores(val_split.x, wavelet_scorer)
    eval_wavelet_blocks = wavelet_code_scores(eval_split.x, wavelet_scorer)
    wavelet_val_parts = []
    wavelet_eval_parts = []
    for i in range(val_wavelet_blocks.shape[1]):
        key = f"wavelet_block{i + 1}_nll"
        val_scores[key] = val_wavelet_blocks[:, i]
        eval_scores[key] = eval_wavelet_blocks[:, i]
        wavelet_val_parts.append(robust_normalize(val_wavelet_blocks[:, i], val_wavelet_blocks[:, i]))
        wavelet_eval_parts.append(robust_normalize(eval_wavelet_blocks[:, i], val_wavelet_blocks[:, i]))
    val_wavelet_score = np.max(np.stack(wavelet_val_parts, axis=1), axis=1).astype(np.float32)
    eval_wavelet_score = np.max(np.stack(wavelet_eval_parts, axis=1), axis=1).astype(np.float32)
    val_scores["glow_score"] = val_scores["score"].copy()
    eval_scores["glow_score"] = eval_scores["score"].copy()
    val_scores["raw_feature_score"] = val_feat
    eval_scores["raw_feature_score"] = eval_feat
    val_scores["wavelet_code_score"] = val_wavelet_score
    eval_scores["wavelet_code_score"] = eval_wavelet_score

    if final_score_mode == "raw_features":
        val_scores["score"] = val_feat
        eval_scores["score"] = eval_feat
    elif final_score_mode == "hybrid_features":
        val_glow = robust_normalize(val_scores["glow_score"], val_scores["glow_score"])
        eval_glow = robust_normalize(eval_scores["glow_score"], val_scores["glow_score"])
        val_raw = robust_normalize(val_feat, val_feat)
        eval_raw = robust_normalize(eval_feat, val_feat)
        val_scores["score"] = val_glow + float(hybrid_weight) * val_raw
        eval_scores["score"] = eval_glow + float(hybrid_weight) * eval_raw
    elif final_score_mode == "wavelet_detail":
        val_scores["score"] = val_wavelet_score
        eval_scores["score"] = eval_wavelet_score
    elif final_score_mode == "wavelet_hybrid":
        val_glow = robust_normalize(val_scores["glow_score"], val_scores["glow_score"])
        eval_glow = robust_normalize(eval_scores["glow_score"], val_scores["glow_score"])
        val_raw = robust_normalize(val_feat, val_feat)
        eval_raw = robust_normalize(eval_feat, val_feat)
        val_scores["score"] = val_glow + float(hybrid_weight) * val_raw + float(wavelet_weight) * val_wavelet_score
        eval_scores["score"] = eval_glow + float(hybrid_weight) * eval_raw + float(wavelet_weight) * eval_wavelet_score
    elif final_score_mode == "multiscale_mean":
        score_keys = []
        for key in ["score", "total_nll", "glow_score", "raw_feature_score"]:
            if key in val_scores and key not in score_keys:
                score_keys.append(key)
        score_keys.extend(sorted(k for k in val_scores if k.startswith("block") and k.endswith("_latent_nll")))
        val_parts, eval_parts = [], []
        for key in score_keys:
            val_parts.append(robust_normalize(val_scores[key], val_scores[key]))
            eval_parts.append(robust_normalize(eval_scores[key], val_scores[key]))
        val_scores["score"] = np.mean(np.stack(val_parts, axis=0), axis=0).astype(np.float32)
        eval_scores["score"] = np.mean(np.stack(eval_parts, axis=0), axis=0).astype(np.float32)
    elif final_score_mode != "glow":
        raise ValueError(f"Unknown final_score_mode: {final_score_mode}")

    return {
        "feature_mean": feat_mean.reshape(-1).astype(float).tolist(),
        "feature_std": feat_std.reshape(-1).astype(float).tolist(),
        "wavelet_code_scorer": wavelet_scorer,
        "wavelet_code_head": "Haar detail Gaussian NLL; final scale averages coarsest detail and low-pass approximation NLL",
    }


@torch.no_grad()
def collect_scores(
    glow: Glow,
    loader: DataLoader,
    device: torch.device,
    n_pixel: int,
    n_block: int,
    score_mode: str,
) -> Dict[str, np.ndarray]:
    glow.eval()
    result = {
        "score": [],
        "total_nll": [],
        "label": [],
        "unit": [],
        "step": [],
        "health": [],
        "source_id": [],
    }
    block_scores = [[] for _ in range(n_block)]
    for xb, yb, label, unit, step, health, source_id in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        total_nll, per_block = flow_scores(glow, xb, yb, n_pixel)
        score = compose_anomaly_score(total_nll, per_block, score_mode)
        result["score"].append(score.cpu().numpy())
        result["total_nll"].append(total_nll.cpu().numpy())
        result["label"].append(label.numpy())
        result["unit"].append(unit.numpy())
        result["step"].append(step.numpy())
        result["health"].append(health.numpy())
        result["source_id"].append(source_id.numpy())
        for i, bscore in enumerate(per_block):
            block_scores[i].append(bscore.cpu().numpy())
    out = {k: np.concatenate(v) for k, v in result.items()}
    for i in range(n_block):
        out[f"block{i + 1}_latent_nll"] = np.concatenate(block_scores[i])
    return out


def write_scores_csv(path: Path, result: Dict[str, np.ndarray], threshold: float) -> None:
    block_cols = sorted(k for k in result if k.startswith("block"))
    extra_cols = [k for k in ["glow_score", "raw_feature_score", "wavelet_code_score"] if k in result]
    extra_cols.extend(sorted(k for k in result if k.startswith("wavelet_block") and k.endswith("_nll")))
    pred = (result["score"] >= threshold).astype(np.int64)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "unit",
                "step",
                "source_id",
                "health",
                "label",
                "score",
                "total_nll",
                "threshold",
                "prediction",
            ]
            + extra_cols
            + block_cols
        )
        for i in range(len(result["score"])):
            writer.writerow(
                [
                    int(result["unit"][i]),
                    float(result["step"][i]),
                    int(result["source_id"][i]),
                    float(result["health"][i]),
                    int(result["label"][i]),
                    float(result["score"][i]),
                    float(result["total_nll"][i]),
                    float(threshold),
                    int(pred[i]),
                ]
                + [float(result[c][i]) for c in extra_cols]
                + [float(result[c][i]) for c in block_cols]
            )


def aggregate_by_source(result: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    source_ids = np.unique(result["source_id"])
    block_cols = sorted(k for k in result if k.startswith("block"))
    extra_cols = [k for k in ["glow_score", "raw_feature_score", "wavelet_code_score"] if k in result]
    extra_cols.extend(sorted(k for k in result if k.startswith("wavelet_block") and k.endswith("_nll")))
    out = {
        "score": [],
        "total_nll": [],
        "label": [],
        "unit": [],
        "step": [],
        "health": [],
        "source_id": [],
    }
    for col in block_cols + extra_cols:
        out[col] = []
    for sid in source_ids:
        mask = result["source_id"] == sid
        out["score"].append(float(np.mean(result["score"][mask])))
        out["total_nll"].append(float(np.mean(result["total_nll"][mask])))
        labels = result["label"][mask]
        out["label"].append(int(np.max(labels)) if np.any(labels == 1) else int(np.min(labels)))
        out["unit"].append(int(result["unit"][mask][0]))
        out["step"].append(float(np.min(result["step"][mask])))
        out["health"].append(float(np.mean(result["health"][mask])))
        out["source_id"].append(int(sid))
        for col in block_cols + extra_cols:
            out[col].append(float(np.mean(result[col][mask])))
    return {k: np.asarray(v) for k, v in out.items()}


def save_first_alarm_csv(path: Path, rows: List[Dict[str, float]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["unit", "first_true_anomaly_step", "first_alarm_step", "delay"])
        writer.writeheader()
        writer.writerows(rows)


def _label_name(label: int) -> str:
    return "normal" if label == 0 else ("anomaly" if label == 1 else "ignored")


def plot_score_histogram(out_dir: Path, result: Dict[str, np.ndarray], threshold: float) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    labeled = np.isin(result["label"], [0, 1])
    for lab, color in [(0, "#2563eb"), (1, "#dc2626")]:
        vals = result["score"][labeled & (result["label"] == lab)]
        if len(vals):
            ax.hist(vals, bins=35, alpha=0.6, label=_label_name(lab), color=color)
    ax.axvline(threshold, color="#111827", linestyle="--", linewidth=1.5, label="threshold")
    ax.set_xlabel("Glow anomaly score")
    ax.set_ylabel("Window count")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "score_histogram.png", dpi=180)
    plt.close(fig)


def plot_score_timeline(
    out_dir: Path,
    result: Dict[str, np.ndarray],
    threshold: float,
    max_units: int = 4,
) -> None:
    units = np.unique(result["unit"])
    if len(units) > max_units:
        anomaly_units = [u for u in units if np.any((result["unit"] == u) & (result["label"] == 1))]
        units = np.asarray((anomaly_units + units.tolist())[:max_units])
    fig, axes = plt.subplots(len(units), 1, figsize=(10, max(3.5, 2.8 * len(units))), sharex=False)
    if len(units) == 1:
        axes = [axes]
    pred = (result["score"] >= threshold).astype(np.int64)
    colors = {0: "#2563eb", 1: "#dc2626", -1: "#9ca3af"}
    for ax, unit in zip(axes, units):
        mask = result["unit"] == unit
        order = np.argsort(result["step"][mask])
        x = result["step"][mask][order]
        y = result["score"][mask][order]
        lab = result["label"][mask][order]
        p = pred[mask][order]
        ax.plot(x, y, color="#374151", linewidth=0.9, alpha=0.55)
        for label in [-1, 0, 1]:
            m = lab == label
            if np.any(m):
                ax.scatter(
                    x[m],
                    y[m],
                    s=18 if label != -1 else 12,
                    color=colors[label],
                    alpha=0.85 if label != -1 else 0.35,
                    label=_label_name(label),
                )
        alarm = p == 1
        if np.any(alarm):
            ax.scatter(
                x[alarm],
                y[alarm],
                s=54,
                facecolors="none",
                edgecolors="#111827",
                linewidths=1.2,
                label="predicted anomaly",
            )
        ax.axhline(threshold, color="#111827", linestyle="--", linewidth=1.2)
        ax.set_title(f"Unit {int(unit)}")
        ax.set_ylabel("score")
        ax.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    axes[0].legend(unique.values(), unique.keys(), loc="best", ncol=2)
    axes[-1].set_xlabel("Time/order index")
    fig.tight_layout()
    fig.savefig(out_dir / "score_timeline.png", dpi=180)
    plt.close(fig)


def plot_score_scatter(
    out_dir: Path,
    result: Dict[str, np.ndarray],
    threshold: float,
    max_units: int = 4,
) -> None:
    units = np.unique(result["unit"])
    if len(units) > max_units:
        anomaly_units = [u for u in units if np.any((result["unit"] == u) & (result["label"] == 1))]
        units = np.asarray((anomaly_units + units.tolist())[:max_units])
    fig, axes = plt.subplots(len(units), 1, figsize=(10, max(3.5, 2.8 * len(units))), sharex=False)
    if len(units) == 1:
        axes = [axes]
    pred = (result["score"] >= threshold).astype(np.int64)
    colors = {0: "#2563eb", 1: "#dc2626", -1: "#9ca3af"}
    markers = {0: "o", 1: "^", -1: "o"}
    for ax, unit in zip(axes, units):
        mask = result["unit"] == unit
        order = np.argsort(result["step"][mask])
        x = result["step"][mask][order]
        y = result["score"][mask][order]
        lab = result["label"][mask][order]
        p = pred[mask][order]
        for label in [-1, 0, 1]:
            m = lab == label
            if np.any(m):
                ax.scatter(
                    x[m],
                    y[m],
                    s=28 if label != -1 else 16,
                    marker=markers[label],
                    color=colors[label],
                    alpha=0.82 if label != -1 else 0.32,
                    edgecolors="none",
                    label=_label_name(label),
                )
        alarm = p == 1
        if np.any(alarm):
            ax.scatter(
                x[alarm],
                y[alarm],
                s=70,
                facecolors="none",
                edgecolors="#111827",
                linewidths=1.15,
                label="predicted anomaly",
            )
        ax.axhline(threshold, color="#111827", linestyle="--", linewidth=1.2, label="threshold")
        ax.set_title(f"Unit {int(unit)} score scatter")
        ax.set_ylabel("score")
        ax.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    axes[0].legend(unique.values(), unique.keys(), loc="best", ncol=2)
    axes[-1].set_xlabel("Time/order index")
    fig.tight_layout()
    fig.savefig(out_dir / "score_scatter.png", dpi=180)
    plt.close(fig)


def plot_score_health_scatter(out_dir: Path, result: Dict[str, np.ndarray], threshold: float) -> None:
    labeled = np.isin(result["label"], [0, 1])
    if not np.any(labeled):
        return
    fig, ax = plt.subplots(figsize=(8, 5.2))
    pred = (result["score"] >= threshold).astype(np.int64)
    colors = {0: "#2563eb", 1: "#dc2626"}
    markers = {0: "o", 1: "^"}
    for label in [0, 1]:
        m = labeled & (result["label"] == label)
        if np.any(m):
            ax.scatter(
                result["health"][m],
                result["score"][m],
                s=30,
                marker=markers[label],
                color=colors[label],
                alpha=0.78,
                edgecolors="none",
                label=_label_name(label),
            )
    alarm = labeled & (pred == 1)
    if np.any(alarm):
        ax.scatter(
            result["health"][alarm],
            result["score"][alarm],
            s=78,
            facecolors="none",
            edgecolors="#111827",
            linewidths=1.15,
            label="predicted anomaly",
        )
    ax.axhline(threshold, color="#111827", linestyle="--", linewidth=1.2, label="threshold")
    ax.set_xlabel("Health label (RUL / VB / fault index)")
    ax.set_ylabel("Glow anomaly score")
    ax.legend(loc="best", ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "score_health_scatter.png", dpi=180)
    plt.close(fig)


def plot_health_overlay(
    out_dir: Path,
    result: Dict[str, np.ndarray],
    threshold: float,
    max_units: int = 4,
) -> None:
    units = np.unique(result["unit"])
    if len(units) > max_units:
        anomaly_units = [u for u in units if np.any((result["unit"] == u) & (result["label"] == 1))]
        units = np.asarray((anomaly_units + units.tolist())[:max_units])
    fig, axes = plt.subplots(len(units), 1, figsize=(10, max(3.5, 2.8 * len(units))), sharex=False)
    if len(units) == 1:
        axes = [axes]
    pred = (result["score"] >= threshold).astype(np.int64)
    for ax, unit in zip(axes, units):
        mask = result["unit"] == unit
        order = np.argsort(result["step"][mask])
        x = result["step"][mask][order]
        score = result["score"][mask][order]
        health = result["health"][mask][order]
        alarm = pred[mask][order] == 1
        ax.plot(x, score, color="#111827", linewidth=1.1, label="Glow score")
        ax.axhline(threshold, color="#111827", linestyle="--", linewidth=1.0, label="threshold")
        if np.any(alarm):
            ax.scatter(x[alarm], score[alarm], s=45, facecolors="none", edgecolors="#dc2626", linewidths=1.2)
        ax2 = ax.twinx()
        ax2.plot(x, health, color="#059669", linewidth=1.0, alpha=0.75, label="health label")
        ax.set_title(f"Unit {int(unit)}")
        ax.set_ylabel("score")
        ax2.set_ylabel("RUL/VB/fault index")
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Time/order index")
    fig.tight_layout()
    fig.savefig(out_dir / "health_score_overlay.png", dpi=180)
    plt.close(fig)


def plot_multiscale_timeline(
    out_dir: Path,
    result: Dict[str, np.ndarray],
    max_units: int = 2,
) -> None:
    block_cols = sorted(k for k in result if k.startswith("block"))
    if not block_cols:
        return
    units = np.unique(result["unit"])
    if len(units) > max_units:
        anomaly_units = [u for u in units if np.any((result["unit"] == u) & (result["label"] == 1))]
        units = np.asarray((anomaly_units + units.tolist())[:max_units])
    fig, axes = plt.subplots(len(units), 1, figsize=(10, max(3.5, 3.0 * len(units))), sharex=False)
    if len(units) == 1:
        axes = [axes]
    for ax, unit in zip(axes, units):
        mask = result["unit"] == unit
        order = np.argsort(result["step"][mask])
        x = result["step"][mask][order]
        for col in block_cols:
            ax.plot(x, result[col][mask][order], linewidth=1.0, label=col.replace("_latent_nll", ""))
        ax.set_title(f"Unit {int(unit)} multiscale latent NLL")
        ax.set_ylabel("latent NLL")
        ax.grid(alpha=0.25)
        ax.legend(ncol=min(4, len(block_cols)), fontsize=8)
    axes[-1].set_xlabel("Time/order index")
    fig.tight_layout()
    fig.savefig(out_dir / "multiscale_block_scores.png", dpi=180)
    plt.close(fig)


def save_plots(out_dir: Path, result: Dict[str, np.ndarray], threshold: float, max_units: int) -> None:
    plot_score_histogram(out_dir, result, threshold)
    plot_score_timeline(out_dir, result, threshold, max_units=max_units)
    plot_score_scatter(out_dir, result, threshold, max_units=max_units)
    plot_score_health_scatter(out_dir, result, threshold)
    plot_health_overlay(out_dir, result, threshold, max_units=max_units)
    plot_multiscale_timeline(out_dir, result, max_units=min(max_units, 2))


def build_algae(args: argparse.Namespace) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    folder = Path(args.phm_root) / "1.+Algae+Raceway" / "CSV_Output"
    variables = [
        "chlorophyll_a",
        "density",
        "DIC",
        "nitrate",
        "oxygen",
        "pH",
        "phosphate",
        "salinity",
        "temperature",
        "irradiance",
    ]
    x_rows, y_rows, labels, units, steps, health, source_ids = [], [], [], [], [], [], []
    peaks: Dict[str, int] = {}
    source_id = 0
    for raceway in [1, 2, 3]:
        unit_name = f"Raceway_{raceway}"
        merged: Optional[pd.DataFrame] = None
        used_vars: List[str] = []
        for var in variables:
            path = folder / f"{unit_name}_{var}.csv"
            if not path.exists():
                continue
            raw = pd.read_csv(path)
            value_cols = [c for c in raw.columns if c != "time_days"]
            if not value_cols:
                continue
            raw = raw[np.isfinite(raw["time_days"]) & (raw["time_days"] >= 0)].copy()
            raw["day"] = np.floor(raw["time_days"]).astype(int)
            daily = raw.groupby("day")[value_cols[0]].mean().reset_index().rename(columns={value_cols[0]: var})
            merged = daily if merged is None else merged.merge(daily, on="day", how="outer")
            used_vars.append(var)
        if merged is None or "chlorophyll_a" not in merged.columns:
            continue
        merged = merged.sort_values("day")
        merged = merged.set_index("day").reindex(range(int(merged["day"].min()), int(merged["day"].max()) + 1))
        merged.index.name = "day"
        merged = merged.interpolate(limit_direction="both").reset_index()
        peak_day = int(merged.loc[merged["chlorophyll_a"].idxmax(), "day"])
        peaks[unit_name] = peak_day
        vals = merged[used_vars].to_numpy(dtype=np.float32).T
        for row_i, day in enumerate(merged["day"].to_numpy(dtype=float)):
            start = max(0, row_i - int(args.algae_history_days) + 1)
            segment = vals[:, start : row_i + 1]
            window = np.stack([resample_1d(ch, args.window) for ch in segment], axis=0)
            label = -1
            if day <= args.algae_normal_frac * peak_day:
                label = 0
            elif day >= peak_day + args.algae_decline_lag_days:
                label = 1
            x_rows.append(window)
            y_rows.append(repeat_condition([day / max(peak_day, 1.0), raceway], args.window))
            labels.append(label)
            units.append(raceway)
            steps.append(day)
            health.append(float(peak_day - day))
            source_ids.append(source_id)
            source_id += 1
    base = finalize_raw_split(x_rows, y_rows, labels, units, steps, health, source_ids, "algae")
    train_idx = np.where(base.label == 0)[0]
    meta = {
        "dataset": "algae",
        "path": str(folder),
        "protocol": "Raw daily environmental/biomass curves; train on early growth windows, anomaly is post-peak decline.",
        "signal_names": variables,
        "chlorophyll_peak_days": peaks,
    }
    return standardize_and_describe(base, train_idx, args, meta)


def build_composites(args: argparse.Namespace) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    folder = Path(args.phm_root) / "2. Composites"
    pzt_paths = sorted(folder.glob("L*_S*_F/PZT*/**/*.mat")) + sorted(folder.glob("L*_S*_F/PZT-data/*.mat"))
    # Deduplicate because some glob patterns overlap.
    pzt_paths = sorted({p.resolve() for p in pzt_paths})
    if args.composites_max_files > 0:
        pzt_paths = [pzt_paths[i] for i in bounded_even_indices(len(pzt_paths), args.composites_max_files)]
    x_rows, y_rows, labels, units, steps, health, source_ids = [], [], [], [], [], [], []
    unit_to_id: Dict[str, int] = {}
    max_cycle_by_unit: Dict[str, float] = {}
    raw_records: List[Tuple[Path, Any, str, float]] = []
    for path in pzt_paths:
        try:
            mat = loadmat(path, squeeze_me=True, struct_as_record=False)
            coupon = mat.get("coupon")
        except Exception:
            continue
        if coupon is None:
            continue
        unit = path.parent.parent.name
        cycle = safe_float(getattr(coupon, "cycles", np.nan))
        if not np.isfinite(cycle):
            m = re.search(r"_(\d+)_", path.name)
            cycle = float(m.group(1)) if m else np.nan
        if not np.isfinite(cycle):
            continue
        max_cycle_by_unit[unit] = max(max_cycle_by_unit.get(unit, 0.0), float(cycle))
        raw_records.append((path, coupon, unit, float(cycle)))
    inferred_max_channels = 0
    if args.composites_max_channels <= 0:
        for _, coupon, _, _ in raw_records:
            count = 0
            for item in np.ravel(getattr(coupon, "path_data", [])):
                if hasattr(item, "signal_sensor"):
                    count += 1
                if args.composites_include_actuator and hasattr(item, "signal_actuator"):
                    count += 1
            inferred_max_channels = max(inferred_max_channels, count)
    channel_target = int(args.composites_max_channels if args.composites_max_channels > 0 else inferred_max_channels)
    if channel_target <= 0:
        channel_target = 1
    for source_id, (path, coupon, unit, cycle) in enumerate(raw_records):
        max_cycle = max(max_cycle_by_unit.get(unit, cycle), 1.0)
        frac = cycle / max_cycle
        label = 0 if frac <= args.composites_normal_frac else (1 if frac >= args.composites_anomaly_frac else -1)
        channels: List[np.ndarray] = []
        for item in np.ravel(getattr(coupon, "path_data", [])):
            if hasattr(item, "signal_sensor"):
                channels.append(np.asarray(item.signal_sensor, dtype=np.float32).reshape(-1))
            if args.composites_include_actuator and hasattr(item, "signal_actuator"):
                channels.append(np.asarray(item.signal_actuator, dtype=np.float32).reshape(-1))
            if len(channels) >= channel_target:
                break
        window = channels_to_window(channels, args.window, channel_target)
        if window is None:
            continue
        unit_to_id.setdefault(unit, len(unit_to_id) + 1)
        x_rows.append(window)
        y_rows.append(repeat_condition([safe_float(getattr(coupon, "load", 0.0)), frac], args.window))
        labels.append(label)
        units.append(unit_to_id[unit])
        steps.append(cycle)
        health.append(max_cycle - cycle)
        source_ids.append(source_id)
    base = finalize_raw_split(x_rows, y_rows, labels, units, steps, health, source_ids, "composites")
    train_idx = np.where(base.label == 0)[0]
    meta = {
        "dataset": "composites",
        "path": str(folder),
        "protocol": "Raw PZT path_data waveform windows. By default all signal_sensor channels and actuator channels are retained; labels use cycle fraction within each specimen.",
        "max_cycle_by_unit": max_cycle_by_unit,
        "max_channels": int(channel_target),
        "include_actuator": bool(args.composites_include_actuator),
    }
    return standardize_and_describe(base, train_idx, args, meta)


def build_cmapss(args: argparse.Namespace) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    data_dir = Path(args.phm_root) / "6. Turbofan Engine Degradation Simulation Data Set"
    fd = args.cmapss_fd.upper()
    cols = ["unit", "cycle"] + [f"setting_{i}" for i in range(1, 4)] + [f"s{i}" for i in range(1, 22)]
    df = pd.read_csv(data_dir / f"train_{fd}.txt", sep=r"\s+", header=None).iloc[:, : len(cols)]
    df.columns = cols
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["rul"] = max_cycle - df["cycle"]
    x_cols = [f"s{i}" for i in range(1, 22)]
    y_cols = [f"setting_{i}" for i in range(1, 4)]
    x_rows, y_rows, labels, units, steps, health, source_ids = [], [], [], [], [], [], []
    source_id = 0
    for unit, sub in df.groupby("unit"):
        sub = sub.sort_values("cycle")
        if len(sub) < args.cmapss_min_cycles:
            continue
        max_rul = max(float(sub["rul"].max()), 1.0)
        values = sub[x_cols].to_numpy(dtype=np.float32).T
        conds = sub[y_cols].to_numpy(dtype=np.float32).T
        starts = np.arange(0, len(sub), max(1, args.cmapss_window_stride), dtype=np.int64)
        starts = starts[bounded_even_indices(len(starts), args.cmapss_max_windows_per_unit)]
        for start in starts:
            end = min(start + args.cmapss_history_cycles, len(sub))
            if end <= start:
                continue
            segment = values[:, start:end]
            cond_segment = conds[:, start:end]
            rul = float(sub["rul"].iloc[end - 1])
            frac = rul / max_rul
            label = 0 if frac >= args.cmapss_normal_frac else (1 if frac <= args.cmapss_anomaly_frac else -1)
            x_rows.append(np.stack([resample_1d(ch, args.window) for ch in segment], axis=0))
            y_rows.append(np.stack([resample_1d(ch, args.window) for ch in cond_segment], axis=0))
            labels.append(label)
            units.append(int(unit))
            steps.append(float(sub["cycle"].iloc[end - 1]))
            health.append(rul)
            source_ids.append(source_id)
            source_id += 1
    base = finalize_raw_split(x_rows, y_rows, labels, units, steps, health, source_ids, f"cmapss_{fd.lower()}")
    train_idx = np.where(base.label == 0)[0]
    meta = {
        "dataset": f"cmapss_{fd.lower()}",
        "path": str(data_dir),
        "protocol": "Raw C-MAPSS sensor history windows from train split; train on high relative RUL.",
        "fd": fd,
        "x_names": x_cols,
        "condition_names": y_cols,
    }
    return standardize_and_describe(base, train_idx, args, meta)


def _cmapss_split_from_dataframe(
    df: pd.DataFrame,
    fd: str,
    args: argparse.Namespace,
    dataset_name: str,
    source_path: str,
) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["rul"] = max_cycle - df["cycle"]
    x_cols = [f"s{i}" for i in range(1, 22)]
    y_cols = [f"setting_{i}" for i in range(1, 4)]
    x_rows, y_rows, labels, units, steps, health, source_ids = [], [], [], [], [], [], []
    source_id = 0
    for unit, sub in df.groupby("unit"):
        sub = sub.sort_values("cycle")
        if len(sub) < args.cmapss_min_cycles:
            continue
        max_rul = max(float(sub["rul"].max()), 1.0)
        values = sub[x_cols].to_numpy(dtype=np.float32).T
        conds = sub[y_cols].to_numpy(dtype=np.float32).T
        starts = np.arange(0, len(sub), max(1, args.cmapss_window_stride), dtype=np.int64)
        starts = starts[bounded_even_indices(len(starts), args.cmapss_max_windows_per_unit)]
        for start in starts:
            end = min(start + args.cmapss_history_cycles, len(sub))
            if end <= start:
                continue
            segment = values[:, start:end]
            cond_segment = conds[:, start:end]
            rul = float(sub["rul"].iloc[end - 1])
            frac = rul / max_rul
            label = 0 if frac >= args.cmapss_normal_frac else (1 if frac <= args.cmapss_anomaly_frac else -1)
            x_rows.append(np.stack([resample_1d(ch, args.window) for ch in segment], axis=0))
            y_rows.append(np.stack([resample_1d(ch, args.window) for ch in cond_segment], axis=0))
            labels.append(label)
            units.append(int(unit))
            steps.append(float(sub["cycle"].iloc[end - 1]))
            health.append(rul)
            source_ids.append(source_id)
            source_id += 1
    base = finalize_raw_split(x_rows, y_rows, labels, units, steps, health, source_ids, dataset_name)
    train_idx = np.where(base.label == 0)[0]
    meta = {
        "dataset": dataset_name,
        "path": source_path,
        "protocol": "Raw PHM08/C-MAPSS sensor history windows from challenge train split; train on high relative RUL.",
        "fd": fd,
        "x_names": x_cols,
        "condition_names": y_cols,
    }
    return standardize_and_describe(base, train_idx, args, meta)


def build_phm08(args: argparse.Namespace) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    fd = args.phm08_fd.upper()
    zip_path = Path(args.new_pcoe_root) / "07. PHM08 Challenge" / "CMAPSSData.zip"
    cols = ["unit", "cycle"] + [f"setting_{i}" for i in range(1, 4)] + [f"s{i}" for i in range(1, 22)]
    with zipfile.ZipFile(zip_path) as z:
        with z.open(f"train_{fd}.txt") as f:
            df = pd.read_csv(f, sep=r"\s+", header=None).iloc[:, : len(cols)]
    df.columns = cols
    return _cmapss_split_from_dataframe(
        df,
        fd,
        args,
        f"phm08_{fd.lower()}",
        str(zip_path),
    )


def build_nasa_battery(args: argparse.Namespace) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    folder = Path(args.phm_root) / "5. Battery Data Set"
    mat_paths = sorted(folder.glob("B*.mat"))
    if args.battery_max_units > 0:
        mat_paths = mat_paths[: args.battery_max_units]
    return build_battery_from_mat_paths(args, mat_paths, "battery_nasa", reference_only=False)


def build_randomized_battery(args: argparse.Namespace) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    folder = Path(args.phm_root) / "11. Randomized Battery Usage Data Set"
    mat_paths = sorted(folder.rglob("data/Matlab/RW*.mat"), key=lambda p: int(re.search(r"RW(\d+)", p.stem).group(1)))
    if args.random_battery_max_files > 0:
        mat_paths = mat_paths[: args.random_battery_max_files]
    return build_battery_from_mat_paths(args, mat_paths, "battery_randomized", reference_only=True)


def build_battery_from_mat_paths(
    args: argparse.Namespace,
    mat_paths: Sequence[Path],
    dataset_name: str,
    reference_only: bool,
) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    x_rows, y_rows, labels, units, steps, health, source_ids = [], [], [], [], [], [], []
    signal_names: List[str] = []
    condition_names: List[str] = []
    source_id = 0
    zero_charge_dynamic: Dict[str, np.ndarray] = {
        "charge_voltage_measured": np.zeros(1, dtype=np.float32),
        "charge_current_measured": np.zeros(1, dtype=np.float32),
        "charge_temperature_measured": np.zeros(1, dtype=np.float32),
        "charge_current_charge": np.zeros(1, dtype=np.float32),
        "charge_voltage_charge": np.zeros(1, dtype=np.float32),
        "charge_elapsed_time_s": np.zeros(1, dtype=np.float32),
    }
    zero_cycle_constants: Dict[str, float] = {
        "charge_duration_s": 0.0,
        "charge_mean_voltage": 0.0,
        "charge_mean_current_abs": 0.0,
        "charge_mean_temperature": 0.0,
        "charge_temperature_rise": 0.0,
        "impedance_Re": 0.0,
        "impedance_Rct": 0.0,
        "impedance_battery_impedance_abs_mean": 0.0,
        "impedance_rectified_impedance_abs_mean": 0.0,
    }
    for unit_id, mat_path in enumerate(mat_paths, start=1):
        try:
            mat = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
        except Exception:
            continue
        rows: List[Dict[str, Any]] = []
        if reference_only:
            data = mat.get("data")
            steps_arr = np.ravel(getattr(data, "step", []))
            history = {
                "usage_total_steps": 0.0,
                "usage_discharge_steps": 0.0,
                "usage_charge_steps": 0.0,
                "usage_rest_steps": 0.0,
                "usage_total_duration_s": 0.0,
                "usage_discharge_throughput_ah": 0.0,
                "usage_charge_throughput_ah": 0.0,
                "usage_voltage_mean_running": 0.0,
                "usage_current_abs_mean_running": 0.0,
                "usage_temperature_mean_running": 0.0,
            }
            for step in steps_arr:
                time = np.asarray(getattr(step, "relativeTime", []), dtype=np.float32).reshape(-1)
                current = np.asarray(getattr(step, "current", []), dtype=np.float32).reshape(-1)
                voltage = np.asarray(getattr(step, "voltage", []), dtype=np.float32).reshape(-1)
                temp = np.asarray(getattr(step, "temperature", []), dtype=np.float32).reshape(-1)
                if min(len(time), len(current), len(voltage), len(temp)) < 3:
                    continue
                step_type = str(getattr(step, "type", "")).upper()
                n = min(len(time), len(current), len(voltage), len(temp))
                duration = float(max(_battery_time_axis(time, n)[-1], 0.0))
                throughput = float(abs(np.trapz(current[:n], time[:n])) / 3600.0)
                history["usage_total_steps"] += 1.0
                history["usage_total_duration_s"] += duration
                if step_type == "D":
                    history["usage_discharge_steps"] += 1.0
                    history["usage_discharge_throughput_ah"] += throughput
                elif step_type == "C":
                    history["usage_charge_steps"] += 1.0
                    history["usage_charge_throughput_ah"] += throughput
                elif step_type == "R":
                    history["usage_rest_steps"] += 1.0
                alpha = 1.0 / max(history["usage_total_steps"], 1.0)
                history["usage_voltage_mean_running"] = (1.0 - alpha) * history["usage_voltage_mean_running"] + alpha * float(np.nanmean(voltage[:n]))
                history["usage_current_abs_mean_running"] = (1.0 - alpha) * history["usage_current_abs_mean_running"] + alpha * float(np.nanmean(np.abs(current[:n])))
                history["usage_temperature_mean_running"] = (1.0 - alpha) * history["usage_temperature_mean_running"] + alpha * float(np.nanmean(temp[:n]))
                if step_type != "D" or "reference discharge" not in str(getattr(step, "comment", "")).lower():
                    continue
                capacity = throughput
                rows.append(
                    {
                        "cycle_idx": len(rows),
                        "capacity": capacity,
                        "voltage": voltage,
                        "current": current,
                        "temperature": temp,
                        "time": time,
                        "ambient": 0.0,
                        "current_load": None,
                        "voltage_load": None,
                        "extra_dynamic": dict(zero_charge_dynamic),
                        "extra_constants": {**zero_cycle_constants, **history},
                    }
                )
        else:
            key = next((k for k in mat if not k.startswith("__")), None)
            if key is None:
                continue
            cycles = np.ravel(getattr(mat[key], "cycle", []))
            last_charge_dynamic = dict(zero_charge_dynamic)
            last_cycle_constants = dict(zero_cycle_constants)
            for cyc in cycles:
                cycle_type = str(getattr(cyc, "type", "")).lower()
                data = getattr(cyc, "data", None)
                if data is None:
                    continue
                if cycle_type == "charge":
                    cv = np.asarray(getattr(data, "Voltage_measured", []), dtype=np.float32).reshape(-1)
                    ci = np.asarray(getattr(data, "Current_measured", []), dtype=np.float32).reshape(-1)
                    ct = np.asarray(getattr(data, "Temperature_measured", []), dtype=np.float32).reshape(-1)
                    ctime = np.asarray(getattr(data, "Time", []), dtype=np.float32).reshape(-1)
                    ccur = np.asarray(getattr(data, "Current_charge", []), dtype=np.float32).reshape(-1)
                    cvolt = np.asarray(getattr(data, "Voltage_charge", []), dtype=np.float32).reshape(-1)
                    n_charge = min(len(cv), len(ci), len(ct))
                    if n_charge >= 3:
                        t_charge = _battery_time_axis(ctime, n_charge)
                        last_charge_dynamic = {
                            "charge_voltage_measured": cv[:n_charge],
                            "charge_current_measured": ci[:n_charge],
                            "charge_temperature_measured": ct[:n_charge],
                            "charge_current_charge": ccur[:n_charge] if len(ccur) >= n_charge else np.zeros(n_charge, dtype=np.float32),
                            "charge_voltage_charge": cvolt[:n_charge] if len(cvolt) >= n_charge else np.zeros(n_charge, dtype=np.float32),
                            "charge_elapsed_time_s": t_charge,
                        }
                        last_cycle_constants.update(
                            {
                                "charge_duration_s": float(max(t_charge[-1], 0.0)),
                                "charge_mean_voltage": float(np.nanmean(cv[:n_charge])),
                                "charge_mean_current_abs": float(np.nanmean(np.abs(ci[:n_charge]))),
                                "charge_mean_temperature": float(np.nanmean(ct[:n_charge])),
                                "charge_temperature_rise": float(ct[n_charge - 1] - ct[0]),
                            }
                        )
                    continue
                if cycle_type == "impedance":
                    last_cycle_constants.update(
                        {
                            "impedance_Re": _safe_real_summary(getattr(data, "Re", 0.0)),
                            "impedance_Rct": _safe_real_summary(getattr(data, "Rct", 0.0)),
                            "impedance_battery_impedance_abs_mean": _safe_real_summary(getattr(data, "Battery_impedance", 0.0)),
                            "impedance_rectified_impedance_abs_mean": _safe_real_summary(getattr(data, "Rectified_impedance", 0.0)),
                        }
                    )
                    continue
                if cycle_type != "discharge":
                    continue
                voltage = np.asarray(getattr(data, "Voltage_measured", []), dtype=np.float32).reshape(-1)
                current = np.asarray(getattr(data, "Current_measured", []), dtype=np.float32).reshape(-1)
                temp = np.asarray(getattr(data, "Temperature_measured", []), dtype=np.float32).reshape(-1)
                time = np.asarray(getattr(data, "Time", []), dtype=np.float32).reshape(-1)
                current_load = np.asarray(getattr(data, "Current_load", []), dtype=np.float32).reshape(-1)
                voltage_load = np.asarray(getattr(data, "Voltage_load", []), dtype=np.float32).reshape(-1)
                cap = safe_float(getattr(data, "Capacity", np.nan))
                if min(len(voltage), len(current), len(temp)) < 3 or not np.isfinite(cap):
                    continue
                rows.append(
                    {
                        "cycle_idx": len(rows),
                        "capacity": cap,
                        "voltage": voltage,
                        "current": current,
                        "temperature": temp,
                        "time": time,
                        "ambient": safe_float(getattr(cyc, "ambient_temperature", 0.0)),
                        "current_load": current_load if current_load.size else None,
                        "voltage_load": voltage_load if voltage_load.size else None,
                        "extra_dynamic": dict(last_charge_dynamic),
                        "extra_constants": dict(last_cycle_constants),
                    }
                )
        if len(rows) < 5:
            continue
        first_cap = rows[0]["capacity"]
        for row in rows:
            cycle_idx = int(row["cycle_idx"])
            cap = float(row["capacity"])
            ambient = float(row["ambient"])
            soh = cap / max(first_cap, 1e-8)
            label = 0 if soh >= args.battery_normal_soh else (1 if soh <= args.battery_anomaly_soh else -1)
            try:
                window, names, cond, cond_names = battery_enriched_window(
                    voltage=row["voltage"],
                    current=row["current"],
                    temperature=row["temperature"],
                    time=row["time"],
                    capacity_ah=cap,
                    first_capacity_ah=first_cap,
                    cycle_frac=cycle_idx / max(len(rows) - 1, 1),
                    ambient=ambient,
                    window=args.window,
                    current_load=row.get("current_load"),
                    voltage_load=row.get("voltage_load"),
                    extra_dynamic=row.get("extra_dynamic"),
                    extra_constants=row.get("extra_constants"),
                )
            except Exception:
                continue
            if not signal_names:
                signal_names = names
                condition_names = cond_names
            x_rows.append(window)
            y_rows.append(cond)
            labels.append(label)
            units.append(unit_id)
            steps.append(float(cycle_idx))
            health.append(float(soh))
            source_ids.append(source_id)
            source_id += 1
    base = finalize_raw_split(x_rows, y_rows, labels, units, steps, health, source_ids, dataset_name)
    train_idx = np.where(base.label == 0)[0]
    meta = {
        "dataset": dataset_name,
        "path": str(Path(mat_paths[0]).parent if mat_paths else ""),
        "protocol": (
            "Battery-specific enriched representation. Inputs include raw discharge V/I/T/load/time curves, "
            "cumulative discharged capacity, voltage-domain Q(V), dQ/dV, dV/dQ, capacity/SOH/duration, "
            "voltage plateau duration/capacity statistics, latest charge waveforms/summaries, latest impedance summaries, "
            "and cycle-level constants. Train on high-SOH curves."
        ),
        "battery_normal_soh": float(args.battery_normal_soh),
        "battery_anomaly_soh": float(args.battery_anomaly_soh),
        "capacity_used_as_input": True,
        "signal_names": signal_names,
        "condition_names": condition_names,
    }
    return standardize_and_describe(base, train_idx, args, meta)


def build_capacitor(args: argparse.Namespace) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    folder = Path(args.phm_root) / "12. Capacitor Electrical Stress"
    paths = sorted(folder.glob("ES*.mat"))
    x_rows, y_rows, labels, units, steps, health, source_ids = [], [], [], [], [], [], []
    unit_id = 0
    source_id = 0
    for path in paths:
        stress = safe_float(re.search(r"ES(\d+)", path.stem).group(1) if re.search(r"ES(\d+)", path.stem) else np.nan)
        try:
            h5 = h5py.File(path, "r")
        except Exception:
            continue
        with h5:
            td = h5[path.stem]["Transient_Data"]
            cells = [k for k in td.keys() if re.match(r"ES\d+C\d+", k)]
            if args.capacitor_max_cells_per_file > 0:
                cells = cells[: args.capacitor_max_cells_per_file]
            for cell in cells:
                group = td[cell]
                if "VL" not in group or "VO" not in group:
                    continue
                unit_id += 1
                vl, vo = group["VL"], group["VO"]
                n = vl.shape[0]
                if args.capacitor_samples_per_cell <= 0:
                    group_size = max(1, int(args.capacitor_transient_group_size))
                    starts = np.arange(0, n, group_size, dtype=np.int64)
                    for start in starts:
                        end = min(start + group_size, n)
                        frac = ((start + end - 1) / 2.0) / max(n - 1, 1)
                        label = 0 if frac <= args.capacitor_normal_frac else (1 if frac >= args.capacitor_anomaly_frac else -1)
                        vl_block = np.asarray(vl[start:end, :], dtype=np.float32)
                        vo_block = np.asarray(vo[start:end, :], dtype=np.float32)
                        channels = [
                            np.nanmean(vl_block, axis=0),
                            np.nanstd(vl_block, axis=0),
                            np.nanmin(vl_block, axis=0),
                            np.nanmax(vl_block, axis=0),
                            np.nanmean(vo_block, axis=0),
                            np.nanstd(vo_block, axis=0),
                            np.nanmin(vo_block, axis=0),
                            np.nanmax(vo_block, axis=0),
                        ]
                        window = channels_to_window(channels, args.window, 8)
                        if window is None:
                            continue
                        x_rows.append(window)
                        y_rows.append(repeat_condition([stress, frac], args.window))
                        labels.append(label)
                        units.append(unit_id)
                        steps.append(float((start + end - 1) / 2.0))
                        health.append(float(frac))
                        source_ids.append(source_id)
                        source_id += 1
                else:
                    idxs = bounded_even_indices(n, args.capacitor_samples_per_cell)
                    for idx in idxs:
                        frac = idx / max(n - 1, 1)
                        label = 0 if frac <= args.capacitor_normal_frac else (1 if frac >= args.capacitor_anomaly_frac else -1)
                        window = channels_to_window([np.asarray(vl[idx, :]), np.asarray(vo[idx, :])], args.window, 2)
                        if window is None:
                            continue
                        x_rows.append(window)
                        y_rows.append(repeat_condition([stress, frac], args.window))
                        labels.append(label)
                        units.append(unit_id)
                        steps.append(float(idx))
                        health.append(float(frac))
                        source_ids.append(source_id)
                        source_id += 1
    base = finalize_raw_split(x_rows, y_rows, labels, units, steps, health, source_ids, "capacitor")
    train_idx = np.where(base.label == 0)[0]
    meta = {
        "dataset": "capacitor",
        "path": str(folder),
        "protocol": "Raw capacitor transient VL/VO curves. In full-input mode every transient row contributes through contiguous grouped VL/VO mean/std/min/max curves; labels are early-vs-late stress trajectory stages.",
        "signal_names": ["VL_mean", "VL_std", "VL_min", "VL_max", "VO_mean", "VO_std", "VO_min", "VO_max"] if args.capacitor_samples_per_cell <= 0 else ["VL", "VO"],
        "transient_group_size": int(args.capacitor_transient_group_size) if args.capacitor_samples_per_cell <= 0 else None,
    }
    return standardize_and_describe(base, train_idx, args, meta)


def build_igbt(args: argparse.Namespace) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    folder = (
        Path(args.phm_root)
        / "8. IGBT Accelerated Aging"
        / "IGBTAgingData_04022009"
        / "Data"
        / "Thermal Overstress Aging with Square Signal at gate and SMU data"
        / "Aging Data"
    )
    grouped: Dict[str, List[Path]] = {}
    for path in sorted(folder.rglob("*.mat")):
        m = re.search(r"Device\s*(\d+)", str(path.parent))
        unit = f"Device_{m.group(1)}" if m else path.parent.name
        grouped.setdefault(unit, []).append(path)
    x_rows, y_rows, labels, units, steps, health, source_ids = [], [], [], [], [], [], []
    source_id = 0
    for unit_id, (unit, paths) in enumerate(sorted(grouped.items()), start=1):
        paths = sorted(paths)
        if args.igbt_max_files_per_device > 0:
            paths = [paths[i] for i in bounded_even_indices(len(paths), args.igbt_max_files_per_device)]
        for file_pos, path in enumerate(paths):
            try:
                measurement = loadmat(path, squeeze_me=True, struct_as_record=False).get("measurement")
            except Exception:
                continue
            trans = np.ravel(getattr(measurement, "transient", []))
            if args.igbt_max_transients_per_file > 0:
                trans = trans[bounded_even_indices(len(trans), args.igbt_max_transients_per_file)]
            frac = file_pos / max(len(paths) - 1, 1)
            label = 0 if frac <= args.device_normal_frac else (1 if frac >= args.device_anomaly_frac else -1)
            for item in trans:
                channels = mat_numeric_channels(getattr(item, "timeDomain", None), min_len=32, max_channels=4)
                window = channels_to_window(channels, args.window, 4)
                if window is None:
                    continue
                x_rows.append(window)
                y_rows.append(repeat_condition([frac], args.window))
                labels.append(label)
                units.append(unit_id)
                steps.append(float(file_pos))
                health.append(float(frac))
                source_ids.append(source_id)
                source_id += 1
    base = finalize_raw_split(x_rows, y_rows, labels, units, steps, health, source_ids, "igbt")
    train_idx = np.where(base.label == 0)[0]
    meta = {
        "dataset": "igbt",
        "path": str(folder),
        "protocol": "Raw IGBT transient time-domain waveforms. Labels are early-vs-late aging files per device.",
        "signal_names": ["gateSignalVoltage", "gateEmitterVoltage", "collectorEmitterVoltage", "collectorEmitterCurrentSignal"],
    }
    return standardize_and_describe(base, train_idx, args, meta)


def build_mosfet(args: argparse.Namespace) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    zip_path = Path(args.phm_root) / "13. MOSFET Thermal Overstress Aging" / "MOSFET_Thermal_Overstress_Aging_v0.zip"
    grouped: Dict[str, List[Tuple[int, str]]] = {}
    with zipfile.ZipFile(zip_path) as zf:
        names = sorted([n for n in zf.namelist() if n.endswith(".mat")])
        if args.mosfet_max_files > 0:
            names = names[: args.mosfet_max_files]
        for name in names:
            m = re.search(r"Test_(\d+)_run_(\d+)", name)
            if not m:
                continue
            grouped.setdefault(f"Test_{m.group(1)}", []).append((int(m.group(2)), name))
        x_rows, y_rows, labels, units, steps, health, source_ids = [], [], [], [], [], [], []
        source_id = 0
        for unit_id, (unit, items) in enumerate(sorted(grouped.items()), start=1):
            items = sorted(items)
            max_run = max(run for run, _ in items)
            for run, name in items:
                frac = (run - 1) / max(max_run - 1, 1)
                label = 0 if frac <= args.device_normal_frac else (1 if frac >= args.device_anomaly_frac else -1)
                try:
                    measurement = loadmat(io.BytesIO(zf.read(name)), squeeze_me=True, struct_as_record=False).get("measurement")
                except Exception:
                    continue
                trans = np.ravel(getattr(measurement, "transient", []))
                if args.mosfet_max_transients_per_file > 0:
                    trans = trans[bounded_even_indices(len(trans), args.mosfet_max_transients_per_file)]
                grouped_windows = grouped_transient_stat_windows(
                    list(trans),
                    window=args.window,
                    base_channels=4,
                    group_size=args.mosfet_transient_group_size,
                )
                for group_id, window in enumerate(grouped_windows):
                    x_rows.append(window)
                    y_rows.append(repeat_condition([frac], args.window))
                    labels.append(label)
                    units.append(unit_id)
                    steps.append(float(run) + group_id / max(len(grouped_windows), 1))
                    health.append(float(frac))
                    source_ids.append(source_id)
                    source_id += 1
    base = finalize_raw_split(x_rows, y_rows, labels, units, steps, health, source_ids, "mosfet")
    train_idx = np.where(base.label == 0)[0]
    meta = {
        "dataset": "mosfet",
        "path": str(zip_path),
        "protocol": "Raw MOSFET transient time-domain waveforms from zip. In full-input mode every transient contributes through grouped mean/std/min/max waveform channels. Labels are first-vs-final run stages per test.",
        "signal_names": [
            f"{stat}_{name}"
            for stat in ["mean", "std", "min", "max", "rms", "span"]
            for name in ["gateSignalVoltage", "gateSourceVoltage", "drainSourceVoltage", "drainCurrent"]
        ],
        "transient_group_size": int(args.mosfet_transient_group_size),
    }
    return standardize_and_describe(base, train_idx, args, meta)


def build_hirf(args: argparse.Namespace) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    folder = Path(args.phm_root) / "15. HIRF Battery Data Set"
    paths = sorted(folder.glob("HIRF*.mat"), key=lambda p: int(re.search(r"\d+", p.stem).group(0)))
    if args.hirf_max_files > 0:
        paths = paths[: args.hirf_max_files]
    x_rows, y_rows, labels, units, steps, health, source_ids = [], [], [], [], [], [], []
    fields_used: Optional[List[str]] = None
    source_id = 0
    for unit_id, path in enumerate(paths, start=1):
        try:
            data = loadmat(path, squeeze_me=True, struct_as_record=False)["data"]
        except Exception:
            continue
        t = np.asarray(getattr(data, "t", []), dtype=np.float32).reshape(-1)
        if t.size < 10:
            continue
        fields = []
        for f in getattr(data, "_fieldnames", []):
            if f == "t":
                continue
            try:
                arr = np.asarray(getattr(data, f), dtype=np.float32).reshape(-1)
            except Exception:
                continue
            if arr.size == t.size and np.isfinite(arr).mean() > 0.50:
                fields.append(f)
        if args.hirf_max_channels > 0:
            fields = fields[: args.hirf_max_channels]
        fields_used = fields
        n = len(t)
        if args.hirf_windows_per_file <= 0:
            win = min(max(args.window, 32), n)
            starts = np.arange(0, max(n - win + 1, 1), win, dtype=np.int64)
            tail = max(n - win, 0)
            if starts.size == 0 or starts[-1] != tail:
                starts = np.unique(np.append(starts, tail)).astype(np.int64)
        else:
            win = max(32, n // max(args.hirf_windows_per_file, 1))
            starts = np.linspace(0, max(n - win, 0), args.hirf_windows_per_file).round().astype(int)
        for start in starts:
            end = min(start + win, n)
            frac = float(np.mean(t[start:end]) / max(t[-1], 1e-9))
            label = 0 if frac <= args.hirf_normal_frac else (1 if frac >= args.hirf_anomaly_frac else -1)
            channels = [np.asarray(getattr(data, f), dtype=np.float32).reshape(-1)[start:end] for f in fields]
            window = channels_to_window(channels, args.window, len(fields))
            if window is None:
                continue
            x_rows.append(window)
            y_rows.append(repeat_condition([frac], args.window))
            labels.append(label)
            units.append(unit_id)
            steps.append(float(np.mean(t[start:end])))
            health.append(float(1.0 - frac))
            source_ids.append(source_id)
            source_id += 1
    base = finalize_raw_split(x_rows, y_rows, labels, units, steps, health, source_ids, "hirf")
    train_idx = np.where(base.label == 0)[0]
    meta = {
        "dataset": "hirf",
        "path": str(folder),
        "protocol": "Raw HIRF aircraft/battery time-series windows. Labels are early-vs-late flight stages.",
        "signal_names": fields_used or [],
    }
    return standardize_and_describe(base, train_idx, args, meta)


def _nested_zip_bytes(outer_zip: Path, member_name: str) -> bytes:
    with zipfile.ZipFile(outer_zip) as zf:
        return zf.read(member_name)


def build_femto_bearing(args: argparse.Namespace) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    outer = Path(args.new_pcoe_root) / "10. FEMTO Bearing" / "10. FEMTO Bearing.zip"
    inner_bytes = _nested_zip_bytes(outer, "10. FEMTO Bearing/FEMTOBearingDataSet.zip")
    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as top_zip:
        training_bytes = top_zip.read("Training_set.zip")

    x_rows, y_rows, labels, units, steps, health, source_ids = [], [], [], [], [], [], []
    unit_to_id: Dict[str, int] = {}
    source_id = 0
    with zipfile.ZipFile(io.BytesIO(training_bytes)) as zf:
        files = sorted([n for n in zf.namelist() if n.endswith(".csv") and "/acc_" in n])
        grouped: Dict[str, List[str]] = {}
        for name in files:
            parts = name.split("/")
            if len(parts) >= 3:
                grouped.setdefault(parts[-2], []).append(name)
        for unit_name, names in sorted(grouped.items()):
            unit_id = unit_to_id.setdefault(unit_name, len(unit_to_id) + 1)
            names = sorted(names)
            if args.femto_max_files_per_bearing > 0:
                names = [names[i] for i in bounded_even_indices(len(names), args.femto_max_files_per_bearing)]
            denom = max(len(names) - 1, 1)
            for file_pos, name in enumerate(names):
                frac = file_pos / denom
                label = 0 if frac <= args.femto_normal_frac else (1 if frac >= args.femto_anomaly_frac else -1)
                try:
                    arr = np.loadtxt(io.BytesIO(zf.read(name)), delimiter=",", dtype=np.float32)
                except Exception:
                    continue
                if arr.ndim == 1:
                    arr = arr.reshape(-1, 1)
                if arr.shape[1] < 2:
                    continue
                sig = arr[:, -2:].T
                x_rows.append(np.stack([resample_1d(ch, args.window) for ch in sig], axis=0))
                y_rows.append(repeat_condition([unit_id, frac], args.window))
                labels.append(label)
                units.append(unit_id)
                steps.append(float(file_pos + 1))
                health.append(float(1.0 - frac))
                source_ids.append(source_id)
                source_id += 1
    base = finalize_raw_split(x_rows, y_rows, labels, units, steps, health, source_ids, "femto_bearing")
    train_idx = np.where(base.label == 0)[0]
    meta = {
        "dataset": "femto_bearing",
        "path": str(outer),
        "protocol": "FEMTO raw acceleration snapshots from Training_set; train on early life and evaluate late-life windows as anomalies.",
        "signal_names": ["horizontal_acc", "vertical_acc"],
        "condition_names": ["bearing_id", "relative_life_fraction"],
    }
    return standardize_and_describe(base, train_idx, args, meta)


def build_capacitor2(args: argparse.Namespace) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    zip_path = Path(args.new_pcoe_root) / "14. Capacitor Electrical Stress-2" / "14. Capacitor Electrical Stress - 2.zip"
    with zipfile.ZipFile(zip_path) as zf:
        mat = loadmat(io.BytesIO(zf.read("14. Capacitor Electrical Stress - 2/EOS_DataSet.mat")), squeeze_me=True, struct_as_record=False)
    aging = np.asarray(mat["aging_time"], dtype=np.float32).reshape(-1)
    esr = np.asarray(mat["ESR"], dtype=np.float32)
    cap = np.asarray(mat["C"], dtype=np.float32)
    x_rows, y_rows, labels, units, steps, health, source_ids = [], [], [], [], [], [], []
    source_id = 0
    n_time, n_cell = esr.shape
    denom = max(n_time - 1, 1)
    for cell in range(n_cell):
        for t_idx in range(n_time):
            frac = t_idx / denom
            label = 0 if frac <= args.capacitor2_normal_frac else (1 if frac >= args.capacitor2_anomaly_frac else -1)
            seg_esr = esr[: t_idx + 1, cell]
            seg_cap = cap[: t_idx + 1, cell]
            window = np.stack([resample_1d(seg_esr, args.window), resample_1d(seg_cap, args.window)], axis=0)
            x_rows.append(window)
            y_rows.append(repeat_condition([cell + 1, frac], args.window))
            labels.append(label)
            units.append(cell + 1)
            steps.append(float(aging[t_idx]))
            health.append(float(1.0 - frac))
            source_ids.append(source_id)
            source_id += 1
    base = finalize_raw_split(x_rows, y_rows, labels, units, steps, health, source_ids, "capacitor2")
    train_idx = np.where(base.label == 0)[0]
    meta = {
        "dataset": "capacitor2",
        "path": str(zip_path),
        "protocol": "EOS_DataSet ESR/C raw aging curves; train on early aging time and evaluate late aging time.",
        "signal_names": ["ESR", "capacitance"],
        "condition_names": ["cell_id", "relative_aging_time"],
    }
    return standardize_and_describe(base, train_idx, args, meta)


def _step_channels_from_satellite_record(rec: Any) -> Optional[Tuple[List[np.ndarray], List[str]]]:
    channels: List[np.ndarray] = []
    names: List[str] = []
    fields = list(getattr(rec, "_fieldnames", []))
    if not fields:
        fields = ["voltage", "current", "temperature", "capacity", "energy"]
    for field in fields:
        if not hasattr(rec, field):
            continue
        try:
            arr = np.asarray(getattr(rec, field), dtype=np.float32).reshape(-1)
        except Exception:
            continue
        if arr.size >= 2 and np.isfinite(arr).mean() > 0.8:
            channels.append(arr)
            names.append(field)
    if not channels:
        return None
    return channels, names


def build_satellite_power(args: argparse.Namespace) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    zip_path = Path(args.new_pcoe_root) / "16. Small Satellite Power Simulation" / "16. Small Satellite Power Simulation Data Set.zip"
    x_rows, y_rows, labels, units, steps, health, source_ids = [], [], [], [], [], [], []
    type_map = {"R": 0.0, "D": 1.0, "C": 2.0}
    source_id = 0
    channel_target: Optional[int] = None
    signal_names: List[str] = []
    with zipfile.ZipFile(zip_path) as zf:
        mat_names = [n for n in zf.namelist() if n.endswith(".mat")]
        for unit_id, name in enumerate(sorted(mat_names), start=1):
            mat = loadmat(io.BytesIO(zf.read(name)), squeeze_me=True, struct_as_record=False)
            steps_arr = np.ravel(getattr(mat["data"], "step", []))
            if args.satellite_max_steps_per_file > 0 and len(steps_arr) > args.satellite_max_steps_per_file:
                steps_arr = steps_arr[bounded_even_indices(len(steps_arr), args.satellite_max_steps_per_file)]
            denom = max(len(steps_arr) - 1, 1)
            for pos, rec in enumerate(steps_arr):
                sig_info = _step_channels_from_satellite_record(rec)
                if sig_info is None:
                    continue
                channels, names = sig_info
                if channel_target is None:
                    channel_target = len(channels)
                    signal_names = names
                frac = pos / denom
                label = 0 if frac <= args.satellite_normal_frac else (1 if frac >= args.satellite_anomaly_frac else -1)
                window = channels_to_window(channels, args.window, int(channel_target))
                if window is None:
                    continue
                rec_type = type_map.get(str(getattr(rec, "type", "")), 3.0)
                cycle = safe_float(getattr(rec, "cycle", pos), default=float(pos))
                x_rows.append(window)
                y_rows.append(repeat_condition([unit_id, rec_type, frac], args.window))
                labels.append(label)
                units.append(unit_id)
                steps.append(float(cycle))
                health.append(float(1.0 - frac))
                source_ids.append(source_id)
                source_id += 1
    base = finalize_raw_split(x_rows, y_rows, labels, units, steps, health, source_ids, "satellite_power")
    train_idx = np.where(base.label == 0)[0]
    meta = {
        "dataset": "satellite_power",
        "path": str(zip_path),
        "protocol": "Small satellite power simulation step-level raw voltage/current/temperature/capacity/energy windows.",
        "signal_names": signal_names,
        "condition_names": ["pack_id", "mode_type", "relative_step"],
    }
    return standardize_and_describe(base, train_idx, args, meta)


def build_aluminum_lap_joint(args: argparse.Namespace) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    outer = Path(args.new_pcoe_root) / "18. Fatigue Crack Growth in Aluminum Lap Joint" / "18. Fatigue Crack Growth in Aluminum Lap Joint.zip"
    inner_bytes = _nested_zip_bytes(outer, "18. Fatigue Crack Growth in Aluminum Lap Joint/PHMDC2019_Data.zip")
    x_rows, y_rows, labels, units, steps, health, source_ids = [], [], [], [], [], [], []
    records: List[Tuple[str, float, str, str]] = []
    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as zf:
        signal1 = sorted([n for n in zf.namelist() if n.endswith("signal_1.csv") and "__MACOSX" not in n])
        if args.lapjoint_max_records > 0 and len(signal1) > args.lapjoint_max_records:
            signal1 = [signal1[i] for i in bounded_even_indices(len(signal1), args.lapjoint_max_records)]
        for s1 in signal1:
            s2 = s1.replace("signal_1.csv", "signal_2.csv")
            if s2 not in zf.namelist():
                continue
            parts = s1.split("/")
            if len(parts) < 5:
                continue
            unit = parts[-3]
            try:
                cycle = float(parts[-2])
            except ValueError:
                continue
            records.append((unit, cycle, s1, s2))
        unit_max = {u: max(c for uu, c, _, _ in records if uu == u) for u, _, _, _ in records}
        unit_min = {u: min(c for uu, c, _, _ in records if uu == u) for u, _, _, _ in records}
        unit_to_id = {u: i + 1 for i, u in enumerate(sorted(unit_max))}
        inferred_max_channels = 0
        if args.lapjoint_max_channels <= 0:
            for _, _, s1, s2 in records:
                try:
                    a_cols = pd.read_csv(io.BytesIO(zf.read(s1)), nrows=4).select_dtypes(include=[np.number]).shape[1]
                    b_cols = pd.read_csv(io.BytesIO(zf.read(s2)), nrows=4).select_dtypes(include=[np.number]).shape[1]
                except Exception:
                    continue
                inferred_max_channels = max(inferred_max_channels, int(a_cols + b_cols))
        channel_target = int(args.lapjoint_max_channels if args.lapjoint_max_channels > 0 else inferred_max_channels)
        if channel_target <= 0:
            channel_target = 1
        for source_id, (unit, cycle, s1, s2) in enumerate(records):
            try:
                a = pd.read_csv(io.BytesIO(zf.read(s1))).select_dtypes(include=[np.number]).to_numpy(dtype=np.float32)
                b = pd.read_csv(io.BytesIO(zf.read(s2))).select_dtypes(include=[np.number]).to_numpy(dtype=np.float32)
            except Exception:
                continue
            channels = []
            for arr in [a, b]:
                for col in range(arr.shape[1]):
                    channels.append(arr[:, col])
            window = channels_to_window(channels, args.window, channel_target)
            if window is None:
                continue
            frac = (cycle - unit_min[unit]) / max(unit_max[unit] - unit_min[unit], 1.0)
            label = 0 if frac <= args.lapjoint_normal_frac else (1 if frac >= args.lapjoint_anomaly_frac else -1)
            unit_id = unit_to_id[unit]
            x_rows.append(window)
            y_rows.append(repeat_condition([unit_id, frac], args.window))
            labels.append(label)
            units.append(unit_id)
            steps.append(float(cycle))
            health.append(float(1.0 - frac))
            source_ids.append(source_id)
    base = finalize_raw_split(x_rows, y_rows, labels, units, steps, health, source_ids, "aluminum_lap_joint")
    train_idx = np.where(base.label == 0)[0]
    meta = {
        "dataset": "aluminum_lap_joint",
        "path": str(outer),
        "protocol": "PHMDC2019 lap-joint raw signal_1/signal_2 waveform windows. By default every numeric column from both signal files is retained; labels are early-vs-late fatigue cycles per specimen.",
        "signal_names": [f"signal_numeric_ch_{i + 1}" for i in range(channel_target)],
        "max_channels": int(channel_target),
        "condition_names": ["specimen_id", "relative_cycle"],
    }
    return standardize_and_describe(base, train_idx, args, meta)


def _read_battery_alt_csv(zf: zipfile.ZipFile, name: str, max_rows: int) -> Optional[pd.DataFrame]:
    try:
        with zf.open(name) as f:
            df = pd.read_csv(f, nrows=max_rows if max_rows > 0 else None)
    except Exception:
        return None
    converted: Dict[str, pd.Series] = {}
    for col in df.columns:
        series = pd.to_numeric(df[col], errors="coerce")
        if series.notna().mean() >= 0.50:
            converted[col] = series
    if not converted:
        return None
    out = pd.DataFrame(converted).interpolate(limit_direction="both").fillna(0.0)
    return out


def build_battery_alt(args: argparse.Namespace) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    zip_path = Path(args.new_pcoe_root) / "21. Accelerated Battery Life Testing _ Randomized and Recommissioned Battery Dataset" / "21. battery_alt_dataset.zip"
    x_rows, y_rows, labels, units, steps, health, source_ids = [], [], [], [], [], [], []
    categories = {
        "regular_alt_batteries": 0,
        "recommissioned_batteries": 1,
        "second_life_batteries": 2,
    }
    source_id = 0
    with zipfile.ZipFile(zip_path) as zf:
        csvs = [n for n in zf.namelist() if n.endswith(".csv") and "__MACOSX" not in n]
        selected = []
        for cat in categories:
            names = sorted([n for n in csvs if f"/{cat}/" in n])
            if args.battery_alt_max_files_per_group > 0:
                names = names[: args.battery_alt_max_files_per_group]
            selected.extend((cat, n) for n in names)
        for unit_id, (cat, name) in enumerate(selected, start=1):
            df = _read_battery_alt_csv(zf, name, args.battery_alt_max_rows_per_file)
            if df is None or len(df) < 16:
                continue
            arr = df.to_numpy(dtype=np.float32).T
            n = arr.shape[1]
            win = min(max(args.window, 64), n)
            if args.battery_alt_windows_per_file <= 0:
                starts = np.arange(0, max(n - win + 1, 1), win, dtype=np.int64)
                tail = max(n - win, 0)
                if starts.size == 0 or starts[-1] != tail:
                    starts = np.unique(np.append(starts, tail)).astype(np.int64)
            else:
                starts = np.linspace(0, max(n - win, 0), args.battery_alt_windows_per_file).round().astype(int)
            label = 0 if categories[cat] == 0 else 1
            for seg_pos, start in enumerate(starts):
                segment = arr[:, start : start + win]
                window = np.stack([resample_1d(ch, args.window) for ch in segment], axis=0)
                frac = (start + win / 2.0) / max(n, 1)
                x_rows.append(window)
                y_rows.append(repeat_condition([categories[cat], frac], args.window))
                labels.append(label)
                units.append(unit_id)
                steps.append(float(seg_pos))
                health.append(float(1.0 - categories[cat]))
                source_ids.append(source_id)
                source_id += 1
    base = finalize_raw_split(x_rows, y_rows, labels, units, steps, health, source_ids, "battery_alt")
    train_idx = np.where(base.label == 0)[0]
    meta = {
        "dataset": "battery_alt",
        "path": str(zip_path),
        "protocol": "Randomized/recommissioned battery raw CSV windows; train on regular batteries, evaluate recommissioned/second-life batteries as anomalies.",
        "condition_names": ["battery_group", "within_file_fraction"],
    }
    return standardize_and_describe(base, train_idx, args, meta)


def build_milling(args: argparse.Namespace) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    mat_path = Path(args.phm_root) / "3. Milling" / "mill.mat"
    mat = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    signal_names = ["smcAC", "smcDC", "vib_table", "vib_spindle", "AE_table", "AE_spindle"]
    x_rows, y_rows, labels, units, steps, health, source_ids = [], [], [], [], [], [], []
    finite_run_ids = []

    for rec_idx, rec in enumerate(np.ravel(mat["mill"])):
        vb = float(getattr(rec, "VB", np.nan))
        if not np.isfinite(vb):
            continue
        sigs = [np.asarray(getattr(rec, name), dtype=np.float32).reshape(-1) for name in signal_names]
        min_len = min(s.size for s in sigs)
        if min_len <= 0:
            continue
        sig = np.stack([s[:min_len] for s in sigs], axis=0)
        if (not np.all(np.isfinite(sig))) or float(np.max(np.abs(sig))) > float(args.milling_max_abs):
            continue
        starts = np.arange(0, max(min_len - args.window + 1, 1), args.milling_window_stride, dtype=np.int64)
        if min_len < args.window:
            starts = np.asarray([0], dtype=np.int64)
        else:
            tail = max(min_len - args.window, 0)
            if starts.size == 0 or starts[-1] != tail:
                starts = np.unique(np.append(starts, tail)).astype(np.int64)
        starts = starts[evenly_spaced_indices(len(starts), args.milling_max_segments_per_run)]
        case = int(getattr(rec, "case"))
        run = int(getattr(rec, "run"))
        cond_vec = np.asarray(
            [
                float(getattr(rec, "DOC", 0.0)),
                float(getattr(rec, "feed", 0.0)),
                float(getattr(rec, "material", 0.0)),
            ],
            dtype=np.float32,
        )
        label = 0 if vb <= args.milling_worn_vb else 1
        for seg_id, start in enumerate(starts):
            if min_len >= args.window:
                window = sig[:, start : start + args.window]
            else:
                window = np.stack([resample_1d(ch, args.window) for ch in sig], axis=0)
            x_rows.append(window.astype(np.float32))
            y_rows.append(np.repeat(cond_vec[:, None], args.window, axis=1).astype(np.float32))
            labels.append(label)
            units.append(case)
            steps.append(run + seg_id / max(len(starts), 1))
            health.append(vb)
            source_ids.append(rec_idx)
            finite_run_ids.append(rec_idx)

    base = RawWindowSplit(
        x=np.stack(x_rows),
        y=np.stack(y_rows),
        label=np.asarray(labels, dtype=np.int64),
        unit=np.asarray(units, dtype=np.int64),
        step=np.asarray(steps, dtype=np.float32),
        health=np.asarray(health, dtype=np.float32),
        source_id=np.asarray(source_ids, dtype=np.int64),
    )
    clean_normal_idx = np.where(base.health <= args.milling_clean_vb)[0]
    train, val = choose_train_val(base, clean_normal_idx, args.val_fraction, args.seed)
    train, val, eval_split, norm_meta = standardize_splits(train, val, base)
    meta = {
        "dataset": "milling",
        "path": str(mat_path),
        "protocol": (
            "NASA Milling raw windows. Clean normal training uses VB <= clean_vb; "
            "evaluation labels use normal VB <= worn_vb and anomaly VB > worn_vb."
        ),
        "clean_vb": float(args.milling_clean_vb),
        "worn_vb": float(args.milling_worn_vb),
        "signal_names": signal_names,
        "condition_names": ["DOC", "feed", "material"],
        "x_channels": int(base.x.shape[1]),
        "y_channels": int(base.y.shape[1]),
        "window": int(args.window),
        "train_windows": int(len(train.x)),
        "val_windows": int(len(val.x)),
        "eval_windows": int(len(eval_split.x)),
        "eval_normal_windows": int(np.sum(eval_split.label == 0)),
        "eval_anomaly_windows": int(np.sum(eval_split.label == 1)),
        **norm_meta,
    }
    return train, val, eval_split, meta


def ims_default_channel(ims_set: str) -> int:
    if ims_set == "2nd_test":
        return 0
    if ims_set == "3rd_test":
        return 2
    return 6


def build_ims(args: argparse.Namespace) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    txt_dir = Path(args.phm_root) / "4. Bearings" / args.ims_set
    if args.ims_set == "4th_test":
        txt_dir = txt_dir / "txt"
    files = sorted([p for p in txt_dir.glob("*") if p.is_file()])
    if not files:
        raise FileNotFoundError(f"No IMS files found in {txt_dir}")
    if args.ims_max_files > 0:
        files = [files[i] for i in evenly_spaced_indices(len(files), args.ims_max_files)]

    channel = args.ims_channel if args.ims_channel >= 0 else -1
    x_rows, y_rows, labels, units, steps, health, source_ids = [], [], [], [], [], [], []
    x_channels = None
    for file_idx, path in enumerate(files):
        arr = np.loadtxt(path).astype(np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if channel >= arr.shape[1]:
            raise ValueError(f"--ims_channel {channel} is outside file channel count {arr.shape[1]}")
        if channel >= 0:
            selected = arr[:, [channel]]
        else:
            selected = arr
        if x_channels is None:
            x_channels = int(selected.shape[1])
        selected = selected[:, :x_channels]
        if selected.shape[1] < x_channels:
            selected = np.pad(selected, ((0, 0), (0, x_channels - selected.shape[1])))
        window = np.stack([resample_1d(selected[:, c], args.window) for c in range(x_channels)], axis=0)
        cond = np.zeros((1, args.window), dtype=np.float32)
        original_idx = file_idx if args.ims_max_files <= 0 else int(round(file_idx * (len(files) - 1) / max(len(files) - 1, 1)))
        label = 0 if file_idx < args.ims_fault_start else 1
        x_rows.append(window.astype(np.float32))
        y_rows.append(cond)
        labels.append(label)
        units.append(1)
        steps.append(float(file_idx + 1))
        health.append(float(file_idx + 1))
        source_ids.append(original_idx)

    base = RawWindowSplit(
        x=np.stack(x_rows),
        y=np.stack(y_rows),
        label=np.asarray(labels, dtype=np.int64),
        unit=np.asarray(units, dtype=np.int64),
        step=np.asarray(steps, dtype=np.float32),
        health=np.asarray(health, dtype=np.float32),
        source_id=np.asarray(source_ids, dtype=np.int64),
    )
    train_end = min(args.ims_train_files, args.ims_fault_start, len(base.x))
    train_idx = np.arange(train_end, dtype=np.int64)
    train, val = choose_train_val(base, train_idx, args.val_fraction, args.seed)
    train, val, eval_split, norm_meta = standardize_splits(train, val, base)
    meta = {
        "dataset": "ims_bearing",
        "path": str(txt_dir),
        "protocol": (
            "IMS run-to-failure raw vibration. Default uses Set 2 Bearing 1: "
            "first 300 files for healthy training; fault/anomaly onset at sample 533. "
            "When --ims_channel is -1, all vibration columns in each raw file are used."
        ),
        "ims_set": args.ims_set,
        "ims_channel_zero_based": int(channel),
        "signal_names": [f"vibration_ch_{i + 1}" for i in range(int(base.x.shape[1]))],
        "ims_train_files": int(train_end),
        "ims_fault_start": int(args.ims_fault_start),
        "x_channels": int(base.x.shape[1]),
        "y_channels": int(base.y.shape[1]),
        "window": int(args.window),
        "train_windows": int(len(train.x)),
        "val_windows": int(len(val.x)),
        "eval_windows": int(len(eval_split.x)),
        "eval_normal_windows": int(np.sum(eval_split.label == 0)),
        "eval_anomaly_windows": int(np.sum(eval_split.label == 1)),
        **norm_meta,
    }
    return train, val, eval_split, meta


def load_ncmapss_split(
    h5_path: Path,
    split: str,
    x_mode: str,
    cond_mode: str,
) -> Dict[str, np.ndarray]:
    suffix = "dev" if split == "dev" else "test"
    with h5py.File(h5_path, "r") as f:
        a = np.asarray(f[f"A_{suffix}"][:], dtype=np.float32)
        w = np.asarray(f[f"W_{suffix}"][:], dtype=np.float32)
        y = np.asarray(f[f"Y_{suffix}"][:, 0], dtype=np.float32)
        xs_names = decode_names(f["X_s_var"][()])
        xv_names = decode_names(f["X_v_var"][()])
        w_names = decode_names(f["W_var"][()])
        a_names = decode_names(f["A_var"][()])
        if x_mode == "physical":
            x = np.asarray(f[f"X_s_{suffix}"][:], dtype=np.float32)
            x_names = xs_names
        elif x_mode == "virtual":
            x = np.asarray(f[f"X_v_{suffix}"][:], dtype=np.float32)
            x_names = xv_names
        elif x_mode == "all":
            xs = np.asarray(f[f"X_s_{suffix}"][:], dtype=np.float32)
            xv = np.asarray(f[f"X_v_{suffix}"][:], dtype=np.float32)
            x = np.concatenate([xs, xv], axis=1)
            x_names = xs_names + xv_names
        else:
            raise ValueError(f"Unknown x_mode: {x_mode}")

    if cond_mode == "w":
        cond = w
        cond_names = w_names
    elif cond_mode == "w_fc":
        cond = np.concatenate([w, a[:, 2:3]], axis=1)
        cond_names = w_names + a_names[2:3]
    elif cond_mode == "w_fc_hs":
        cond = np.concatenate([w, a[:, 2:4]], axis=1)
        cond_names = w_names + a_names[2:4]
    else:
        raise ValueError(f"Unknown cond_mode: {cond_mode}")

    return {
        "x": x.astype(np.float32),
        "cond": cond.astype(np.float32),
        "rul": y.astype(np.float32),
        "unit": a[:, 0].astype(np.int64),
        "cycle": a[:, 1].astype(np.float32),
        "x_names": x_names,
        "cond_names": cond_names,
    }


def ncmapss_window_records(
    arrays: Dict[str, np.ndarray],
    window: int,
    stride: int,
    max_windows_per_unit: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    starts, units, steps, ruls, source_ids = [], [], [], [], []
    rng = np.random.default_rng(seed)
    for unit in np.unique(arrays["unit"]):
        idx = np.where(arrays["unit"] == unit)[0]
        if len(idx) < window:
            continue
        unit_starts = np.arange(idx[0], idx[-1] - window + 2, stride, dtype=np.int64)
        tail = idx[-1] - window + 1
        if unit_starts.size == 0 or unit_starts[-1] != tail:
            unit_starts = np.unique(np.append(unit_starts, tail)).astype(np.int64)
        if max_windows_per_unit > 0 and len(unit_starts) > max_windows_per_unit:
            take = rng.choice(len(unit_starts), size=max_windows_per_unit, replace=False)
            unit_starts = np.sort(unit_starts[take])
        end_rows = unit_starts + window - 1
        starts.append(unit_starts)
        units.append(np.full(len(unit_starts), int(unit), dtype=np.int64))
        steps.append(np.arange(len(unit_starts), dtype=np.float32))
        ruls.append(arrays["rul"][end_rows])
        source_ids.append(end_rows.astype(np.int64))
    if not starts:
        raise ValueError("No N-CMAPSS windows built. Reduce --window or --ncmapss_stride.")
    return (
        np.concatenate(starts),
        np.concatenate(units),
        np.concatenate(steps),
        np.concatenate(ruls).astype(np.float32),
        np.concatenate(source_ids),
    )


def build_ncmapss_windows(
    arrays: Dict[str, np.ndarray],
    starts: np.ndarray,
    units: np.ndarray,
    steps: np.ndarray,
    ruls: np.ndarray,
    source_ids: np.ndarray,
    window: int,
    normal_frac: float,
    anomaly_frac: float,
) -> RawWindowSplit:
    x_rows, y_rows = [], []
    label = np.full(len(starts), -1, dtype=np.int64)
    for i, start in enumerate(starts):
        x_rows.append(arrays["x"][start : start + window].T)
        y_rows.append(arrays["cond"][start : start + window].T)
    unit_max = {int(u): float(np.max(arrays["rul"][arrays["unit"] == u])) for u in np.unique(arrays["unit"])}
    frac = np.asarray([ruls[i] / max(unit_max[int(units[i])], 1.0) for i in range(len(ruls))], dtype=np.float32)
    label[frac >= normal_frac] = 0
    label[frac <= anomaly_frac] = 1
    return RawWindowSplit(
        x=np.stack(x_rows).astype(np.float32),
        y=np.stack(y_rows).astype(np.float32),
        label=label,
        unit=units.astype(np.int64),
        step=steps.astype(np.float32),
        health=ruls.astype(np.float32),
        source_id=source_ids.astype(np.int64),
    )


def build_ncmapss(args: argparse.Namespace) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    h5_path = Path(args.ncmapss_data_dir) / args.ncmapss_h5
    dev = load_ncmapss_split(h5_path, "dev", args.ncmapss_x_mode, args.ncmapss_cond_mode)
    test = load_ncmapss_split(h5_path, "test", args.ncmapss_x_mode, args.ncmapss_cond_mode)

    dev_records = ncmapss_window_records(
        dev,
        args.window,
        args.ncmapss_stride,
        args.ncmapss_max_train_windows_per_unit,
        args.seed,
    )
    test_records = ncmapss_window_records(
        test,
        args.window,
        args.ncmapss_test_stride,
        args.ncmapss_max_eval_windows_per_unit,
        args.seed + 1,
    )
    dev_split = build_ncmapss_windows(
        dev,
        *dev_records,
        window=args.window,
        normal_frac=args.ncmapss_normal_frac,
        anomaly_frac=args.ncmapss_anomaly_frac,
    )
    eval_split = build_ncmapss_windows(
        test,
        *test_records,
        window=args.window,
        normal_frac=args.ncmapss_normal_frac,
        anomaly_frac=args.ncmapss_anomaly_frac,
    )
    normal_idx = np.where(dev_split.label == 0)[0]
    train, val = choose_train_val(dev_split, normal_idx, args.val_fraction, args.seed)
    train, val, eval_split, norm_meta = standardize_splits(train, val, eval_split)
    meta = {
        "dataset": "ncmapss",
        "path": str(h5_path),
        "protocol": (
            "N-CMAPSS default h5 dev/test split. Train on dev windows with relative RUL "
            ">= normal_frac; evaluate test windows with relative RUL >= normal_frac as normal "
            "and <= anomaly_frac as anomaly; middle windows are ignored in metrics but shown in plots."
        ),
        "h5_file": args.ncmapss_h5,
        "x_mode": args.ncmapss_x_mode,
        "cond_mode": args.ncmapss_cond_mode,
        "normal_frac": float(args.ncmapss_normal_frac),
        "anomaly_frac": float(args.ncmapss_anomaly_frac),
        "x_names": dev["x_names"],
        "cond_names": dev["cond_names"],
        "x_channels": int(train.x.shape[1]),
        "y_channels": int(train.y.shape[1]),
        "window": int(args.window),
        "train_windows": int(len(train.x)),
        "val_windows": int(len(val.x)),
        "eval_windows": int(len(eval_split.x)),
        "eval_normal_windows": int(np.sum(eval_split.label == 0)),
        "eval_anomaly_windows": int(np.sum(eval_split.label == 1)),
        **norm_meta,
    }
    return train, val, eval_split, meta


def make_data(args: argparse.Namespace) -> Tuple[RawWindowSplit, RawWindowSplit, RawWindowSplit, Dict]:
    if args.dataset == "algae":
        return build_algae(args)
    if args.dataset == "composites":
        return build_composites(args)
    if args.dataset == "milling":
        return build_milling(args)
    if args.dataset == "ims":
        return build_ims(args)
    if args.dataset == "battery_nasa":
        return build_nasa_battery(args)
    if args.dataset.startswith("cmapss_fd"):
        args.cmapss_fd = args.dataset.replace("cmapss_", "").upper()
        return build_cmapss(args)
    if args.dataset == "igbt":
        return build_igbt(args)
    if args.dataset == "battery_randomized":
        return build_randomized_battery(args)
    if args.dataset == "capacitor":
        return build_capacitor(args)
    if args.dataset == "mosfet":
        return build_mosfet(args)
    if args.dataset == "hirf":
        return build_hirf(args)
    if args.dataset == "ncmapss":
        return build_ncmapss(args)
    if args.dataset.startswith("phm08_fd"):
        args.phm08_fd = args.dataset.replace("phm08_", "").upper()
        return build_phm08(args)
    if args.dataset == "femto_bearing":
        return build_femto_bearing(args)
    if args.dataset == "capacitor2":
        return build_capacitor2(args)
    if args.dataset == "satellite_power":
        return build_satellite_power(args)
    if args.dataset == "aluminum_lap_joint":
        return build_aluminum_lap_joint(args)
    if args.dataset == "battery_alt":
        return build_battery_alt(args)
    raise ValueError(f"Unknown dataset: {args.dataset}")


def train_one(args: argparse.Namespace) -> Dict[str, float]:
    if args.window % (2 ** args.n_block) != 0:
        raise ValueError("--window must be divisible by 2 ** --n_block")
    set_seed(args.seed)
    out_dir = Path(args.out_dir) / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    train_split, val_split, eval_split, meta = make_data(args)
    meta.update(
        {
            "n_flow": int(args.n_flow),
            "n_block": int(args.n_block),
            "score_mode": args.score_mode,
            "final_score_mode": args.final_score_mode,
            "hybrid_feature_weight": float(args.hybrid_feature_weight),
            "wavelet_feature_weight": float(args.wavelet_feature_weight),
            "scale_supervision_weight": float(args.scale_supervision_weight),
            "scale_supervision_temperature": float(args.scale_supervision_temperature),
            "threshold_method": args.threshold_method,
            "threshold_quantile": float(args.threshold_quantile),
            "threshold_iqr_k": float(args.threshold_iqr_k),
            "seed": int(args.seed),
        }
    )
    with (out_dir / "data_meta.json").open("w") as f:
        json.dump(meta, f, indent=2)

    train_loader = DataLoader(
        RawWindowDataset(train_split),
        batch_size=args.batch,
        shuffle=True,
        drop_last=len(train_split.x) >= args.batch,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        RawWindowDataset(val_split),
        batch_size=args.batch,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    eval_loader = DataLoader(
        RawWindowDataset(eval_split),
        batch_size=args.batch,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    glow = Glow(
        meta["x_channels"],
        args.n_flow,
        args.n_block,
        y_channels=meta["y_channels"],
        affine=True,
        s_eps=args.s_eps,
        scale_mode=args.scale_mode,
        scale_bound_m=args.scale_bound_m,
        t_bound=args.t_bound,
    ).to(device)
    optimizer = optim.AdamW(glow.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.99))
    n_pixel = meta["x_channels"] * args.window

    best_state = None
    best_val = float("inf")
    global_step = 0
    log_rows = []
    stop = False
    for epoch in range(1, args.epochs + 1):
        glow.train()
        loss_sum = 0.0
        n_seen = 0
        pbar = tqdm(train_loader, desc=f"{args.dataset} epoch {epoch}/{args.epochs}", leave=False)
        for xb, yb, *_ in pbar:
            if args.iter > 0 and global_step >= args.iter:
                stop = True
                break
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            total_nll, _ = flow_scores(glow, xb, yb, n_pixel)
            loss = total_nll.mean()
            if args.scale_supervision_weight > 0.0:
                sup_xb = xb[: min(int(args.scale_supervision_max_batch), xb.size(0))]
                sup_yb = yb[: sup_xb.size(0)]
                attr_loss = scale_supervision_loss(
                    glow,
                    sup_xb,
                    sup_yb,
                    n_pixel,
                    args.n_block,
                    args.dataset,
                    args.scale_supervision_temperature,
                )
                loss = loss + float(args.scale_supervision_weight) * attr_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(glow.parameters(), args.clip)
            optimizer.step()
            global_step += 1
            loss_sum += float(loss.item()) * xb.size(0)
            n_seen += xb.size(0)
            pbar.set_postfix(nll=f"{float(loss.item()):.4f}")

        val_scores = collect_scores(glow, val_loader, device, n_pixel, args.n_block, args.score_mode)
        val_mean = float(np.mean(val_scores["score"]))
        if val_mean < best_val:
            best_val = val_mean
            best_state = {k: v.detach().cpu().clone() for k, v in glow.state_dict().items()}
            torch.save(best_state, out_dir / "best_glow.pt")
        log_rows.append(
            {
                "epoch": epoch,
                "global_step": global_step,
                "train_nll_per_dim": loss_sum / max(n_seen, 1),
                "val_score_mean": val_mean,
            }
        )
        print(
            f"{args.dataset} epoch={epoch:03d} step={global_step:05d} "
            f"train_nll={loss_sum / max(n_seen, 1):.5f} val_score={val_mean:.5f}"
        )
        if stop:
            break

    with (out_dir / "train_log.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "global_step", "train_nll_per_dim", "val_score_mean"])
        writer.writeheader()
        writer.writerows(log_rows)

    if best_state is not None:
        glow.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    val_scores = collect_scores(glow, val_loader, device, n_pixel, args.n_block, args.score_mode)
    eval_scores = collect_scores(glow, eval_loader, device, n_pixel, args.n_block, args.score_mode)
    feature_meta = apply_final_score_mode(
        val_scores,
        eval_scores,
        train_split,
        val_split,
        eval_split,
        args.final_score_mode,
        args.hybrid_feature_weight,
        args.wavelet_feature_weight,
        args.n_block,
    )
    with (out_dir / "feature_score_meta.json").open("w") as f:
        json.dump(feature_meta, f, indent=2)
    threshold = estimate_threshold(
        val_scores["score"],
        args.threshold_method,
        args.threshold_quantile,
        args.threshold_iqr_k,
    )
    metrics = anomaly_metrics(eval_scores["label"], eval_scores["score"], threshold)
    source_val_scores = aggregate_by_source(val_scores)
    source_eval_scores = aggregate_by_source(eval_scores)
    if len(source_eval_scores["score"]) < len(eval_scores["score"]):
        source_threshold = estimate_threshold(
            source_val_scores["score"],
            args.threshold_method,
            args.threshold_quantile,
            args.threshold_iqr_k,
        )
        source_metrics = anomaly_metrics(source_eval_scores["label"], source_eval_scores["score"], source_threshold)
        for key, value in source_metrics.items():
            metrics[f"source_level_{key}"] = value
    metrics.update(
        {
            "dataset": args.dataset,
            "best_val_score_mean": float(best_val),
            "global_step": int(global_step),
            "train_windows": int(len(train_split.x)),
            "val_windows": int(len(val_split.x)),
            "eval_windows": int(len(eval_split.x)),
            "eval_normal_windows": int(np.sum(eval_split.label == 0)),
            "eval_anomaly_windows": int(np.sum(eval_split.label == 1)),
        }
    )
    alarm_rows = first_alarm_summary(eval_scores, threshold)
    if alarm_rows:
        finite_delays = [r["delay"] for r in alarm_rows if np.isfinite(r["delay"])]
        if finite_delays:
            metrics["mean_first_alarm_delay"] = float(np.mean(finite_delays))
            metrics["max_first_alarm_delay"] = float(np.max(finite_delays))
    with (out_dir / "final_metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    write_scores_csv(out_dir / "eval_anomaly_scores.csv", eval_scores, threshold)
    write_scores_csv(out_dir / "val_normal_scores.csv", val_scores, threshold)
    save_first_alarm_csv(out_dir / "first_alarm_summary.csv", alarm_rows)
    if len(source_eval_scores["score"]) < len(eval_scores["score"]):
        write_scores_csv(out_dir / "source_level_scores.csv", source_eval_scores, metrics["source_level_threshold"])
        with (out_dir / "source_level_metrics.json").open("w") as f:
            json.dump({k.replace("source_level_", ""): v for k, v in metrics.items() if k.startswith("source_level_")}, f, indent=2)
    save_plots(out_dir, eval_scores, threshold, args.plot_max_units)
    print(json.dumps(metrics, indent=2))
    return metrics


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PHM raw-window multiscale conditional Glow anomaly detection")
    parser.add_argument("--dataset", choices=RAW_DATASETS + ["all"], default="all")
    parser.add_argument("--phm_root", default=DEFAULT_PHM_ROOT)
    parser.add_argument("--new_pcoe_root", default=DEFAULT_NEW_PCOE_ROOT)
    parser.add_argument("--out_dir", default="runs/phm_raw_window_glow_anomaly")

    parser.add_argument("--window", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--iter", type=int, default=1000)
    parser.add_argument("--n_flow", type=int, default=3)
    parser.add_argument("--n_block", type=int, default=4)
    parser.add_argument("--score_mode", choices=["total", "top", "block_mean", "block_max"], default="block_mean")
    parser.add_argument(
        "--final_score_mode",
        choices=["glow", "raw_features", "hybrid_features", "multiscale_mean", "wavelet_detail", "wavelet_hybrid"],
        default="multiscale_mean",
    )
    parser.add_argument("--hybrid_feature_weight", type=float, default=1.0)
    parser.add_argument("--wavelet_feature_weight", type=float, default=1.0)
    parser.add_argument("--scale_supervision_weight", type=float, default=0.0)
    parser.add_argument("--scale_supervision_temperature", type=float, default=0.35)
    parser.add_argument("--scale_supervision_max_batch", type=int, default=24)
    parser.add_argument("--threshold_method", choices=["quantile", "median_iqr"], default="median_iqr")
    parser.add_argument("--threshold_quantile", type=float, default=0.95)
    parser.add_argument("--threshold_iqr_k", type=float, default=1.5)
    parser.add_argument("--val_fraction", type=float, default=0.20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--clip", type=float, default=5.0)
    parser.add_argument("--s_eps", type=float, default=0.03)
    parser.add_argument("--scale_mode", choices=["sym", "shrink"], default="sym")
    parser.add_argument("--scale_bound_m", type=float, default=0.5)
    parser.add_argument("--t_bound", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--plot_max_units", type=int, default=4)
    parser.add_argument("--cpu", action="store_true")

    parser.add_argument("--algae_history_days", type=int, default=28)
    parser.add_argument("--algae_normal_frac", type=float, default=0.30)
    parser.add_argument("--algae_decline_lag_days", type=int, default=14)

    parser.add_argument("--composites_max_files", type=int, default=0)
    parser.add_argument("--composites_max_channels", type=int, default=0)
    parser.add_argument("--composites_include_actuator", dest="composites_include_actuator", action="store_true", default=True)
    parser.add_argument("--composites_exclude_actuator", dest="composites_include_actuator", action="store_false")
    parser.add_argument("--composites_normal_frac", type=float, default=0.20)
    parser.add_argument("--composites_anomaly_frac", type=float, default=0.80)

    parser.add_argument("--milling_clean_vb", type=float, default=0.10)
    parser.add_argument("--milling_worn_vb", type=float, default=0.30)
    parser.add_argument("--milling_window_stride", type=int, default=1024)
    parser.add_argument("--milling_max_segments_per_run", type=int, default=0)
    parser.add_argument("--milling_max_abs", type=float, default=100.0)

    parser.add_argument("--ims_set", choices=["1st_test", "2nd_test", "4th_test"], default="2nd_test")
    parser.add_argument("--ims_channel", type=int, default=-1)
    parser.add_argument("--ims_train_files", type=int, default=300)
    parser.add_argument("--ims_fault_start", type=int, default=533)
    parser.add_argument("--ims_max_files", type=int, default=0)

    parser.add_argument("--battery_max_units", type=int, default=0)
    parser.add_argument("--battery_normal_soh", type=float, default=0.95)
    parser.add_argument("--battery_anomaly_soh", type=float, default=0.80)
    parser.add_argument("--random_battery_max_files", type=int, default=0)

    parser.add_argument("--cmapss_fd", choices=["FD001", "FD002", "FD003", "FD004"], default="FD001")
    parser.add_argument("--cmapss_history_cycles", type=int, default=32)
    parser.add_argument("--cmapss_window_stride", type=int, default=1)
    parser.add_argument("--cmapss_max_windows_per_unit", type=int, default=0)
    parser.add_argument("--cmapss_min_cycles", type=int, default=12)
    parser.add_argument("--cmapss_normal_frac", type=float, default=0.85)
    parser.add_argument("--cmapss_anomaly_frac", type=float, default=0.15)

    parser.add_argument("--device_normal_frac", type=float, default=0.20)
    parser.add_argument("--device_anomaly_frac", type=float, default=0.80)
    parser.add_argument("--igbt_max_files_per_device", type=int, default=0)
    parser.add_argument("--igbt_max_transients_per_file", type=int, default=0)
    parser.add_argument("--mosfet_max_files", type=int, default=0)
    parser.add_argument("--mosfet_max_transients_per_file", type=int, default=0)
    parser.add_argument("--mosfet_transient_group_size", type=int, default=512)

    parser.add_argument("--capacitor_samples_per_cell", type=int, default=0)
    parser.add_argument("--capacitor_transient_group_size", type=int, default=256)
    parser.add_argument("--capacitor_max_cells_per_file", type=int, default=0)
    parser.add_argument("--capacitor_normal_frac", type=float, default=0.20)
    parser.add_argument("--capacitor_anomaly_frac", type=float, default=0.80)

    parser.add_argument("--hirf_max_files", type=int, default=0)
    parser.add_argument("--hirf_windows_per_file", type=int, default=0)
    parser.add_argument("--hirf_max_channels", type=int, default=0)
    parser.add_argument("--hirf_normal_frac", type=float, default=0.30)
    parser.add_argument("--hirf_anomaly_frac", type=float, default=0.80)

    parser.add_argument("--ncmapss_data_dir", default=DEFAULT_NCMAPSS_DIR)
    parser.add_argument("--ncmapss_h5", default="N-CMAPSS_DS01-005.h5")
    parser.add_argument("--ncmapss_x_mode", choices=["physical", "virtual", "all"], default="all")
    parser.add_argument("--ncmapss_cond_mode", choices=["w", "w_fc", "w_fc_hs"], default="w_fc_hs")
    parser.add_argument("--ncmapss_stride", type=int, default=256)
    parser.add_argument("--ncmapss_test_stride", type=int, default=256)
    parser.add_argument("--ncmapss_max_train_windows_per_unit", type=int, default=0)
    parser.add_argument("--ncmapss_max_eval_windows_per_unit", type=int, default=0)
    parser.add_argument("--ncmapss_normal_frac", type=float, default=0.85)
    parser.add_argument("--ncmapss_anomaly_frac", type=float, default=0.15)

    parser.add_argument("--phm08_fd", choices=["FD001", "FD002", "FD003", "FD004"], default="FD001")

    parser.add_argument("--femto_max_files_per_bearing", type=int, default=0)
    parser.add_argument("--femto_normal_frac", type=float, default=0.20)
    parser.add_argument("--femto_anomaly_frac", type=float, default=0.80)

    parser.add_argument("--capacitor2_normal_frac", type=float, default=0.30)
    parser.add_argument("--capacitor2_anomaly_frac", type=float, default=0.70)

    parser.add_argument("--satellite_max_steps_per_file", type=int, default=0)
    parser.add_argument("--satellite_normal_frac", type=float, default=0.25)
    parser.add_argument("--satellite_anomaly_frac", type=float, default=0.75)

    parser.add_argument("--lapjoint_max_records", type=int, default=0)
    parser.add_argument("--lapjoint_max_channels", type=int, default=0)
    parser.add_argument("--lapjoint_normal_frac", type=float, default=0.25)
    parser.add_argument("--lapjoint_anomaly_frac", type=float, default=0.75)

    parser.add_argument("--battery_alt_max_files_per_group", type=int, default=0)
    parser.add_argument("--battery_alt_max_rows_per_file", type=int, default=0)
    parser.add_argument("--battery_alt_windows_per_file", type=int, default=0)
    return parser.parse_args(argv)


def write_summary(out_dir: Path, rows: List[Dict[str, float]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = [
        "dataset",
        "roc_auc",
        "pr_auc",
        "f1",
        "precision",
        "recall",
        "accuracy",
        "false_alarm_rate",
        "missed_alarm_rate",
        "threshold",
        "eval_normal_windows",
        "eval_anomaly_windows",
        "mean_first_alarm_delay",
    ]
    with (out_dir / "summary_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    with (out_dir / "summary.md").open("w") as f:
        f.write("# Raw-window multiscale conditional Glow anomaly detection\n\n")
        f.write("| dataset | ROC-AUC | PR-AUC | F1 | Precision | Recall | Accuracy | FAR | MAR |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in rows:
            f.write(
                f"| {row.get('dataset')} | {row.get('roc_auc', float('nan')):.4f} | "
                f"{row.get('pr_auc', float('nan')):.4f} | {row.get('f1', float('nan')):.4f} | "
                f"{row.get('precision', float('nan')):.4f} | {row.get('recall', float('nan')):.4f} | "
                f"{row.get('accuracy', float('nan')):.4f} | {row.get('false_alarm_rate', float('nan')):.4f} | "
                f"{row.get('missed_alarm_rate', float('nan')):.4f} |\n"
            )


def main() -> None:
    args = parse_args()
    datasets = RAW_DATASETS if args.dataset == "all" else [args.dataset]
    rows = []
    for ds in datasets:
        ds_args = argparse.Namespace(**vars(args))
        ds_args.dataset = ds
        if ds == "ncmapss":
            ds_args.window = min(args.window, 256)
            ds_args.n_block = min(args.n_block, 4)
            ds_args.batch = min(args.batch, 64)
        try:
            rows.append(train_one(ds_args))
        except Exception as exc:
            err = {"dataset": ds, "error": str(exc)}
            rows.append(err)
            print(json.dumps(err, indent=2))
    write_summary(Path(args.out_dir), rows)


if __name__ == "__main__":
    main()
