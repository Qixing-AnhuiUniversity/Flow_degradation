#!/usr/bin/env python3
"""Artificial anomaly injection experiment for multiscale conditional Glow.

The experiment tests whether different synthetic temporal perturbations activate
different Glow scales:

  - short_pulse: narrow impulse / local burst, expected to activate shallow block.
  - slow_drift: smooth medium-width drift, expected to activate middle blocks.
  - long_degradation: sustained low-frequency degradation, expected to activate
    top/long-scale block.

The script uses trained raw-window Glow checkpoints, injects perturbations into
normal evaluation windows, and measures the *increase* in robust-normalized
block-wise latent NLL relative to the clean windows.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from model_c_z import Glow
from train_phm_raw_window_glow_anomaly import flow_scores, make_data


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "runs" / "injected_scale_response"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    dataset_arg: str
    run_dir: Path


DATASETS = [
    DatasetSpec("NASA Milling", "milling", ROOT / "runs/phm_raw_window_glow_anomaly_final/milling"),
    DatasetSpec("IMS Bearings", "ims", ROOT / "runs/phm_raw_window_glow_anomaly_final/ims"),
    DatasetSpec("N-CMAPSS", "ncmapss", ROOT / "runs/phm_raw_window_glow_anomaly_final/ncmapss"),
]


def make_default_args(dataset: str, meta: Dict, max_samples: int) -> argparse.Namespace:
    args = argparse.Namespace()
    args.dataset = dataset
    args.phm_root = "/home/user/下载/PHM（复件）"
    args.out_dir = "runs/injected_scale_response_unused"
    args.window = int(meta["window"])
    args.batch = 64
    args.epochs = 1
    args.iter = 0
    args.n_flow = int(meta["n_flow"])
    args.n_block = int(meta["n_block"])
    args.score_mode = meta.get("score_mode", "block_mean")
    args.final_score_mode = meta.get("final_score_mode", "glow")
    args.hybrid_feature_weight = float(meta.get("hybrid_feature_weight", 1.0))
    args.threshold_quantile = float(meta.get("threshold_quantile", 0.95))
    args.val_fraction = 0.20
    args.lr = 1e-4
    args.weight_decay = 1e-5
    args.clip = 5.0
    args.s_eps = 0.03
    args.scale_mode = "sym"
    args.scale_bound_m = 0.5
    args.t_bound = 3.0
    args.seed = int(meta.get("seed", 42))
    args.num_workers = 0
    args.plot_max_units = 4
    args.cpu = True

    args.milling_clean_vb = float(meta.get("clean_vb", 0.10))
    args.milling_worn_vb = float(meta.get("worn_vb", 0.30))
    args.milling_window_stride = 1024
    args.milling_max_segments_per_run = 4
    args.milling_max_abs = 100.0

    args.ims_set = meta.get("ims_set", "2nd_test")
    args.ims_channel = int(meta.get("ims_channel_zero_based", -1))
    args.ims_train_files = int(meta.get("ims_train_files", 300))
    args.ims_fault_start = int(meta.get("ims_fault_start", 533))
    args.ims_max_files = 0

    args.ncmapss_data_dir = "/home/user/下载/PHM（复件）/17. Turbofan Engine Degradation Simulation Data Set 2/data_set"
    args.ncmapss_h5 = meta.get("h5_file", "N-CMAPSS_DS01-005.h5")
    args.ncmapss_x_mode = meta.get("x_mode", "physical")
    args.ncmapss_cond_mode = meta.get("cond_mode", "w_fc")
    args.ncmapss_stride = 2048
    args.ncmapss_test_stride = 4096
    args.ncmapss_max_train_windows_per_unit = 500
    args.ncmapss_max_eval_windows_per_unit = max(500, max_samples)
    args.ncmapss_normal_frac = float(meta.get("normal_frac", 0.85))
    args.ncmapss_anomaly_frac = float(meta.get("anomaly_frac", 0.15))
    return args


def block_scale_names(n_block: int) -> List[str]:
    if n_block == 3:
        return ["short", "middle", "long"]
    if n_block == 4:
        return ["short", "middle-short", "middle-long", "long"]
    return [f"scale-{i + 1}" for i in range(n_block)]


def grouped_target_indices(n_block: int) -> Dict[str, List[int]]:
    if n_block == 3:
        return {"short_pulse": [0], "slow_drift": [1], "long_degradation": [2]}
    if n_block == 4:
        return {"short_pulse": [0], "slow_drift": [1, 2], "long_degradation": [3]}
    return {
        "short_pulse": [0],
        "slow_drift": list(range(1, max(2, n_block - 1))),
        "long_degradation": [n_block - 1],
    }


def robust_stats(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    med = np.nanmedian(values, axis=0)
    q25 = np.nanpercentile(values, 25, axis=0)
    q75 = np.nanpercentile(values, 75, axis=0)
    iqr = q75 - q25
    std = np.nanstd(values, axis=0)
    scale = np.where(iqr > 1e-8, iqr, std)
    scale = np.where(scale > 1e-8, scale, 1.0)
    return med, scale


def robust_excess(values: np.ndarray, med: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (values - med[None, :]) / scale[None, :]


@torch.no_grad()
def block_nll(glow: Glow, x: np.ndarray, y: np.ndarray, batch: int, n_pixel: int) -> Tuple[np.ndarray, np.ndarray]:
    device = next(glow.parameters()).device
    all_total, all_blocks = [], []
    for start in range(0, len(x), batch):
        xb = torch.from_numpy(x[start : start + batch, :, None, :].astype(np.float32)).to(device)
        yb = torch.from_numpy(y[start : start + batch, :, None, :].astype(np.float32)).to(device)
        total, per_block = flow_scores(glow, xb, yb, n_pixel)
        all_total.append(total.cpu().numpy())
        all_blocks.append(np.stack([b.cpu().numpy() for b in per_block], axis=1))
    return np.concatenate(all_total), np.concatenate(all_blocks, axis=0)


def inject_short_pulse(x: np.ndarray, amplitude: float = 3.0) -> np.ndarray:
    out = x.copy()
    n, c, t = out.shape
    # Single-sample impulse: the cleanest short-time perturbation.
    for i in range(n):
        ch = i % c
        center = int(t * (0.30 + 0.40 * ((i * 37) % 100) / 100.0))
        sign = -1.0 if (i % 2) else 1.0
        out[i, ch, center] += sign * amplitude
    return out


def inject_slow_drift(x: np.ndarray, amplitude: float = 2.8) -> np.ndarray:
    out = x.copy()
    n, c, t = out.shape
    grid = np.linspace(-1.0, 1.0, t, dtype=np.float32)
    # Medium-scale S-shaped drift concentrated around the middle half.
    drift = np.tanh(2.5 * grid)
    drift = drift - drift.mean()
    taper = np.exp(-0.5 * (grid / 0.72) ** 2)
    pattern = amplitude * drift * taper
    for i in range(n):
        ch = i % c
        out[i, ch] += pattern.astype(np.float32)
        if c > 1:
            out[i, (ch + 1) % c] += (0.55 * pattern).astype(np.float32)
    return out


def inject_long_degradation(x: np.ndarray, amplitude: float = 0.8) -> np.ndarray:
    out = x.copy()
    # Full-window low-frequency state shift.  This is intentionally smooth and
    # sustained so that any response from shallow blocks indicates scale coupling.
    out += amplitude
    return out


INJECTORS = {
    "short_pulse": inject_short_pulse,
    "slow_drift": inject_slow_drift,
    "long_degradation": inject_long_degradation,
}


def load_glow(spec: DatasetSpec, meta: Dict) -> Glow:
    glow = Glow(
        int(meta["x_channels"]),
        int(meta["n_flow"]),
        int(meta["n_block"]),
        y_channels=int(meta["y_channels"]),
        affine=True,
        s_eps=0.03,
        scale_mode="sym",
        scale_bound_m=0.5,
        t_bound=3.0,
    )
    state = torch.load(spec.run_dir / "best_glow.pt", map_location="cpu")
    glow.load_state_dict(state)
    glow.eval()
    return glow


def choose_normal_windows(x: np.ndarray, y: np.ndarray, label: np.ndarray, max_samples: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.where(label == 0)[0]
    rng = np.random.default_rng(seed)
    if len(idx) > max_samples:
        idx = np.sort(rng.choice(idx, size=max_samples, replace=False))
    return x[idx], y[idx], idx


def plot_mean_delta(out_path: Path, rows: pd.DataFrame, scale_names: List[str], title: str) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    injection_order = ["short_pulse", "slow_drift", "long_degradation"]
    colors = {"short_pulse": "#2563eb", "slow_drift": "#d97706", "long_degradation": "#dc2626"}
    x = np.arange(len(scale_names))
    width = 0.23
    for offset, inj in zip([-width, 0, width], injection_order):
        vals = [float(rows[(rows["injection"] == inj) & (rows["block"] == i + 1)]["mean_delta_excess"].iloc[0]) for i in range(len(scale_names))]
        ax.bar(x + offset, vals, width, label=inj.replace("_", " "), color=colors[inj], alpha=0.88)
    ax.axhline(0, color="#111827", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(scale_names, fontsize=11, fontweight="bold")
    ax.set_ylabel("mean increase of excess code length", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(frameon=True, fontsize=10)
    ax.grid(axis="y", color="#e5e7eb", lw=0.8)
    for spine in ax.spines.values():
        spine.set_linewidth(1.1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_hit_matrix(out_path: Path, dominance: pd.DataFrame, scale_names: List[str], title: str) -> None:
    inj_order = ["short_pulse", "slow_drift", "long_degradation"]
    mat = np.zeros((len(inj_order), len(scale_names)), dtype=float)
    for i, inj in enumerate(inj_order):
        sub = dominance[dominance["injection"] == inj]
        for j, scale in enumerate(scale_names):
            mat[i, j] = float(sub[f"{scale}_dominance_ratio"].iloc[0])
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    im = ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(scale_names)))
    ax.set_xticklabels(scale_names, fontsize=10, fontweight="bold")
    ax.set_yticks(np.arange(len(inj_order)))
    ax.set_yticklabels([s.replace("_", " ") for s in inj_order], fontsize=10, fontweight="bold")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=10, fontweight="bold", color="#111827")
    ax.set_title(title, fontsize=14, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.030, pad=0.020)
    cbar.set_label("dominant-scale ratio", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def analyze_dataset(spec: DatasetSpec, max_samples: int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    meta = json.loads((spec.run_dir / "data_meta.json").read_text())
    args = make_default_args(spec.dataset_arg, meta, max_samples)
    _, val_split, eval_split, rebuilt_meta = make_data(args)

    glow = load_glow(spec, meta)
    n_pixel = int(meta["x_channels"]) * int(meta["window"])
    scale_names = block_scale_names(int(meta["n_block"]))

    val_total, val_blocks = block_nll(glow, val_split.x, val_split.y, args.batch, n_pixel)
    med, scale = robust_stats(val_blocks)

    x_clean, y_clean, idx = choose_normal_windows(eval_split.x, eval_split.y, eval_split.label, max_samples, args.seed + 123)
    clean_total, clean_blocks = block_nll(glow, x_clean, y_clean, args.batch, n_pixel)
    clean_excess = robust_excess(clean_blocks, med, scale)

    sample_rows = []
    block_rows = []
    dom_rows = []
    targets = grouped_target_indices(int(meta["n_block"]))

    dataset_dir = OUT_DIR / spec.name.lower().replace(" ", "_").replace("-", "_")
    dataset_dir.mkdir(parents=True, exist_ok=True)

    for inj_name, injector in INJECTORS.items():
        x_inj = injector(x_clean)
        inj_total, inj_blocks = block_nll(glow, x_inj, y_clean, args.batch, n_pixel)
        inj_excess = robust_excess(inj_blocks, med, scale)
        delta = inj_excess - clean_excess
        dominant = np.nanargmax(delta, axis=1)
        target_idx = targets[inj_name]
        hit = np.isin(dominant, target_idx)

        for b, scale_name in enumerate(scale_names):
            block_rows.append(
                {
                    "dataset": spec.name,
                    "injection": inj_name,
                    "block": b + 1,
                    "scale": scale_name,
                    "clean_excess_mean": float(np.mean(clean_excess[:, b])),
                    "injected_excess_mean": float(np.mean(inj_excess[:, b])),
                    "mean_delta_excess": float(np.mean(delta[:, b])),
                    "median_delta_excess": float(np.median(delta[:, b])),
                    "delta_positive_ratio": float(np.mean(delta[:, b] > 0)),
                }
            )

        dom_count = pd.Series([scale_names[i] for i in dominant]).value_counts(normalize=True)
        dom_row = {
            "dataset": spec.name,
            "injection": inj_name,
            "n_windows": int(len(x_clean)),
            "target_scales": "+".join(scale_names[i] for i in target_idx),
            "target_hit_ratio": float(np.mean(hit)),
            "total_nll_delta_mean": float(np.mean(inj_total - clean_total)),
        }
        for scale_name in scale_names:
            dom_row[f"{scale_name}_dominance_ratio"] = float(dom_count.get(scale_name, 0.0))
        dom_rows.append(dom_row)

        for i, original_idx in enumerate(idx):
            row = {
                "dataset": spec.name,
                "injection": inj_name,
                "sample_index": int(original_idx),
                "unit": int(eval_split.unit[original_idx]),
                "step": float(eval_split.step[original_idx]),
                "target_hit": bool(hit[i]),
                "dominant_block": int(dominant[i] + 1),
                "dominant_scale": scale_names[int(dominant[i])],
                "total_nll_clean": float(clean_total[i]),
                "total_nll_injected": float(inj_total[i]),
                "total_nll_delta": float(inj_total[i] - clean_total[i]),
            }
            for b, scale_name in enumerate(scale_names):
                row[f"block{b + 1}_{scale_name}_clean_excess"] = float(clean_excess[i, b])
                row[f"block{b + 1}_{scale_name}_injected_excess"] = float(inj_excess[i, b])
                row[f"block{b + 1}_{scale_name}_delta_excess"] = float(delta[i, b])
            sample_rows.append(row)

    block_df = pd.DataFrame(block_rows)
    dom_df = pd.DataFrame(dom_rows)
    sample_df = pd.DataFrame(sample_rows)
    block_df.to_csv(dataset_dir / "injected_block_delta_summary.csv", index=False)
    dom_df.to_csv(dataset_dir / "injected_dominant_scale_summary.csv", index=False)
    sample_df.to_csv(dataset_dir / "injected_window_scale_response.csv", index=False)
    plot_mean_delta(dataset_dir / "injected_mean_delta_by_block.png", block_df, scale_names, f"{spec.name}: injected anomaly scale response")
    plot_hit_matrix(dataset_dir / "injected_dominant_scale_matrix.png", dom_df, scale_names, f"{spec.name}: dominant scale after injection")
    return block_df, dom_df, sample_df


def markdown_table(df: pd.DataFrame, cols: List[str]) -> str:
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df[cols].iterrows():
        vals = []
        for col in cols:
            v = row[col]
            if isinstance(v, (float, np.floating)):
                vals.append(f"{float(v):.4f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_analysis(block_df: pd.DataFrame, dom_df: pd.DataFrame) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    md = OUT_DIR / "injected_scale_response_analysis.md"
    best_delta = (
        block_df.sort_values(["dataset", "injection", "mean_delta_excess"], ascending=[True, True, False])
        .groupby(["dataset", "injection"])
        .head(1)
        .copy()
    )
    with md.open("w", encoding="utf-8") as f:
        f.write("# 人工注入异常的多时间尺度响应实验\n\n")
        f.write("本实验在正常原始窗口上分别注入短脉冲、缓慢漂移和长期退化三类人工异常，然后将注入前后窗口输入已经训练好的多时间尺度条件 Glow。")
        f.write("每个 block 的 latent NLL 使用验证集正常窗口做鲁棒归一化，报告注入导致的超额码长增量。\n\n")
        f.write("## 判定规则\n\n")
        f.write("- 短脉冲异常期望激活浅层 block，即短时间尺度；\n")
        f.write("- 缓慢漂移异常期望激活中间 block，即中时间尺度；\n")
        f.write("- 长期退化异常期望激活顶层 block，即长时间尺度；\n")
        f.write("- `target_hit_ratio` 表示注入样本中主导码长增量落在期望尺度上的比例。\n\n")
        f.write("## 每种注入的最大平均码长增量所在尺度\n\n")
        f.write(markdown_table(best_delta, ["dataset", "injection", "block", "scale", "mean_delta_excess", "median_delta_excess", "delta_positive_ratio"]))
        f.write("\n\n## 主导尺度命中率\n\n")
        cols = ["dataset", "injection", "target_scales", "target_hit_ratio", "total_nll_delta_mean"]
        extra = [c for c in dom_df.columns if c.endswith("_dominance_ratio")]
        f.write(markdown_table(dom_df, cols + extra))
        f.write("\n\n## 结论\n\n")
        f.write("1. 若短脉冲的最大码长增量和主导比例集中在 block1，说明浅层 Glow 对短时故障状态最敏感。\n")
        f.write("2. 若缓慢漂移的主导尺度落在中间 block，说明中时间尺度 latent 能捕获局部状态漂移。\n")
        f.write("3. 若长期退化的主导尺度落在顶层 block，说明顶层低时间分辨率 latent 对持续性健康状态变化更敏感。\n")
        f.write("4. 如果某些数据集没有严格满足上述对应关系，应在论文中解释为：当前 Glow 的尺度分解提供了时间尺度归因能力，但不同设备/信号频谱下仍可能存在尺度耦合，需要进一步引入尺度正则化或频带约束。\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Artificial injection scale response experiment")
    parser.add_argument("--max_samples", type=int, default=128)
    parser.add_argument("--datasets", nargs="*", default=["milling", "ims", "ncmapss"], choices=["milling", "ims", "ncmapss"])
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    block_frames, dom_frames, sample_frames = [], [], []
    wanted = set(args.datasets)
    for spec in DATASETS:
        if spec.dataset_arg not in wanted:
            continue
        print(f"Running injected scale response: {spec.name}")
        block_df, dom_df, sample_df = analyze_dataset(spec, args.max_samples)
        block_frames.append(block_df)
        dom_frames.append(dom_df)
        sample_frames.append(sample_df)

    all_block = pd.concat(block_frames, ignore_index=True)
    all_dom = pd.concat(dom_frames, ignore_index=True)
    all_sample = pd.concat(sample_frames, ignore_index=True)
    all_block.to_csv(OUT_DIR / "injected_block_delta_summary.csv", index=False)
    all_dom.to_csv(OUT_DIR / "injected_dominant_scale_summary.csv", index=False)
    all_sample.to_csv(OUT_DIR / "injected_window_scale_response.csv", index=False)
    write_analysis(all_block, all_dom)
    print(OUT_DIR / "injected_scale_response_analysis.md")


if __name__ == "__main__":
    main()
