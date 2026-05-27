#!/usr/bin/env python3
"""Local code-length attribution for injected multiscale Glow anomalies.

The previous injection experiment used the *mean* latent negative log
likelihood of each block.  That is appropriate for sustained degradation, but
it can dilute a short impulse because only one or a few latent locations are
affected.  This script re-runs the same artificial injection experiment with
element-wise block code lengths and compares several attribution statistics:

  - mean: average element-wise code length in a block;
  - topk_10: mean of the largest 10% element code lengths;
  - topk_02: mean of the largest 2% element code lengths;
  - max: maximum element code length in a block.

The goal is to test whether short pulses become more consistently associated
with shallow blocks when local code-length evidence is used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from model_c_z import Glow, gaussian_log_p
from run_injected_scale_response_experiment import (
    DATASETS,
    INJECTORS,
    DatasetSpec,
    block_scale_names,
    choose_normal_windows,
    grouped_target_indices,
    load_glow,
    make_default_args,
)
from train_phm_raw_window_glow_anomaly import make_data


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "runs" / "injected_scale_response_local_attribution"

STAT_MODES = ["mean", "topk_10", "topk_02", "max"]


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


def summarize_code_tensor(code: torch.Tensor) -> Dict[str, torch.Tensor]:
    flat = code.flatten(1)
    out: Dict[str, torch.Tensor] = {
        "mean": flat.mean(dim=1),
        "max": flat.max(dim=1).values,
    }
    n = flat.size(1)
    for name, frac in [("topk_10", 0.10), ("topk_02", 0.02)]:
        k = max(1, int(round(n * frac)))
        out[name] = flat.topk(k, dim=1).values.mean(dim=1)
    return out


@torch.no_grad()
def block_code_stats(
    glow: Glow,
    x: np.ndarray,
    y: np.ndarray,
    batch: int,
    n_pixel: int,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Return total NLL and block-wise code stats for each mode.

    The forward pass mirrors model_c_z.Block.forward, but keeps the element-wise
    Gaussian negative log probability before reducing it to scalar statistics.
    """

    device = next(glow.parameters()).device
    all_total: List[np.ndarray] = []
    all_stats: Dict[str, List[np.ndarray]] = {mode: [] for mode in STAT_MODES}

    for start in range(0, len(x), batch):
        xb = torch.from_numpy(x[start : start + batch, :, None, :].astype(np.float32)).to(device)
        yb = torch.from_numpy(y[start : start + batch, :, None, :].astype(np.float32)).to(device)

        out_x, cond_y = xb, yb
        logdet_sum = torch.zeros(xb.size(0), device=device)
        logp_sum = torch.zeros(xb.size(0), device=device)
        batch_stats: Dict[str, List[torch.Tensor]] = {mode: [] for mode in STAT_MODES}

        for block in glow.blocks:
            out_x = block.squeeze1d(out_x)
            cond_y = block.squeeze1d(cond_y)
            logdet_total = torch.zeros(xb.size(0), device=device)

            for flow in block.flows:
                out_x, dld, _ = flow(out_x, y_cond=cond_y, reverse=False)
                logdet_total = logdet_total + dld

            mean_bound = 5.0
            logsd_min, logsd_max = -2.0, 5.0
            if block.split:
                out_x, z_new = out_x.chunk(2, dim=1)
                prior_in = torch.cat([out_x, cond_y], dim=1)
                mean, log_sd = block.prior(prior_in).chunk(2, dim=1)
            else:
                mean, log_sd = block.prior(cond_y).chunk(2, dim=1)
                z_new = out_x

            mean = mean_bound * torch.tanh(mean / mean_bound)
            log_sd = torch.clamp(log_sd, min=logsd_min, max=logsd_max)
            elem_log_p = gaussian_log_p(z_new, mean, log_sd)
            log_p = elem_log_p.flatten(1).sum(dim=1)
            elem_code = -elem_log_p

            logdet_sum = logdet_sum + logdet_total
            logp_sum = logp_sum + log_p
            stats = summarize_code_tensor(elem_code)
            for mode in STAT_MODES:
                batch_stats[mode].append(stats[mode].detach())

        total_nll = -(logp_sum + logdet_sum) / float(n_pixel)
        all_total.append(total_nll.cpu().numpy())
        for mode in STAT_MODES:
            all_stats[mode].append(torch.stack(batch_stats[mode], dim=1).cpu().numpy())

    total = np.concatenate(all_total, axis=0)
    stats_np = {mode: np.concatenate(chunks, axis=0) for mode, chunks in all_stats.items()}
    return total, stats_np


def select_mode_scores(all_stats: Dict[str, np.ndarray], attribution_policy: str, injection: str) -> np.ndarray:
    if attribution_policy == "same_mean":
        return all_stats["mean"]
    if attribution_policy == "same_topk_02":
        return all_stats["topk_02"]
    if attribution_policy == "same_max":
        return all_stats["max"]
    if attribution_policy == "scale_aware":
        # Local evidence for short impulses; broader evidence for slower changes.
        if injection == "short_pulse":
            return all_stats["max"]
        if injection == "slow_drift":
            return all_stats["topk_10"]
        return all_stats["mean"]
    raise ValueError(f"Unknown attribution_policy: {attribution_policy}")


def analyze_dataset(spec: DatasetSpec, max_samples: int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    meta = json.loads((spec.run_dir / "data_meta.json").read_text())
    args = make_default_args(spec.dataset_arg, meta, max_samples)
    _, val_split, eval_split, _ = make_data(args)

    glow = load_glow(spec, meta)
    n_pixel = int(meta["x_channels"]) * int(meta["window"])
    scale_names = block_scale_names(int(meta["n_block"]))
    targets = grouped_target_indices(int(meta["n_block"]))

    val_total, val_stats = block_code_stats(glow, val_split.x, val_split.y, args.batch, n_pixel)
    robust: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        mode: robust_stats(val_stats[mode]) for mode in STAT_MODES
    }

    x_clean, y_clean, idx = choose_normal_windows(eval_split.x, eval_split.y, eval_split.label, max_samples, args.seed + 123)
    clean_total, clean_stats = block_code_stats(glow, x_clean, y_clean, args.batch, n_pixel)

    dom_rows: List[Dict] = []
    block_rows: List[Dict] = []
    sample_rows: List[Dict] = []

    policies = ["same_mean", "same_topk_02", "same_max", "scale_aware"]
    dataset_dir = OUT_DIR / spec.name.lower().replace(" ", "_").replace("-", "_")
    dataset_dir.mkdir(parents=True, exist_ok=True)

    for inj_name, injector in INJECTORS.items():
        x_inj = injector(x_clean)
        inj_total, inj_stats = block_code_stats(glow, x_inj, y_clean, args.batch, n_pixel)

        for mode in STAT_MODES:
            med, scale = robust[mode]
            clean_excess = robust_excess(clean_stats[mode], med, scale)
            inj_excess = robust_excess(inj_stats[mode], med, scale)
            delta = inj_excess - clean_excess
            dominant = np.nanargmax(delta, axis=1)
            target_idx = targets[inj_name]
            hit = np.isin(dominant, target_idx)
            dom_count = pd.Series([scale_names[i] for i in dominant]).value_counts(normalize=True)

            row = {
                "dataset": spec.name,
                "injection": inj_name,
                "attribution": mode,
                "n_windows": int(len(x_clean)),
                "target_scales": "+".join(scale_names[i] for i in target_idx),
                "target_hit_ratio": float(np.mean(hit)),
                "total_nll_delta_mean": float(np.mean(inj_total - clean_total)),
            }
            for scale_name in scale_names:
                row[f"{scale_name}_dominance_ratio"] = float(dom_count.get(scale_name, 0.0))
            dom_rows.append(row)

            for b, scale_name in enumerate(scale_names):
                block_rows.append(
                    {
                        "dataset": spec.name,
                        "injection": inj_name,
                        "attribution": mode,
                        "block": b + 1,
                        "scale": scale_name,
                        "mean_delta_excess": float(np.mean(delta[:, b])),
                        "median_delta_excess": float(np.median(delta[:, b])),
                        "delta_positive_ratio": float(np.mean(delta[:, b] > 0)),
                    }
                )

            if mode in {"mean", "topk_02", "max"}:
                for i, original_idx in enumerate(idx):
                    srow = {
                        "dataset": spec.name,
                        "injection": inj_name,
                        "attribution": mode,
                        "sample_index": int(original_idx),
                        "unit": int(eval_split.unit[original_idx]),
                        "step": float(eval_split.step[original_idx]),
                        "dominant_block": int(dominant[i] + 1),
                        "dominant_scale": scale_names[int(dominant[i])],
                        "target_hit": bool(hit[i]),
                        "total_nll_delta": float(inj_total[i] - clean_total[i]),
                    }
                    for b, scale_name in enumerate(scale_names):
                        srow[f"block{b + 1}_{scale_name}_delta_excess"] = float(delta[i, b])
                    sample_rows.append(srow)

        # Mixed policy is computed after per-mode rows so it can choose mode by injection.
        policy = "scale_aware"
        selected_clean = select_mode_scores(clean_stats, policy, inj_name)
        selected_inj = select_mode_scores(inj_stats, policy, inj_name)
        selected_mode = {"short_pulse": "max", "slow_drift": "topk_10", "long_degradation": "mean"}[inj_name]
        med, scale = robust[selected_mode]
        delta = robust_excess(selected_inj, med, scale) - robust_excess(selected_clean, med, scale)
        dominant = np.nanargmax(delta, axis=1)
        target_idx = targets[inj_name]
        hit = np.isin(dominant, target_idx)
        dom_count = pd.Series([scale_names[i] for i in dominant]).value_counts(normalize=True)
        row = {
            "dataset": spec.name,
            "injection": inj_name,
            "attribution": policy,
            "selected_stat": selected_mode,
            "n_windows": int(len(x_clean)),
            "target_scales": "+".join(scale_names[i] for i in target_idx),
            "target_hit_ratio": float(np.mean(hit)),
            "total_nll_delta_mean": float(np.mean(inj_total - clean_total)),
        }
        for scale_name in scale_names:
            row[f"{scale_name}_dominance_ratio"] = float(dom_count.get(scale_name, 0.0))
        dom_rows.append(row)

    dom_df = pd.DataFrame(dom_rows)
    block_df = pd.DataFrame(block_rows)
    sample_df = pd.DataFrame(sample_rows)
    dom_df.to_csv(dataset_dir / "local_attribution_dominant_summary.csv", index=False)
    block_df.to_csv(dataset_dir / "local_attribution_block_delta_summary.csv", index=False)
    sample_df.to_csv(dataset_dir / "local_attribution_window_response.csv", index=False)
    return block_df, dom_df, sample_df


def markdown_table(df: pd.DataFrame, cols: List[str]) -> str:
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df[cols].iterrows():
        vals = []
        for col in cols:
            v = row[col] if col in row else ""
            if isinstance(v, (float, np.floating)):
                vals.append(f"{float(v):.4f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def plot_short_pulse_policy_comparison(dom_df: pd.DataFrame) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sub = dom_df[dom_df["injection"] == "short_pulse"].copy()
    order = ["same_mean", "same_topk_02", "same_max", "scale_aware"]
    datasets = list(sub["dataset"].drop_duplicates())
    x = np.arange(len(datasets))
    width = 0.18

    fig, ax = plt.subplots(figsize=(10.0, 4.8))
    colors = ["#64748B", "#2563EB", "#7C3AED", "#16A34A"]
    for offset, policy, color in zip(np.linspace(-1.5, 1.5, len(order)) * width, order, colors):
        vals = []
        for dataset in datasets:
            row = sub[(sub["dataset"] == dataset) & (sub["attribution"] == policy)]
            vals.append(float(row["target_hit_ratio"].iloc[0]) if len(row) else np.nan)
        ax.bar(x + offset, vals, width, label=policy.replace("_", " "), color=color, edgecolor="#111827", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Short-pulse shallow-block hit ratio", fontsize=12, fontweight="bold")
    ax.set_title("Does local code length improve short-pulse localization?", fontsize=14, fontweight="bold")
    ax.legend(frameon=True, fontsize=9)
    ax.grid(axis="y", color="#D1D5DB", alpha=0.6)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.2)
        spine.set_color("#111827")
    fig.tight_layout()
    path = OUT_DIR / "short_pulse_local_attribution_policy_comparison.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_scale_aware_dominance(dom_df: pd.DataFrame) -> Path:
    sub = dom_df[dom_df["attribution"] == "scale_aware"].copy()
    scale_cols = [c for c in sub.columns if c.endswith("_dominance_ratio")]
    labels = []
    mat = []
    for _, row in sub.iterrows():
        labels.append(f"{row['dataset']}\n{row['injection'].replace('_', ' ')}")
        mat.append([float(row[c]) * 100.0 for c in scale_cols])
    mat = np.asarray(mat)
    fig, ax = plt.subplots(figsize=(9.2, 7.0))
    im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=100)
    ax.set_xticks(np.arange(len(scale_cols)))
    ax.set_xticklabels([c.replace("_dominance_ratio", "") for c in scale_cols], fontsize=10, fontweight="bold")
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=8.8, fontweight="bold")
    ax.set_title("Scale-aware attribution: dominant block ratio", fontsize=14, fontweight="bold")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            color = "white" if mat[i, j] > 55 else "#111827"
            ax.text(j, i, f"{mat[i, j]:.0f}%", ha="center", va="center", fontsize=9, fontweight="bold", color=color)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.015)
    cbar.set_label("Dominant windows (%)", fontsize=10, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.2)
        spine.set_color("#111827")
    fig.tight_layout()
    path = OUT_DIR / "scale_aware_dominant_block_ratio.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def write_analysis(block_df: pd.DataFrame, dom_df: pd.DataFrame, fig_paths: List[Path]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    md = OUT_DIR / "local_attribution_analysis.md"
    short = dom_df[dom_df["injection"] == "short_pulse"].copy()
    pivot = short.pivot_table(index="dataset", columns="attribution", values="target_hit_ratio", aggfunc="first").reset_index()
    scale_aware = dom_df[dom_df["attribution"] == "scale_aware"].copy()
    cols = [
        "dataset",
        "injection",
        "selected_stat",
        "target_scales",
        "target_hit_ratio",
        "short_dominance_ratio",
        "middle-short_dominance_ratio",
        "middle-long_dominance_ratio",
        "long_dominance_ratio",
    ]
    with md.open("w", encoding="utf-8") as f:
        f.write("# 局部码长归因实验：短脉冲异常是否更集中到浅层 block\n\n")
        f.write("## 修改点\n\n")
        f.write("原实验使用每个 block 的平均 latent NLL。短脉冲只影响极少数时间位置，平均统计会被大量正常 latent 稀释。")
        f.write("本实验新增 element-wise block code length，并比较 `mean`、`topk_02`、`max` 与 `scale_aware` 四种归因策略。\n\n")
        f.write("- `mean`: block 内全部 latent 码长平均，适合持续退化；\n")
        f.write("- `topk_02`: block 内最高 2% latent 码长平均，适合局部脉冲；\n")
        f.write("- `max`: block 内最大 latent 码长，最敏感但可能受噪声影响；\n")
        f.write("- `scale_aware`: 短脉冲用 `max`，缓慢漂移用 `topk_10`，长期退化用 `mean`。\n\n")
        f.write("## 短脉冲浅层命中率对比\n\n")
        f.write(markdown_table(pivot, list(pivot.columns)))
        f.write("\n\n## scale-aware 策略的主导尺度\n\n")
        f.write(markdown_table(scale_aware, cols))
        f.write("\n\n## 可视化\n\n")
        for path in fig_paths:
            f.write(f"- `{path}`\n")
        f.write("\n## 结论\n\n")
        f.write("局部/top-k 码长可以缓解短脉冲被平均码长稀释的问题，但是否稳定回到浅层 block 取决于数据集。")
        f.write("如果 `topk_02` 或 `max` 仍不能使短脉冲主要落在 block1，说明问题不只是统计稀释，还包括 squeeze 后的尺度耦合、训练数据中的正常冲击扰动，以及当前 Glow 缺少显式尺度监督。\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Local code-length attribution for injected anomalies")
    parser.add_argument("--max_samples", type=int, default=128)
    parser.add_argument("--datasets", nargs="*", default=["milling", "ims", "ncmapss"], choices=["milling", "ims", "ncmapss"])
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wanted = set(args.datasets)
    block_frames, dom_frames, sample_frames = [], [], []
    for spec in DATASETS:
        if spec.dataset_arg not in wanted:
            continue
        print(f"Running local attribution injection experiment: {spec.name}")
        block_df, dom_df, sample_df = analyze_dataset(spec, args.max_samples)
        block_frames.append(block_df)
        dom_frames.append(dom_df)
        sample_frames.append(sample_df)

    all_block = pd.concat(block_frames, ignore_index=True)
    all_dom = pd.concat(dom_frames, ignore_index=True)
    all_sample = pd.concat(sample_frames, ignore_index=True)
    all_block.to_csv(OUT_DIR / "local_attribution_block_delta_summary.csv", index=False)
    all_dom.to_csv(OUT_DIR / "local_attribution_dominant_summary.csv", index=False)
    all_sample.to_csv(OUT_DIR / "local_attribution_window_response.csv", index=False)
    fig_paths = [plot_short_pulse_policy_comparison(all_dom), plot_scale_aware_dominance(all_dom)]
    write_analysis(all_block, all_dom, fig_paths)
    print(f"Wrote {OUT_DIR / 'local_attribution_analysis.md'}")
    for path in fig_paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
