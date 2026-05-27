#!/usr/bin/env python3
"""Glow method ablations on the same full raw-window data pipeline.

This wrapper calls the existing full-input training code while monkey-patching
only the requested experimental factors.  It supports resumable all-dataset
runs and writes one row per data set and variant.

Variants:
  proposed_retrain       original conditional multi-scale Glow pipeline
  w_o_condition          replace every condition channel by zeros
  w_o_haar_hierarchy     use one Glow block, removing the multi-scale hierarchy
  standard_squeeze       replace Haar low/high squeeze with even/odd squeeze
  w_o_block_level_score  train original model but score with total Glow score
  w_o_raw_residual       train original model but score with wavelet_detail score

The official paper table may use previously completed Proposed metrics for the
final row, but this script gives complete code for the requested ablations.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPT = ROOT / "for_paper/per_dataset_code/cmapss_fd001/train_cmapss_fd001_full_input.py"
MODEL_SCRIPT = ROOT / "for_paper/per_dataset_code/cmapss_fd001/model_c_z.py"


def load_modules():
    sys.path.insert(0, str(TRAIN_SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("phm_full_input_train_ablation", TRAIN_SCRIPT)
    train_mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = train_mod
    spec.loader.exec_module(train_mod)
    import model_c_z

    return train_mod, model_c_z


def patch_zero_condition(train_mod):
    original = train_mod.make_data

    def patched(args):
        train, val, eval_split, meta = original(args)
        def z(split):
            split.y = np.zeros((split.y.shape[0], 1, split.y.shape[2]), dtype=np.float32)
            return split
        train, val, eval_split = z(train), z(val), z(eval_split)
        meta = dict(meta)
        meta["y_channels"] = 1
        meta["condition_ablation"] = "all condition channels replaced by zero"
        return train, val, eval_split, meta

    train_mod.make_data = patched
    return original


def patch_standard_squeeze(model_mod):
    block = model_mod.Block
    original_squeeze = block.squeeze1d
    original_unsqueeze = block.unsqueeze1d

    @staticmethod
    def standard_squeeze1d(x):
        _, _, h, t = x.shape
        assert h == 1 and (t % 2 == 0)
        return np_to_torch_cat(x[..., 0::2], x[..., 1::2])

    @staticmethod
    def standard_unsqueeze1d(x):
        b, c2, h, t2 = x.shape
        assert h == 1 and c2 % 2 == 0
        a, bpart = x.chunk(2, dim=1)
        out = x.new_empty((b, c2 // 2, h, t2 * 2))
        out[..., 0::2] = a
        out[..., 1::2] = bpart
        return out.contiguous()

    def np_to_torch_cat(a, b):
        import torch

        return torch.cat([a, b], dim=1).contiguous()

    block.squeeze1d = standard_squeeze1d
    block.unsqueeze1d = standard_unsqueeze1d
    return original_squeeze, original_unsqueeze


def metrics_row(dataset: str, variant: str, metrics: Dict[str, float], out_dir: Path) -> Dict[str, object]:
    run_dir = out_dir / variant / dataset
    model_path = run_dir / "best_glow.pt"
    model_bytes = model_path.stat().st_size if model_path.exists() else 0
    row = {
        "dataset": dataset,
        "variant": variant,
        "roc_auc": metrics.get("roc_auc", np.nan),
        "pr_auc": metrics.get("pr_auc", np.nan),
        "f1": metrics.get("f1", np.nan),
        "precision": metrics.get("precision", np.nan),
        "recall": metrics.get("recall", np.nan),
        "accuracy": metrics.get("accuracy", np.nan),
        "false_alarm_rate": metrics.get("false_alarm_rate", np.nan),
        "missed_alarm_rate": metrics.get("missed_alarm_rate", np.nan),
        "global_step": metrics.get("global_step", np.nan),
        "train_windows": metrics.get("train_windows", np.nan),
        "eval_windows": metrics.get("eval_windows", np.nan),
        "model_size_mb": model_bytes / (1024 * 1024),
    }
    return row


def run_one(train_mod, model_mod, dataset: str, variant: str, args: argparse.Namespace) -> Dict[str, object]:
    run_root = Path(args.out_dir) / variant
    ds_args = train_mod.parse_args([])
    ds_args.dataset = dataset
    ds_args.phm_root = str(ROOT / "PHM")
    ds_args.ncmapss_data_dir = str(ROOT / "PHM/17. Turbofan Engine Degradation Simulation Data Set 2/data_set")
    ds_args.out_dir = str(run_root)
    ds_args.epochs = args.epochs
    ds_args.iter = args.iter
    ds_args.num_workers = 0
    ds_args.cpu = args.cpu
    ds_args.window = args.window
    ds_args.batch = args.batch
    ds_args.seed = args.seed

    if variant == "w_o_block_level_score":
        ds_args.final_score_mode = "glow"
        ds_args.score_mode = "total"
    elif variant == "w_o_raw_residual":
        ds_args.final_score_mode = "wavelet_detail"
    elif variant == "w_o_haar_hierarchy":
        ds_args.n_block = 1

    original_make_data = None
    original_sq = None
    if variant == "w_o_condition":
        original_make_data = patch_zero_condition(train_mod)
    if variant == "standard_squeeze":
        original_sq = patch_standard_squeeze(model_mod)

    try:
        metrics = train_mod.train_one(ds_args)
    finally:
        if original_make_data is not None:
            train_mod.make_data = original_make_data
        if original_sq is not None:
            model_mod.Block.squeeze1d, model_mod.Block.unsqueeze1d = original_sq

    return metrics_row(dataset, variant, metrics, Path(args.out_dir))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="runs/supplemental_glow_ablations_20260520")
    parser.add_argument("--datasets", default="all")
    parser.add_argument(
        "--variants",
        default="w_o_condition,w_o_haar_hierarchy,w_o_block_level_score,w_o_raw_residual,standard_squeeze",
    )
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--iter", type=int, default=1000)
    parser.add_argument("--window", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_mod, model_mod = load_modules()
    datasets = train_mod.RAW_DATASETS if args.datasets == "all" else [d.strip() for d in args.datasets.split(",") if d.strip()]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    metrics_path = out_dir / "glow_method_ablation_metrics.csv"
    rows = pd.read_csv(metrics_path).to_dict("records") if metrics_path.exists() else []
    done = {(r["dataset"], r["variant"]) for r in rows}
    for variant in variants:
        for dataset in datasets:
            if (dataset, variant) in done and not args.force:
                print(f"[skip] {dataset} {variant}", flush=True)
                continue
            try:
                print(f"[run] {dataset} {variant}", flush=True)
                row = run_one(train_mod, model_mod, dataset, variant, args)
                rows = [r for r in rows if not (r["dataset"] == dataset and r["variant"] == variant)]
                rows.append(row)
                pd.DataFrame(rows).to_csv(metrics_path, index=False)
            except Exception as exc:
                print(f"[error] {dataset} {variant}: {exc}", flush=True)
                err = out_dir / "errors.csv"
                old = pd.read_csv(err) if err.exists() else pd.DataFrame()
                pd.concat(
                    [old, pd.DataFrame([{"dataset": dataset, "variant": variant, "error": repr(exc)}])],
                    ignore_index=True,
                ).to_csv(err, index=False)


if __name__ == "__main__":
    main()
