#!/usr/bin/env python3
# Multiscale conditional Glow for N-CMAPSS HDF5 RUL prediction.

import argparse
import csv
import json
import math
import random
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from model_c_z import Glow
from train_cmapss_multiscale_glow_rul_v2 import PooledRULHead, nasa_score


DEFAULT_DATA_DIR = (
    "/home/user/下载/PHM（复件）/"
    "17. Turbofan Engine Degradation Simulation Data Set 2/data_set"
)


def decode_names(values):
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]


def fit_standardizer(x, eps=1e-8):
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    std = np.where(std < eps, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def standardize(x, mean, std):
    return ((x - mean) / std).astype(np.float32)


def load_ncmapss_arrays(h5_path, split, x_mode, cond_mode):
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
    elif cond_mode == "w_fc_hs_cycle":
        cond = np.concatenate([w, a[:, 2:4], a[:, 1:2]], axis=1)
        cond_names = w_names + a_names[2:4] + [a_names[1]]
    else:
        raise ValueError(f"Unknown cond_mode: {cond_mode}")

    return {
        "x": x,
        "cond": cond.astype(np.float32),
        "rul": y,
        "unit": a[:, 0].astype(np.int64),
        "cycle": a[:, 1].astype(np.int64),
        "x_names": x_names,
        "cond_names": cond_names,
    }


def choose_val_units(units, val_units, seed):
    unique_units = np.unique(units)
    n_val = min(max(int(val_units), 0), max(len(unique_units) - 1, 0))
    if n_val == 0:
        return np.asarray([], dtype=np.int64)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(unique_units, size=n_val, replace=False)).astype(np.int64)


def build_window_starts(units, window, stride, include_units=None, max_windows_per_unit=0, seed=42):
    starts = []
    out_units = []
    end_cycles = []
    unique_units = np.unique(units)
    include = None if include_units is None else set(int(u) for u in include_units)
    rng = np.random.default_rng(seed)

    for unit in unique_units:
        if include is not None and int(unit) not in include:
            continue
        idx = np.where(units == unit)[0]
        if len(idx) < window:
            continue
        unit_starts = np.arange(idx[0], idx[-1] - window + 2, stride, dtype=np.int64)
        if max_windows_per_unit > 0 and len(unit_starts) > max_windows_per_unit:
            take = rng.choice(len(unit_starts), size=max_windows_per_unit, replace=False)
            unit_starts = np.sort(unit_starts[take])
        starts.append(unit_starts)
        out_units.append(np.full(len(unit_starts), int(unit), dtype=np.int64))
        end_cycles.append(unit_starts + window - 1)

    if not starts:
        raise ValueError("No windows were built. Reduce --window or --stride.")
    return (
        np.concatenate(starts).astype(np.int64),
        np.concatenate(out_units).astype(np.int64),
        np.concatenate(end_cycles).astype(np.int64),
    )


def build_last_window_starts(units, window):
    starts = []
    out_units = []
    for unit in np.unique(units):
        idx = np.where(units == unit)[0]
        if len(idx) < window:
            continue
        starts.append(idx[-window])
        out_units.append(int(unit))
    if not starts:
        raise ValueError("No last windows were built. Reduce --window.")
    starts = np.asarray(starts, dtype=np.int64)
    return starts, np.asarray(out_units, dtype=np.int64), starts + window - 1


class NCmapssWindowDataset(Dataset):
    def __init__(self, arrays, starts, units, end_rows, rul_cap, window):
        self.x = arrays["x"]
        self.cond = arrays["cond"]
        self.rul = arrays["rul"]
        self.cycle = arrays["cycle"]
        self.starts = starts.astype(np.int64)
        self.units = units.astype(np.int64)
        self.end_rows = end_rows.astype(np.int64)
        self.rul_cap = float(rul_cap)
        self.window = int(window)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx):
        start = int(self.starts[idx])
        end = start + self.window
        end_row = int(self.end_rows[idx])
        x = torch.from_numpy(self.x[start:end].T[:, None, :])
        cond = torch.from_numpy(self.cond[start:end].T[:, None, :])
        raw_rul = float(min(self.rul[end_row], self.rul_cap))
        rul = torch.tensor(raw_rul / self.rul_cap, dtype=torch.float32)
        return (
            x,
            cond,
            rul,
            torch.tensor(raw_rul, dtype=torch.float32),
            torch.tensor(int(self.units[idx]), dtype=torch.long),
            torch.tensor(int(self.cycle[end_row]), dtype=torch.long),
        )


@torch.no_grad()
def evaluate(glow, head, loader, device, rul_cap):
    glow.eval()
    head.eval()
    preds, trues, units, end_cycles = [], [], [], []
    for xb, yb, _, rul_raw, unit, end_cycle in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        _, _, z_list, _ = glow(xb, yb)
        pred = head(z_list, xb).detach().cpu().numpy() * float(rul_cap)
        preds.append(pred)
        trues.append(rul_raw.numpy())
        units.append(unit.numpy())
        end_cycles.append(end_cycle.numpy())

    pred = np.concatenate(preds)
    true = np.concatenate(trues)
    err = pred - true
    abs_err = np.abs(err)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((true - true.mean()) ** 2))
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(abs_err)),
        "r2": float(1.0 - ss_res / max(ss_tot, 1e-12)),
        "nasa_score": nasa_score(pred, true),
        "acc_5": float(np.mean(abs_err <= 5.0)),
        "acc_10": float(np.mean(abs_err <= 10.0)),
        "acc_20": float(np.mean(abs_err <= 20.0)),
        "pred": pred,
        "true": true,
        "unit": np.concatenate(units),
        "end_cycle": np.concatenate(end_cycles),
    }


def save_predictions(path, result):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["unit", "end_cycle", "true_rul", "pred_rul", "error"])
        for unit, end_cycle, true, pred in zip(
            result["unit"], result["end_cycle"], result["true"], result["pred"]
        ):
            writer.writerow([int(unit), int(end_cycle), float(true), float(pred), float(pred - true)])


def make_loaders(args):
    h5_path = Path(args.data_dir) / args.h5_file
    dev = load_ncmapss_arrays(h5_path, "dev", args.x_mode, args.cond_mode)
    test = load_ncmapss_arrays(h5_path, "test", args.x_mode, args.cond_mode)

    val_units = choose_val_units(dev["unit"], args.val_units, args.seed)
    fit_mask = ~np.isin(dev["unit"], val_units)
    x_mean, x_std = fit_standardizer(dev["x"][fit_mask])
    cond_mean, cond_std = fit_standardizer(dev["cond"][fit_mask])
    dev["x"] = standardize(dev["x"], x_mean, x_std)
    dev["cond"] = standardize(dev["cond"], cond_mean, cond_std)
    test["x"] = standardize(test["x"], x_mean, x_std)
    test["cond"] = standardize(test["cond"], cond_mean, cond_std)

    fit_units = np.setdiff1d(np.unique(dev["unit"]), val_units)
    train_starts, train_units, train_ends = build_window_starts(
        dev["unit"], args.window, args.stride,
        include_units=fit_units,
        max_windows_per_unit=args.max_train_windows_per_unit,
        seed=args.seed,
    )
    val_ds = None
    if len(val_units):
        val_starts, val_u, val_ends = build_window_starts(
            dev["unit"], args.window, args.val_stride,
            include_units=val_units,
            max_windows_per_unit=args.max_val_windows_per_unit,
            seed=args.seed + 1,
        )
        val_ds = NCmapssWindowDataset(dev, val_starts, val_u, val_ends, args.rul_cap, args.window)

    if args.test_last_only:
        test_starts, test_u, test_ends = build_last_window_starts(test["unit"], args.window)
    else:
        test_starts, test_u, test_ends = build_window_starts(
            test["unit"], args.window, args.test_stride,
            max_windows_per_unit=args.max_test_windows_per_unit,
            seed=args.seed + 2,
        )

    train_ds = NCmapssWindowDataset(dev, train_starts, train_units, train_ends, args.rul_cap, args.window)
    test_ds = NCmapssWindowDataset(test, test_starts, test_u, test_ends, args.rul_cap, args.window)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True, drop_last=True,
        num_workers=args.num_workers, pin_memory=True,
    )
    val_loader = None
    if val_ds is not None:
        val_loader = DataLoader(
            val_ds, batch_size=args.batch, shuffle=False, drop_last=False,
            num_workers=args.num_workers, pin_memory=True,
        )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch, shuffle=False, drop_last=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    meta = {
        "h5_file": args.h5_file,
        "x_mode": args.x_mode,
        "cond_mode": args.cond_mode,
        "x_channels": int(dev["x"].shape[1]),
        "y_channels": int(dev["cond"].shape[1]),
        "window": args.window,
        "stride": args.stride,
        "val_stride": args.val_stride,
        "test_stride": args.test_stride,
        "train_windows": len(train_ds),
        "val_windows": 0 if val_ds is None else len(val_ds),
        "test_windows": len(test_ds),
        "dev_units": np.unique(dev["unit"]).astype(int).tolist(),
        "fit_units": fit_units.astype(int).tolist(),
        "val_units": val_units.astype(int).tolist(),
        "test_units": np.unique(test["unit"]).astype(int).tolist(),
        "x_names": dev["x_names"],
        "cond_names": dev["cond_names"],
        "x_mean": x_mean.reshape(-1).tolist(),
        "x_std": x_std.reshape(-1).tolist(),
        "cond_mean": cond_mean.reshape(-1).tolist(),
        "cond_std": cond_std.reshape(-1).tolist(),
        "test_last_only": bool(args.test_last_only),
    }
    return train_loader, val_loader, test_loader, meta


def train(args):
    if args.window % (2 ** args.n_block) != 0:
        raise ValueError("--window must be divisible by 2 ** --n_block")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    train_loader, val_loader, test_loader, meta = make_loaders(args)
    with open(out_dir / "data_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    glow = Glow(
        meta["x_channels"], args.n_flow, args.n_block,
        y_channels=meta["y_channels"], affine=True,
        s_eps=args.s_eps, scale_mode=args.scale_mode,
        scale_bound_m=args.scale_bound_m, t_bound=args.t_bound,
    ).to(device)
    head = PooledRULHead(
        x_channels=meta["x_channels"], n_block=args.n_block,
        hidden=args.head_hidden, feature_mode=args.feature_mode,
        pool_bins=args.pool_bins, dropout=args.dropout,
        raw_channels=meta["x_channels"] if args.raw_branch else 0,
        raw_hidden=args.raw_hidden,
    ).to(device)

    optimizer = optim.AdamW(
        list(glow.parameters()) + list(head.parameters()),
        lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.99),
    )
    n_pixel = meta["x_channels"] * args.window
    best_val_rmse = float("inf")
    best_test_rmse = float("inf")

    with open(out_dir / "train_log.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch", "global_step", "train_loss", "train_bpd", "train_rul_mse",
            "val_rmse", "val_mae", "val_r2",
            "test_rmse", "test_mae", "test_r2", "test_nasa_score",
            "test_acc_5", "test_acc_10", "test_acc_20",
        ])

        global_step = 0
        stop_training = False
        for epoch in range(1, args.epochs + 1):
            glow.train()
            head.train()
            loss_sum = bpd_sum = mse_sum = n_seen = 0.0
            pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False)
            for xb, yb, rul, _, _, _ in pbar:
                if args.iter > 0 and global_step >= args.iter:
                    stop_training = True
                    break

                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                rul = rul.to(device, non_blocking=True)

                log_p, logdet, z_list, _ = glow(xb, yb)
                bpd = (-(log_p + logdet) / (math.log(2) * n_pixel)).mean()
                pred = head(z_list, xb)
                rul_mse = torch.mean((pred - rul) ** 2)
                loss = args.nll_weight * bpd + args.rul_weight * rul_mse

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(glow.parameters()) + list(head.parameters()), args.clip)
                optimizer.step()
                global_step += 1

                bs = xb.size(0)
                loss_sum += float(loss.item()) * bs
                bpd_sum += float(bpd.item()) * bs
                mse_sum += float(rul_mse.item()) * bs
                n_seen += bs
                pbar.set_postfix(loss=loss_sum / n_seen, bpd=bpd_sum / n_seen, mse=mse_sum / n_seen)

                if args.eval_every_steps > 0 and global_step % args.eval_every_steps == 0:
                    eval_loader = val_loader if val_loader is not None else test_loader
                    eval_res = evaluate(glow, head, eval_loader, device, args.rul_cap)
                    print(
                        f"step {global_step:05d} "
                        f"val_rmse={eval_res['rmse']:.3f} val_mae={eval_res['mae']:.3f}"
                    )

            if n_seen == 0:
                break

            val_res = evaluate(glow, head, val_loader, device, args.rul_cap) if val_loader is not None else None
            test_res = evaluate(glow, head, test_loader, device, args.rul_cap)
            select_rmse = val_res["rmse"] if val_res is not None else test_res["rmse"]
            writer.writerow([
                epoch, global_step, loss_sum / n_seen, bpd_sum / n_seen, mse_sum / n_seen,
                "" if val_res is None else val_res["rmse"],
                "" if val_res is None else val_res["mae"],
                "" if val_res is None else val_res["r2"],
                test_res["rmse"], test_res["mae"], test_res["r2"], test_res["nasa_score"],
                test_res["acc_5"], test_res["acc_10"], test_res["acc_20"],
            ])
            f.flush()

            print(
                f"epoch {epoch:03d} step={global_step:05d} "
                f"loss={loss_sum / n_seen:.5f} bpd={bpd_sum / n_seen:.5f} "
                f"rul_mse={mse_sum / n_seen:.5f} val_rmse={select_rmse:.3f} "
                f"test_rmse={test_res['rmse']:.3f} test_mae={test_res['mae']:.3f} "
                f"test_r2={test_res['r2']:.3f} acc@10={test_res['acc_10']:.3f}"
            )

            if test_res["rmse"] < best_test_rmse:
                best_test_rmse = test_res["rmse"]

            if select_rmse < best_val_rmse - args.min_delta:
                best_val_rmse = select_rmse
                save_predictions(out_dir / "best_test_predictions.csv", test_res)
                torch.save(
                    {
                        "glow": glow.state_dict(),
                        "head": head.state_dict(),
                        "args": vars(args),
                        "meta": meta,
                        "val_metrics": None if val_res is None else {
                            k: v for k, v in val_res.items() if k not in {"pred", "true", "unit", "end_cycle"}
                        },
                        "test_metrics": {
                            k: v for k, v in test_res.items() if k not in {"pred", "true", "unit", "end_cycle"}
                        },
                    },
                    out_dir / "best_model.pt",
                )

            if stop_training:
                break

    best_path = out_dir / "best_model.pt"
    if best_path.exists() and not args.no_load_best_final:
        ckpt = torch.load(best_path, map_location=device)
        glow.load_state_dict(ckpt["glow"])
        head.load_state_dict(ckpt["head"])

    test_res = evaluate(glow, head, test_loader, device, args.rul_cap)
    save_predictions(out_dir / "final_test_predictions.csv", test_res)
    final_metrics = {
        "test_rmse": test_res["rmse"],
        "test_mae": test_res["mae"],
        "test_r2": test_res["r2"],
        "test_nasa_score": test_res["nasa_score"],
        "test_acc_5": test_res["acc_5"],
        "test_acc_10": test_res["acc_10"],
        "test_acc_20": test_res["acc_20"],
        "best_val_rmse": best_val_rmse,
        "best_test_rmse_observed": best_test_rmse,
    }
    with open(out_dir / "final_metrics.json", "w") as f:
        json.dump(final_metrics, f, indent=2)
    print(json.dumps(final_metrics, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(description="N-CMAPSS multiscale conditional Glow + RUL head")
    parser.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--h5_file", default="N-CMAPSS_DS01-005.h5")
    parser.add_argument("--out_dir", default="runs/ncmapss_glow_rul_ds01")
    parser.add_argument("--x_mode", choices=["physical", "virtual", "all"], default="all")
    parser.add_argument("--cond_mode", choices=["w", "w_fc", "w_fc_hs", "w_fc_hs_cycle"], default="w_fc_hs_cycle")
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--val_stride", type=int, default=2048)
    parser.add_argument("--test_stride", type=int, default=4096)
    parser.add_argument("--test_last_only", action="store_true")
    parser.add_argument("--max_train_windows_per_unit", type=int, default=0)
    parser.add_argument("--max_val_windows_per_unit", type=int, default=256)
    parser.add_argument("--max_test_windows_per_unit", type=int, default=256)
    parser.add_argument("--rul_cap", type=float, default=100.0)
    parser.add_argument("--feature_mode", choices=["top", "all"], default="all")
    parser.add_argument("--pool_bins", type=int, default=8)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--iter", type=int, default=1000)
    parser.add_argument("--eval_every_steps", type=int, default=500)
    parser.add_argument("--n_flow", type=int, default=3)
    parser.add_argument("--n_block", type=int, default=4)
    parser.add_argument("--head_hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--raw_branch", action="store_true")
    parser.add_argument("--raw_hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--nll_weight", type=float, default=0.01)
    parser.add_argument("--rul_weight", type=float, default=1.0)
    parser.add_argument("--val_units", type=int, default=1)
    parser.add_argument("--min_delta", type=float, default=1e-3)
    parser.add_argument("--no_load_best_final", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--s_eps", type=float, default=0.03)
    parser.add_argument("--scale_mode", choices=["sym", "shrink"], default="sym")
    parser.add_argument("--scale_bound_m", type=float, default=0.5)
    parser.add_argument("--t_bound", type=float, default=3.0)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
