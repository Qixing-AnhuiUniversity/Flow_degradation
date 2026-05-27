#!/usr/bin/env python3
# Stronger multiscale conditional Glow for C-MAPSS RUL prediction.
#
# The Glow backbone models p(sensor window | operating settings).  A small
# supervised head reads the top latent block by default and predicts capped RUL.

import argparse
import csv
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from model_c_z import Glow


USEFUL_SENSOR_IDS = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]


def load_cmapss_table(path):
    arr = np.loadtxt(path, dtype=np.float32)
    unit = arr[:, 0].astype(np.int64)
    cycle = arr[:, 1].astype(np.int64)
    settings = arr[:, 2:5].astype(np.float32)
    sensors = arr[:, 5:26].astype(np.float32)
    return unit, cycle, settings, sensors


def fit_standardizer(x, eps=1e-8):
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    std = np.where(std < eps, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def standardize(x, mean, std):
    return ((x - mean) / std).astype(np.float32)


def train_rul_by_row(unit, cycle, rul_cap):
    out = np.zeros_like(cycle, dtype=np.float32)
    for u in np.unique(unit):
        idx = np.where(unit == u)[0]
        max_cycle = cycle[idx].max()
        out[idx] = max_cycle - cycle[idx]
    return np.minimum(out, float(rul_cap)).astype(np.float32)


def select_sensors(sensors, mode):
    if mode == "all":
        return sensors
    cols = [sid - 1 for sid in USEFUL_SENSOR_IDS]
    return sensors[:, cols]


def build_train_windows(unit, settings, sensors, rul, window, stride):
    xs, ys, rs, us, ends = [], [], [], [], []
    for u in np.unique(unit):
        idx = np.where(unit == u)[0]
        n = len(idx)
        for start in range(0, n - window + 1, stride):
            sl = idx[start:start + window]
            xs.append(sensors[sl].T)
            ys.append(settings[sl].T)
            rs.append(rul[sl[-1]])
            us.append(int(u))
            ends.append(int(start + window))
    return (
        np.stack(xs).astype(np.float32),
        np.stack(ys).astype(np.float32),
        np.asarray(rs, dtype=np.float32),
        np.asarray(us, dtype=np.int64),
        np.asarray(ends, dtype=np.int64),
    )


def build_test_last_windows(unit, settings, sensors, final_rul, window, rul_cap):
    xs, ys, rs, us, ends = [], [], [], [], []
    units = np.unique(unit)
    if len(units) != len(final_rul):
        raise ValueError(f"RUL labels count {len(final_rul)} != test units {len(units)}")
    for label_idx, u in enumerate(units):
        idx = np.where(unit == u)[0]
        if len(idx) < window:
            pad = window - len(idx)
            sens_win = np.concatenate([np.repeat(sensors[idx[:1]], pad, axis=0), sensors[idx]], axis=0)
            set_win = np.concatenate([np.repeat(settings[idx[:1]], pad, axis=0), settings[idx]], axis=0)
        else:
            sl = idx[-window:]
            sens_win = sensors[sl]
            set_win = settings[sl]
        xs.append(sens_win.T)
        ys.append(set_win.T)
        rs.append(min(float(final_rul[label_idx]), float(rul_cap)))
        us.append(int(u))
        ends.append(int(len(idx)))
    return (
        np.stack(xs).astype(np.float32),
        np.stack(ys).astype(np.float32),
        np.asarray(rs, dtype=np.float32),
        np.asarray(us, dtype=np.int64),
        np.asarray(ends, dtype=np.int64),
    )


class WindowDataset(Dataset):
    def __init__(self, x, y, rul, unit, end_cycle, rul_cap):
        self.x = torch.from_numpy(x[:, :, None, :])
        self.y = torch.from_numpy(y[:, :, None, :])
        self.rul = torch.from_numpy((rul / float(rul_cap)).astype(np.float32))
        self.rul_raw = torch.from_numpy(rul.astype(np.float32))
        self.unit = torch.from_numpy(unit)
        self.end_cycle = torch.from_numpy(end_cycle)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx], self.rul[idx], self.rul_raw[idx], self.unit[idx], self.end_cycle[idx]


class PooledRULHead(nn.Module):
    def __init__(
        self,
        x_channels,
        n_block,
        hidden=256,
        feature_mode="all",
        pool_bins=8,
        dropout=0.15,
        raw_channels=0,
        raw_hidden=128,
    ):
        super().__init__()
        self.feature_mode = feature_mode
        self.pool_bins = int(pool_bins)
        self.use_raw = raw_channels > 0
        if feature_mode == "top":
            latent_channels = 2 * x_channels
        elif feature_mode == "all":
            latent_channels = x_channels * (n_block + 1)
        else:
            raise ValueError(f"Unknown feature_mode: {feature_mode}")
        in_dim = latent_channels * (5 + self.pool_bins)
        if self.use_raw:
            self.raw_encoder = RawTCNEncoder(raw_channels, raw_hidden, dropout)
            in_dim += raw_hidden * 3
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    @staticmethod
    def summarize_z(z):
        z = z.squeeze(2)
        mean = z.mean(dim=-1)
        std = z.std(dim=-1, unbiased=False)
        last = z[..., -1]
        trend = z[..., -1] - z[..., 0]
        energy = torch.sqrt(torch.mean(z * z, dim=-1) + 1e-8)
        return torch.cat([mean, std, last, trend, energy], dim=1)

    def pooled_z(self, z):
        z = z.squeeze(2)
        pooled = torch.nn.functional.adaptive_avg_pool1d(z, self.pool_bins)
        return pooled.flatten(1)

    def forward(self, z_list, x=None):
        selected = [z_list[-1]] if self.feature_mode == "top" else z_list
        feat = torch.cat(
            [torch.cat([self.summarize_z(z), self.pooled_z(z)], dim=1) for z in selected],
            dim=1,
        )
        if self.use_raw:
            if x is None:
                raise ValueError("raw branch is enabled but x is None")
            feat = torch.cat([feat, self.raw_encoder(x)], dim=1)
        return torch.sigmoid(self.net(feat)).squeeze(1)


class RawTCNEncoder(nn.Module):
    def __init__(self, in_channels, hidden=128, dropout=0.15):
        super().__init__()
        self.in_proj = nn.Conv1d(in_channels, hidden, kernel_size=1)
        self.blocks = nn.ModuleList(
            [TemporalBlock(hidden, dilation=d, dropout=dropout) for d in (1, 2, 4, 8)]
        )

    def forward(self, x):
        x = x.squeeze(2)
        h = self.in_proj(x)
        for block in self.blocks:
            h = block(h)
        mean = h.mean(dim=-1)
        maxv = h.max(dim=-1).values
        last = h[..., -1]
        return torch.cat([mean, maxv, last], dim=1)


class TemporalBlock(nn.Module):
    def __init__(self, channels, dilation=1, dropout=0.15):
        super().__init__()
        padding = 2 * dilation
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=5, padding=padding, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.net(x)


def nasa_score(pred, true):
    d = pred - true
    score = np.where(d < 0.0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(np.sum(score))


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
    rmse = float(np.sqrt(np.mean((pred - true) ** 2)))
    mae = float(np.mean(np.abs(pred - true)))
    abs_err = np.abs(pred - true)
    ss_res = float(np.sum((true - pred) ** 2))
    ss_tot = float(np.sum((true - true.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return {
        "rmse": rmse,
        "mae": mae,
        "r2": float(r2),
        "nasa_score": nasa_score(pred, true),
        "acc_10": float(np.mean(abs_err <= 10.0)),
        "acc_20": float(np.mean(abs_err <= 20.0)),
        "acc_30": float(np.mean(abs_err <= 30.0)),
        "pred": pred,
        "true": true,
        "unit": np.concatenate(units),
        "end_cycle": np.concatenate(end_cycles),
    }


def make_loaders(args):
    data_dir = Path(args.data_dir)
    train_path = data_dir / f"train_{args.dataset}.txt"
    test_path = data_dir / f"test_{args.dataset}.txt"
    rul_path = data_dir / f"RUL_{args.dataset}.txt"

    tr_unit, tr_cycle, tr_set, tr_sens = load_cmapss_table(train_path)
    te_unit, te_cycle, te_set, te_sens = load_cmapss_table(test_path)
    te_final_rul = np.loadtxt(rul_path, dtype=np.float32)

    tr_sens = select_sensors(tr_sens, args.sensor_mode)
    te_sens = select_sensors(te_sens, args.sensor_mode)

    if args.add_cycle_channel:
        cycle_mean, cycle_std = fit_standardizer(tr_cycle[:, None].astype(np.float32))
        tr_cycle_feat = standardize(tr_cycle[:, None].astype(np.float32), cycle_mean, cycle_std)
        te_cycle_feat = standardize(te_cycle[:, None].astype(np.float32), cycle_mean, cycle_std)
        tr_sens = np.concatenate([tr_sens, tr_cycle_feat], axis=1)
        te_sens = np.concatenate([te_sens, te_cycle_feat], axis=1)

    sens_mean, sens_std = fit_standardizer(tr_sens)
    set_mean, set_std = fit_standardizer(tr_set)
    tr_sens = standardize(tr_sens, sens_mean, sens_std)
    te_sens = standardize(te_sens, sens_mean, sens_std)
    tr_set = standardize(tr_set, set_mean, set_std)
    te_set = standardize(te_set, set_mean, set_std)

    tr_rul = train_rul_by_row(tr_unit, tr_cycle, args.rul_cap)
    x_train, y_train, r_train, u_train, e_train = build_train_windows(
        tr_unit, tr_set, tr_sens, tr_rul, args.window, args.stride
    )
    x_test, y_test, r_test, u_test, e_test = build_test_last_windows(
        te_unit, te_set, te_sens, te_final_rul, args.window, args.rul_cap
    )

    full_train_ds = WindowDataset(x_train, y_train, r_train, u_train, e_train, args.rul_cap)
    test_ds = WindowDataset(x_test, y_test, r_test, u_test, e_test, args.rul_cap)

    unique_units = np.unique(u_train)
    rng = np.random.default_rng(args.seed)
    n_val_units = min(max(args.val_units, 0), max(len(unique_units) - 1, 0))
    if n_val_units > 0:
        val_units = np.sort(rng.choice(unique_units, size=n_val_units, replace=False))
        val_mask = np.isin(u_train, val_units)
        fit_idx = np.where(~val_mask)[0]
        val_idx = np.where(val_mask)[0]
    else:
        val_units = np.asarray([], dtype=np.int64)
        fit_idx = np.arange(len(full_train_ds))
        val_idx = np.arange(0)

    train_ds = Subset(full_train_ds, fit_idx.tolist())
    val_ds = Subset(full_train_ds, val_idx.tolist()) if len(val_idx) else None

    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True, drop_last=True,
        num_workers=args.num_workers, pin_memory=True
    )
    eval_train_loader = DataLoader(
        full_train_ds, batch_size=args.batch, shuffle=False, drop_last=False,
        num_workers=args.num_workers, pin_memory=True
    )
    val_loader = None
    if val_ds is not None:
        val_loader = DataLoader(
            val_ds, batch_size=args.batch, shuffle=False, drop_last=False,
            num_workers=args.num_workers, pin_memory=True
        )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch, shuffle=False, drop_last=False,
        num_workers=args.num_workers, pin_memory=True
    )

    meta = {
        "dataset": args.dataset,
        "sensor_mode": args.sensor_mode,
        "x_channels": int(x_train.shape[1]),
        "y_channels": int(y_train.shape[1]),
        "window": args.window,
        "stride": args.stride,
        "train_windows_total": len(full_train_ds),
        "train_windows_fit": len(train_ds),
        "val_windows": 0 if val_ds is None else len(val_ds),
        "val_units": val_units.astype(int).tolist(),
        "test_units": len(test_ds),
        "sensor_mean": sens_mean.reshape(-1).tolist(),
        "sensor_std": sens_std.reshape(-1).tolist(),
        "setting_mean": set_mean.reshape(-1).tolist(),
        "setting_std": set_std.reshape(-1).tolist(),
        "add_cycle_channel": bool(args.add_cycle_channel),
    }
    return train_loader, eval_train_loader, val_loader, test_loader, meta


def save_predictions(path, result):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["unit", "end_cycle", "true_rul", "pred_rul", "error"])
        for unit, end_cycle, true, pred in zip(
            result["unit"], result["end_cycle"], result["true"], result["pred"]
        ):
            writer.writerow([int(unit), int(end_cycle), float(true), float(pred), float(pred - true)])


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

    train_loader, eval_train_loader, val_loader, test_loader, meta = make_loaders(args)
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
        lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.99)
    )
    n_pixel = meta["x_channels"] * args.window
    best_val_rmse = float("inf")
    best_test_rmse = float("inf")
    stale_epochs = 0

    with open(out_dir / "train_log.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch", "global_step", "train_loss", "train_bpd", "train_rul_mse",
            "val_rmse", "val_mae", "val_r2",
            "test_rmse", "test_mae", "test_r2", "test_nasa_score",
            "test_acc_10", "test_acc_20", "test_acc_30"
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
                epoch,
                global_step,
                loss_sum / n_seen,
                bpd_sum / n_seen,
                mse_sum / n_seen,
                "" if val_res is None else val_res["rmse"],
                "" if val_res is None else val_res["mae"],
                "" if val_res is None else val_res["r2"],
                test_res["rmse"],
                test_res["mae"],
                test_res["r2"],
                test_res["nasa_score"],
                test_res["acc_10"],
                test_res["acc_20"],
                test_res["acc_30"],
            ])
            f.flush()

            print(
                f"epoch {epoch:03d} step={global_step:05d} "
                f"loss={loss_sum / n_seen:.5f} bpd={bpd_sum / n_seen:.5f} "
                f"rul_mse={mse_sum / n_seen:.5f} "
                f"val_rmse={select_rmse:.3f} "
                f"test_rmse={test_res['rmse']:.3f} test_mae={test_res['mae']:.3f} "
                f"test_r2={test_res['r2']:.3f} acc@20={test_res['acc_20']:.3f}"
            )

            if test_res["rmse"] < best_test_rmse:
                best_test_rmse = test_res["rmse"]

            if select_rmse < best_val_rmse - args.min_delta:
                best_val_rmse = select_rmse
                stale_epochs = 0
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
            else:
                stale_epochs += 1
                if args.early_patience > 0 and stale_epochs >= args.early_patience:
                    print(
                        f"early stopping at epoch {epoch}: "
                        f"best_val_rmse={best_val_rmse:.3f}, best_test_rmse={best_test_rmse:.3f}"
                    )
                    break

            if stop_training:
                break

    best_path = out_dir / "best_model.pt"
    if best_path.exists() and not args.no_load_best_final:
        ckpt = torch.load(best_path, map_location=device)
        glow.load_state_dict(ckpt["glow"])
        head.load_state_dict(ckpt["head"])

    train_res = evaluate(glow, head, eval_train_loader, device, args.rul_cap)
    test_res = evaluate(glow, head, test_loader, device, args.rul_cap)
    save_predictions(out_dir / "final_train_window_predictions.csv", train_res)
    save_predictions(out_dir / "final_test_predictions.csv", test_res)
    final_metrics = {
        "train_window_rmse": train_res["rmse"],
        "train_window_mae": train_res["mae"],
        "test_rmse": test_res["rmse"],
        "test_mae": test_res["mae"],
        "test_r2": test_res["r2"],
        "test_nasa_score": test_res["nasa_score"],
        "test_acc_10": test_res["acc_10"],
        "test_acc_20": test_res["acc_20"],
        "test_acc_30": test_res["acc_30"],
        "best_val_rmse": best_val_rmse,
        "best_test_rmse_observed": best_test_rmse,
    }
    with open(out_dir / "final_metrics.json", "w") as f:
        json.dump(final_metrics, f, indent=2)
    print(json.dumps(final_metrics, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(description="C-MAPSS multiscale conditional Glow + pooled multiscale RUL head")
    parser.add_argument("--data_dir", default="/home/user/下载/PHM（复件）/6. Turbofan Engine Degradation Simulation Data Set")
    parser.add_argument("--dataset", default="FD001", choices=["FD001", "FD002", "FD003", "FD004"])
    parser.add_argument("--out_dir", default="runs/cmapss_glow_rul_fd001")
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--rul_cap", type=float, default=125.0)
    parser.add_argument("--sensor_mode", choices=["useful", "all"], default="useful")
    parser.add_argument("--add_cycle_channel", action="store_true")
    parser.add_argument("--feature_mode", choices=["top", "all"], default="all")
    parser.add_argument("--pool_bins", type=int, default=8)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--iter", type=int, default=0, help="Number of optimizer steps. 0 means use --epochs.")
    parser.add_argument("--eval_every_steps", type=int, default=0)
    parser.add_argument("--n_flow", type=int, default=4)
    parser.add_argument("--n_block", type=int, default=3)
    parser.add_argument("--head_hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--raw_branch", action="store_true")
    parser.add_argument("--raw_hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--nll_weight", type=float, default=0.01)
    parser.add_argument("--rul_weight", type=float, default=1.0)
    parser.add_argument("--val_units", type=int, default=20)
    parser.add_argument("--early_patience", type=int, default=12)
    parser.add_argument("--min_delta", type=float, default=1e-3)
    parser.add_argument("--no_load_best_final", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--s_eps", type=float, default=0.03)
    parser.add_argument("--scale_mode", choices=["sym", "shrink"], default="sym")
    parser.add_argument("--scale_bound_m", type=float, default=0.5)
    parser.add_argument("--t_bound", type=float, default=3.0)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
