"""
Generate simulated history for OFFLINE training (CPU, numpy).

1) Forecast dataset: mean panel power per group per minute, for --days days.
   Each minute is the mean of 6 samples 10 s apart, i.e. the same quantity the
   live per-minute rollup produces. Groups are represented by a subsample of
   their panels (enough for the group mean).
2) Anomaly dataset: 70-second episodes (1 s ticks) at random daylight times of
   random days. Some panels start inside a fault, and faults keep starting and
   ending during the episode, so the data includes onsets and recoveries (as
   in the live farm). Features (solar_features.py) and the true label are
   taken at 4 moments of each episode.

Days are split chronologically into train / validation / test.

Usage: python gen_history.py --days 180 --groups 40 --episodes 1500 --out data
"""
import argparse
import os
import time
import warnings

import numpy as np

from solar_features import W, features
from solar_sim2 import FarmSim2, clear_sky

warnings.filterwarnings("ignore", category=RuntimeWarning)


def parse():
    a = argparse.ArgumentParser()
    a.add_argument("--days", type=int, default=180)
    a.add_argument("--groups", type=int, default=40)
    a.add_argument("--ppg", type=int, default=250)
    a.add_argument("--sample-per-group", type=int, default=16)
    a.add_argument("--episodes", type=int, default=3000)
    a.add_argument("--groups-per-episode", type=int, default=2)
    a.add_argument("--fault-frac", type=float, default=0.05,
                   help="share of panels in a fault at episode start; keep close to the live farm "
                        "(the features compare each panel with its group median, so a high share "
                        "would bias the median and the learned notion of 'healthy')")
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--out", default="data")
    return a.parse_args()


def split_days(days):
    a, b = int(days * 0.667), int(days * 0.833)
    return {"train": (0, a), "val": (a, b), "test": (b, days)}


def gen_forecast(args):
    stride = args.ppg // args.sample_per_group
    idx = np.array([g * args.ppg + j * stride for g in range(args.groups)
                    for j in range(args.sample_per_group)])
    sim = FarmSim2(idx, args.ppg, seed=args.seed, anomaly_rate=2e-5)
    n_min = args.days * 1440
    P = np.zeros((n_min, args.groups), np.float32)
    t0 = time.time()
    for m in range(n_min):
        acc = np.zeros(idx.size)
        cnt = np.zeros(idx.size)
        for s in range(6):
            _, _, p, _, _ = sim.step(m * 60.0 + s * 10.0, dt_s=10.0)
            ok = ~np.isnan(p)
            acc[ok] += p[ok]; cnt[ok] += 1
        mean_panel = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
        P[m] = np.nanmean(mean_panel.reshape(args.groups, -1), axis=1)
        if (m + 1) % (1440 * 10) == 0:
            print(f"  forecast history: day {(m + 1) // 1440}/{args.days} "
                  f"({time.time() - t0:.0f} s)", flush=True)
    return P


def gen_anomaly(args):
    rng = np.random.default_rng([args.seed, 99])
    splits = split_days(args.days)
    out = {}
    n_groups_total = 4000
    for name, (d0, d1) in splits.items():
        n_ep = {"train": args.episodes, "val": args.episodes // 4, "test": args.episodes // 4}[name]
        Xs, ys, days_ = [], [], []
        for e in range(n_ep):
            day = rng.integers(d0, d1)
            tod = rng.uniform(7.5 * 3600, 16.5 * 3600)
            gs = rng.choice(n_groups_total, args.groups_per_episode, replace=False)
            idx = np.concatenate([np.arange(g * args.ppg, (g + 1) * args.ppg) for g in gs])
            sim = FarmSim2(idx, args.ppg, seed=args.seed + 1000 * e + day,
                           anomaly_rate=5e-4, initial_fault_frac=args.fault_frac)
            sim.seed = args.seed                        # same weather as the history
            win = np.zeros((W, 3, idx.size), np.float32)
            t = day * 86400.0 + tod
            for k in range(W + 60):
                v, i, p, _, lab = sim.step(t + k, dt_s=1.0)
                win = np.roll(win, -1, axis=0)
                win[-1, 0], win[-1, 1], win[-1, 2] = v, i, p
                if k in (W + 4, W + 24, W + 44, W + 59):
                    X, dl = features(np, win, args.ppg, (t + k) % 86400.0)
                    Xs.append(X[dl]); ys.append(lab[dl]); days_.append(np.full(dl.sum(), day))
        out[name] = (np.concatenate(Xs), np.concatenate(ys), np.concatenate(days_))
        print(f"  anomaly {name}: {out[name][0].shape[0]:,} rows "
              f"class counts {np.bincount(out[name][1], minlength=9).tolist()}", flush=True)
    return out


def main():
    args = parse()
    os.makedirs(args.out, exist_ok=True)
    t = time.time()
    print("== anomaly dataset", flush=True)
    an = gen_anomaly(args)
    np.savez_compressed(os.path.join(args.out, "anomaly.npz"),
                        **{f"{k}_{n}": v for k, (X, y, d) in an.items()
                           for n, v in (("X", X), ("y", y), ("day", d))})
    print(f"== forecast dataset ({args.days} days x {args.groups} groups)", flush=True)
    P = gen_forecast(args)
    tod = (np.arange(P.shape[0]) * 60.0) % 86400.0
    np.savez_compressed(os.path.join(args.out, "forecast.npz"), P=P,
                        cs=clear_sky(tod).astype(np.float32), days=args.days)
    print(f"done in {time.time() - t:.0f} s -> {args.out}/", flush=True)


if __name__ == "__main__":
    main()
