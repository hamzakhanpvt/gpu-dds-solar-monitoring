"""
OFFLINE training and test-set evaluation (GPU with cupy if available).

Forecaster: mean panel power of a group, horizons 1, 15 and 60 minutes ahead,
  from the last 60 minutes of per-minute power plus clear-sky and time features.
  The network learns a CORRECTION to smart persistence (residual learning), so
  it starts from the strongest simple baseline instead of from zero.
  Baselines: persistence and smart persistence (keep the clear-sky ratio).
  Metrics: MAE, RMSE (W per panel and % of 400 W), daylight targets only.
Anomaly model: 9-class classifier on solar_features.py features.
  Baseline: the step-2 rule detector (binary).
  Metrics: per-class precision / recall / F1, macro-F1, binary F1.

Usage: python train.py --data data --models models [--cpu]
"""
import argparse
import json
import os
import time

import numpy as np

from mlp import MLP
from solar_features import FEATURES, rule_baseline
from solar_sim2 import LABEL_NAMES, N_CLASSES

HIST = 60
HORIZONS = [1, 15, 60]
DAY_CS = 50.0                                    # evaluate targets with clear sky > 50 W/m2


def parse():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="data")
    a.add_argument("--models", default="models")
    a.add_argument("--cpu", action="store_true")
    a.add_argument("--epochs-fc", type=int, default=25)
    a.add_argument("--epochs-an", type=int, default=25)
    a.add_argument("--stride", type=int, default=3, help="minutes between forecast samples")
    a.add_argument("--seed", type=int, default=0, help="weight init + shuffling seed (0 = original runs)")
    return a.parse_args()


# ------------------------------------------------------------------ forecasting
def forecast_xy(P, cs, m_lo, m_hi, stride):
    """Inputs/targets for minutes t in [m_lo, m_hi) (all groups). Power in units of 400 W."""
    H = max(HORIZONS)
    ts = np.arange(max(m_lo, HIST - 1), min(m_hi, P.shape[0] - H), stride)
    ts = ts[cs[ts] > DAY_CS / 2]                       # skip night inputs
    g = P.shape[1]
    hist = np.stack([P[ts - HIST + 1 + k] for k in range(HIST)], axis=2) / 400.0   # (T,g,HIST)
    hist = np.nan_to_num(hist, nan=0.0)
    tod = (ts * 60.0) % 86400.0
    a = 2 * np.pi * tod / 86400.0
    cs_now = cs[ts] / 1000.0
    cs_fut = np.stack([cs[ts + h] for h in HORIZONS], axis=1) / 1000.0
    extra = np.concatenate([cs_now[:, None], cs_fut, np.sin(a)[:, None], np.cos(a)[:, None]], 1)
    X = np.concatenate([hist, np.repeat(extra[:, None, :], g, axis=1)], axis=2).reshape(len(ts) * g, -1)
    Y = np.stack([P[ts + h] for h in HORIZONS], axis=2).reshape(len(ts) * g, -1) / 400.0
    M = (np.repeat(cs_fut[:, None, :], g, axis=1).reshape(len(ts) * g, -1) * 1000.0 > DAY_CS)
    M &= ~np.isnan(Y)
    Y = np.nan_to_num(Y)
    # baselines (in the same units)
    p_now = np.repeat(np.nan_to_num(P[ts] / 400.0)[:, :, None], len(HORIZONS), axis=2).reshape(len(ts) * g, -1)
    ratio = np.repeat((cs_fut / np.maximum(cs_now[:, None], 1e-3))[:, None, :], g, axis=1).reshape(len(ts) * g, -1)
    smart = np.where(np.repeat(cs_now[:, None, None] * 1000 > DAY_CS, g, 1).reshape(-1, 1), p_now * ratio, p_now)
    return (X.astype(np.float32), Y.astype(np.float32), M.astype(np.float32),
            p_now.astype(np.float32), smart.astype(np.float32))


def err(pred, Y, M):
    d = (pred - Y) * 400.0
    out = {}
    for k, h in enumerate(HORIZONS):
        m = M[:, k] > 0
        out[f"{h}min"] = {"MAE_W": float(np.abs(d[m, k]).mean()),
                          "RMSE_W": float(np.sqrt((d[m, k] ** 2).mean())),
                          "n": int(m.sum())}
    return out


# ------------------------------------------------------------------ anomaly
def class_report(y, p):
    rep = {}
    f1s = []
    for c in range(N_CLASSES):
        tp = int(((p == c) & (y == c)).sum()); fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        rep[LABEL_NAMES[c]] = {"precision": pr, "recall": rc, "f1": f1, "support": int((y == c).sum())}
        if c:
            f1s.append(f1)
    rep["macro_f1_faults"] = float(np.mean(f1s))
    return rep


def binary(y_true, y_pred):
    tp = int((y_pred & y_true).sum()); fp = int((y_pred & ~y_true).sum()); fn = int((~y_pred & y_true).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0}


def main():
    args = parse()
    os.makedirs(args.models, exist_ok=True)
    if args.cpu:
        xp, dev = np, "CPU"
    else:                                   # GPU requested: fail loudly instead of silently using the CPU
        import cupy as xp
        xp.ones(1).sum()                    # forces CUDA initialisation (driver check)
        dev = f"GPU ({xp.cuda.runtime.getDeviceProperties(0)['name'].decode()})"
    to = (lambda a: a.get()) if xp is not np else (lambda a: a)
    print(f"== training on {dev}  node {os.uname().nodename}  seed {args.seed}", flush=True)
    report = {"device": dev, "seed": args.seed}

    # ---------------- forecaster ----------------
    f = np.load(os.path.join(args.data, "forecast.npz"))
    P, cs, days = f["P"], f["cs"], int(f["days"])
    a, b = int(days * 0.667) * 1440, int(days * 0.833) * 1440
    tr = forecast_xy(P, cs, 0, a, args.stride)
    va = forecast_xy(P, cs, a, b, args.stride)
    te = forecast_xy(P, cs, b, P.shape[0], 1)
    print(f"forecast samples: train {len(tr[0]):,}  val {len(va[0]):,}  test {len(te[0]):,}", flush=True)
    fc = MLP([tr[0].shape[1], 128, 64, len(HORIZONS)], "reg", seed=args.seed).to(xp)
    t0 = time.perf_counter()
    fc.fit(xp.asarray(tr[0]), xp.asarray(tr[1] - tr[4]), epochs=args.epochs_fc, mask=xp.asarray(tr[2]),
           Xval=xp.asarray(va[0]), Yval=xp.asarray(va[1] - va[4]), mval=xp.asarray(va[2]))
    t_fc = time.perf_counter() - t0
    pred = np.maximum(te[4] + to(fc.predict(xp.asarray(te[0]))), 0.0)
    report["forecast"] = {
        "train_seconds": t_fc, "inputs": int(tr[0].shape[1]),
        "test_split": "last ~17% of days (chronological)",
        "mlp_residual_on_smart_persistence": err(pred, te[1], te[2]),
        "persistence": err(te[3], te[1], te[2]),
        "smart_persistence": err(te[4], te[1], te[2])}
    fc.save(os.path.join(args.models, "forecaster.npz"))

    # ---------------- anomaly classifier ----------------
    d = np.load(os.path.join(args.data, "anomaly.npz"))
    Xtr, ytr = d["train_X"], d["train_y"].astype(np.int64)
    Xva, yva = d["val_X"], d["val_y"].astype(np.int64)
    Xte, yte = d["test_X"], d["test_y"].astype(np.int64)
    cnt = np.bincount(ytr, minlength=N_CLASSES).astype(np.float64)
    cw = (cnt.sum() / np.maximum(cnt, 1) / N_CLASSES) ** 0.5           # soft class balancing
    cw = xp.asarray(cw.astype(np.float32))
    an = MLP([len(FEATURES), 64, 64, N_CLASSES], "clf", seed=args.seed).to(xp)
    t0 = time.perf_counter()
    an.fit(xp.asarray(Xtr), xp.asarray(ytr), epochs=args.epochs_an, class_w=cw,
           Xval=xp.asarray(Xva), Yval=xp.asarray(yva))
    t_an = time.perf_counter() - t0
    p = to(an.predict(xp.asarray(Xte))).astype(np.int64)
    report["anomaly"] = {
        "train_seconds": t_an, "test_rows": int(len(yte)),
        "mlp_per_class": class_report(yte, p),
        "mlp_binary": binary(yte > 0, p > 0),
        "rule_binary": binary(yte > 0, rule_baseline(Xte)),
        "rule_binary_per_fault_recall": {
            LABEL_NAMES[c]: float(rule_baseline(Xte[yte == c]).mean()) for c in range(1, N_CLASSES)}}
    an.save(os.path.join(args.models, "anomaly.npz"))

    # ---------------- inference timing (what the live loop will pay) ----------------
    for n in (100_000, 1_000_000):
        Xb = xp.asarray(np.tile(Xte, (n // len(Xte) + 1, 1))[:n])
        an.predict(Xb[:1000])
        if xp is not np:
            xp.cuda.Device().synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            an.predict(Xb)
        if xp is not np:
            xp.cuda.Device().synchronize()
        report.setdefault("inference_ms", {})[f"anomaly_{n}_panels"] = (time.perf_counter() - t0) * 100
    with open(os.path.join(args.models, "report.json"), "w") as fh:
        json.dump(report, fh, indent=2)

    # ---------------- printout ----------------
    print("\n========== FORECAST (test set, daylight targets) ==========")
    print(f"{'horizon':>8} | {'MLP MAE':>8} {'RMSE':>7} | {'persist MAE':>11} {'RMSE':>7} | {'smart MAE':>9} {'RMSE':>7}   (W per panel)")
    for h in HORIZONS:
        k = f"{h}min"
        r = report["forecast"]
        mm = r['mlp_residual_on_smart_persistence']
        print(f"{k:>8} | {mm[k]['MAE_W']:8.2f} {mm[k]['RMSE_W']:7.2f} | "
              f"{r['persistence'][k]['MAE_W']:11.2f} {r['persistence'][k]['RMSE_W']:7.2f} | "
              f"{r['smart_persistence'][k]['MAE_W']:9.2f} {r['smart_persistence'][k]['RMSE_W']:7.2f}")
    print("\n========== ANOMALY (test set, daylight panels) ==========")
    print(f"{'class':>14} | {'prec':>5} {'recall':>6} {'F1':>5} | {'support':>8} | rule recall")
    rr = report["anomaly"]["rule_binary_per_fault_recall"]
    for c in range(N_CLASSES):
        nm = LABEL_NAMES[c]
        r = report["anomaly"]["mlp_per_class"][nm]
        rule = f"{rr[nm]:.3f}" if nm in rr else "  -"
        print(f"{nm:>14} | {r['precision']:.3f} {r['recall']:.3f}  {r['f1']:.3f} | {r['support']:8,} | {rule}")
    print(f"macro-F1 over fault classes: {report['anomaly']['mlp_per_class']['macro_f1_faults']:.3f}")
    mb, rb = report["anomaly"]["mlp_binary"], report["anomaly"]["rule_binary"]
    print(f"binary fault/no-fault  MLP: P {mb['precision']:.3f} R {mb['recall']:.3f} F1 {mb['f1']:.3f}"
          f"   rule: P {rb['precision']:.3f} R {rb['recall']:.3f} F1 {rb['f1']:.3f}")
    print(f"\ntraining time: forecaster {t_fc:.1f} s, anomaly {t_an:.1f} s on {dev}")
    for k, v in report["inference_ms"].items():
        print(f"inference {k}: {v:.2f} ms")
    print(f"saved: {args.models}/forecaster.npz anomaly.npz report.json")


if __name__ == "__main__":
    main()
