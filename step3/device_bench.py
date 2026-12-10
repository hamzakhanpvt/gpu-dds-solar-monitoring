"""
Device comparison benchmark (COE509): the SAME per-tick analytics code as the live
subscriber (LiveAnalytics: features -> anomaly MLP -> alarm persistence -> scoring
-> rollups -> minute close + forecaster), but fed directly from the simulator,
without DDS. Run it unchanged on every device (RTX 3090 node, desktop RTX 3050,
Jetson Nano) so the numbers compare the devices and nothing else.

Per tick it measures (GPU): copy to GPU (pinned, async), analytics compute, copy
of the results back, and the total. With --cpu it also runs the identical code on
NumPy. A separate test times raw host->GPU copies (pageable vs pinned).

Needs: numpy, cupy (for the GPU part), and next to this file: live_analytics.py,
mlp.py, solar_features.py, solar_sim2.py and models/anomaly.npz, models/forecaster.npz.

  python device_bench.py                       # 10k, 100k, 1M panels, GPU + CPU
  python device_bench.py --panels 10000,100000 # smaller set (e.g. Jetson Nano)
  python device_bench.py --no-cpu              # GPU only
"""
import argparse
import json
import os
import platform
import statistics as st
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)   # all-NaN slices at night / during warm-up

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from live_analytics import LiveAnalytics   # noqa: E402
from solar_features import W               # noqa: E402
from solar_sim2 import FarmSim2            # noqa: E402

try:
    import cupy as cp
except Exception as e:                      # GPU part is skipped, CPU still runs
    cp, CP_ERR = None, repr(e)


def pct(a, p):
    s = sorted(a)
    i = (len(s) - 1) * p
    lo, hi = int(i), min(int(i) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def device_info():
    info = {"host": platform.node(), "os": platform.platform(), "python": platform.python_version(),
            "cpu": platform.processor() or platform.machine(), "numpy": np.__version__}
    if cp is None:
        info["gpu"] = f"none (cupy import failed: {CP_ERR})"
        return info
    d = cp.cuda.Device(0)
    p = cp.cuda.runtime.getDeviceProperties(0)
    name = p["name"].decode() if isinstance(p["name"], bytes) else p["name"]
    free, total = d.mem_info
    info.update({"gpu": name, "gpu_mem_gb": round(total / 2**30, 2),
                 "compute_capability": f"{p['major']}.{p['minor']}",
                 "cuda_driver": cp.cuda.runtime.driverGetVersion(),
                 "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(), "cupy": cp.__version__})
    return info


def copy_test(n, reps=50):
    """Raw host->GPU copy of one tick (5 float32 rows): pageable vs pinned+async."""
    host = np.random.rand(5, n).astype(np.float32)
    dev = cp.empty_like(host)
    mem = cp.cuda.alloc_pinned_memory(host.nbytes)
    pinned = np.frombuffer(mem, np.float32, host.size).reshape(host.shape)
    pinned[...] = host
    s = cp.cuda.Stream(non_blocking=True)
    out = {}
    for name in ("pageable", "pinned"):
        ts = []
        for _ in range(reps + 5):
            t0 = time.perf_counter()
            if name == "pageable":
                dev.set(host)
                cp.cuda.Device().synchronize()
            else:
                dev.set(pinned, stream=s)
                s.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        ts = ts[5:]
        med = st.median(ts)
        out[name] = {"median_ms": round(med, 4), "GBps": round(host.nbytes / med / 1e6, 2)}
    out["bytes"] = host.nbytes
    return out


def run(n, ppg, models, ticks, use_gpu, sim_start):
    xp = cp if use_gpu else np
    sync = (lambda: cp.cuda.Device().synchronize()) if use_gpu else (lambda: None)
    la = LiveAnalytics(xp, n, ppg, models, sync=sync)
    t0 = time.perf_counter()
    la.warm()                                         # compile every kernel before timing
    warm_s = time.perf_counter() - t0
    sim = FarmSim2(np.arange(n), ppg, seed=1, anomaly_rate=2e-5, initial_fault_frac=0.03)

    if use_gpu:
        mem = cp.cuda.alloc_pinned_memory(5 * n * 4)
        host = np.frombuffer(mem, np.float32, 5 * n).reshape(5, n)
        dev = cp.empty((5, n), cp.float32)
        stream = cp.cuda.Stream(non_blocking=True)
    else:
        host = np.empty((5, n), np.float32)

    rows = []
    for k in range(ticks):
        sim_s = sim_start + k
        v, i, p, status, lab = sim.step(sim_s % 86400.0)   # simulator time is not measured
        host[0], host[1], host[2], host[3], host[4] = v, i, p, status, lab
        a = time.perf_counter()
        if use_gpu:
            dev.set(host, stream=stream)
            stream.synchronize()
            buf = dev
        else:
            buf = host
        b = time.perf_counter()
        pred, t = la.process(buf, float(sim_s), score=True)
        sync()
        c = time.perf_counter()
        if pred is not None and use_gpu:
            pred = pred.astype(cp.uint8).get()           # results back to the host
        d = time.perf_counter()
        if k >= W:                                       # window full: the steady state
            rows.append({"copy_in_ms": (b - a) * 1e3, "compute_ms": (c - b) * 1e3,
                         "copy_out_ms": (d - c) * 1e3, "total_ms": (d - a) * 1e3,
                         "minute_close": t.get("minute_ms", 0.0) > 0,
                         **{key: t[key] for key in ("feat_ms", "infer_ms", "score_ms", "rollup_ms", "minute_ms")}})
    reg = [r for r in rows if not r["minute_close"]]
    mc = [r for r in rows if r["minute_close"]]
    med = lambda key, rs: round(st.median(r[key] for r in rs), 3) if rs else None
    res = {"panels": n, "device": "gpu" if use_gpu else "cpu", "ticks_measured": len(rows),
           "warmup_s": round(warm_s, 2)}
    for key in ("copy_in_ms", "compute_ms", "copy_out_ms", "total_ms", "feat_ms", "infer_ms", "score_ms", "rollup_ms"):
        res[key + "_median"] = med(key, reg)
    tot = [r["total_ms"] for r in reg]
    res["total_ms_p99"] = round(pct(tot, 0.99), 3)
    res["minute_close_tick_total_ms"] = med("total_ms", mc)
    res["minute_close_ms"] = med("minute_ms", mc)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", default="10000,100000,1000000")
    ap.add_argument("--ppg", type=int, default=250)
    ap.add_argument("--ticks", type=int, default=75, help="ticks per size (first 10 fill the window)")
    ap.add_argument("--models", default=os.path.join(HERE, "models"))
    ap.add_argument("--no-cpu", action="store_true")
    ap.add_argument("--cpu-max", type=int, default=1000000, help="skip the CPU run above this many panels")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    info = device_info()
    print("== device", json.dumps(info, indent=1))
    report = {"device": info, "copy": {}, "analytics": []}
    sizes = [int(x) for x in args.panels.split(",")]
    sim_start = 160 * 86400 + 43170           # day 160, 11:59:30 -> crosses 12:00 (one minute close)

    if cp is not None:
        print("\n== host -> GPU copy of one tick (5 float32 values per panel)")
        for n in sizes:
            report["copy"][n] = c = copy_test(n)
            print(f"  {n:>9,} panels {c['bytes']/1e6:7.1f} MB | pageable {c['pageable']['median_ms']:8.3f} ms "
                  f"({c['pageable']['GBps']} GB/s) | pinned {c['pinned']['median_ms']:8.3f} ms ({c['pinned']['GBps']} GB/s)")

    print("\n== full per-tick analytics (same code as the live subscriber; no DDS)")
    hdr = f"  {'panels':>9} {'dev':>4} | {'copy in':>8} {'compute':>9} {'copy out':>9} {'TOTAL':>9} {'p99':>9} | minute-close tick"
    print(hdr)
    for n in sizes:
        for use_gpu in ([True] if cp is not None else []) + ([] if args.no_cpu or n > args.cpu_max else [False]):
            try:
                r = run(n, args.ppg, args.models, args.ticks, use_gpu, sim_start)
            except Exception as e:                     # e.g. out of GPU memory on a small device
                r = {"panels": n, "device": "gpu" if use_gpu else "cpu", "error": repr(e)[:300]}
                print(f"  {n:>9,} {r['device']:>4} | FAILED: {r['error']}")
                report["analytics"].append(r)
                continue
            report["analytics"].append(r)
            print(f"  {n:>9,} {r['device']:>4} | {r['copy_in_ms_median']:8.2f} {r['compute_ms_median']:9.2f} "
                  f"{r['copy_out_ms_median']:9.2f} {r['total_ms_median']:9.2f} {r['total_ms_p99']:9.2f} | "
                  f"{r['minute_close_tick_total_ms']} ms")
            if cp is not None:
                cp.get_default_memory_pool().free_all_blocks()

    out = args.out or f"device_bench_{info['host']}.json"
    with open(out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nsaved {out}  (all times in ms; medians over ticks with a full window)")


if __name__ == "__main__":
    main()
