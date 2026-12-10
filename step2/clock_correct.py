#!/usr/bin/env python3
"""Recompute multi-node latency summaries with a measured clock offset removed.

Why: e2e latency = subscriber clock at delivery - publisher clock at sample.
If the two nodes' clocks differ, that difference is inside every latency.
clock_check.sbatch measures each node's offset to a reference node
(offset X_n = reference clock - node n clock). For a publisher on node P and a
subscriber on node S, every e2e value contains (X_P - X_S); this script subtracts
it from the per-tick values in <tag>_sub<k>_ticks.csv and recomputes p50 / p99 /
within 1 s exactly as solar_batch_sub.py does (first 3 ticks skipped).

Usage (pattern, then the ms to subtract, repeated):
  python clock_correct.py \
      "c2c_r*_N1000000_*_sub0" 355.5 \
      "c2c_r*_N2000000_*_sub0" 358.8 "c2c_r*_N2000000_*_sub1" 359.5 \
      "rep_r*_N1000000_*_sub0" 3.3
Prints mean +- std over the repeats of each setting and saves clock_corrected_summary.json.
"""
import csv
import glob
import json
import os
import re
import sys

import numpy as np

WARMUP_TICKS = 3                                   # same as solar_batch_sub.py
SHIFT = ["e2e_ms", "e2e_from_send_ms", "dds_lat_med_ms", "dds_lat_max_ms", "assemble_ms"]
HERE = os.path.dirname(os.path.abspath(__file__))


def one_run(path, corr):
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if int(r["seq"]) >= WARMUP_TICKS]
    if not rows:
        return None
    col = lambda k: np.array([float(r[k]) for r in rows])
    e2e = col("e2e_ms") - corr
    e2s = col("e2e_from_send_ms") - corr
    complete = col("partial") == 0
    return {
        "e2e_p50_ms": float(np.percentile(e2e, 50)),
        "e2e_p95_ms": float(np.percentile(e2e, 95)),
        "e2e_p99_ms": float(np.percentile(e2e, 99)),
        "e2e_max_ms": float(e2e.max()),
        "from_send_p50_ms": float(np.percentile(e2s, 50)),
        "dds_lat_med_ms": float(np.median(col("dds_lat_med_ms") - corr)),
        "complete_pct": 100 * float(np.mean(complete)),
        "within_1s_pct": 100 * float(np.mean(complete & (e2e <= 1000))),
        "min_e2e_ms": float(e2e.min()),
    }


def setting_of(path):
    name = os.path.basename(path).replace("_ticks.csv", "")
    m = re.match(r"^([A-Za-z0-9]+)_r\d+_(.*)_sub(\d)$", name)
    if not m:
        return name
    prefix, rest, sub = m.groups()
    return f"{prefix}_{rest}" + (f"_sub{sub}" if sub != "0" else "")


def main():
    a = sys.argv[1:]
    if not a or len(a) % 2:
        sys.exit(__doc__)
    out = {}
    for pat, corr in zip(a[0::2], a[1::2]):
        corr = float(corr)
        files = sorted(glob.glob(os.path.join(HERE, "results_multi", pat + "_ticks.csv")))
        if not files:
            print(f"(no files for {pat})")
        groups = {}
        for p in files:
            r = one_run(p, corr)
            if r:
                groups.setdefault(setting_of(p), []).append(r)
        for s, runs in sorted(groups.items()):
            print(f"\n{s}   ({len(runs)} runs, {corr:+.1f} ms clock offset removed)")
            res = {"clock_offset_removed_ms": corr, "runs": len(runs)}
            for k in runs[0]:
                v = np.array([r[k] for r in runs])
                sd = v.std(ddof=1) if len(v) > 1 else 0.0
                print(f"  {k:<18} {v.mean():9.2f} +- {sd:7.2f}   (min {v.min():.2f}, max {v.max():.2f})")
                res[k] = {"mean": float(v.mean()), "std": float(sd),
                          "min": float(v.min()), "max": float(v.max())}
            if min(r["min_e2e_ms"] for r in runs) < 0:
                print("  WARNING: negative latency after correction: offset or node mapping wrong")
            out[s] = res
    with open(os.path.join(HERE, "clock_corrected_summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("\nsaved clock_corrected_summary.json")


if __name__ == "__main__":
    main()
