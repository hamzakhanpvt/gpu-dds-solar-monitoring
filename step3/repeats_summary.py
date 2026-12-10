"""
Summarise repeated runs: mean +- std (and min-max) over the repeats of each setting.

Reads the subscriber logs of the repeat runs and the training reports:
  step2/results/*_rep<i>_sub.log                 single-node communication
  step2/results_multi/rep_r<i>_*_sub0.log        multi-node
  step3/results/*_rep<i>_sub.log                 live loop (in-process and Triton)
  step3/models_seed<s>/report.json               offline training, one per seed
Usage: python repeats_summary.py [--root ~/solar_project] [--out repeats_summary.json]
"""
import argparse
import glob
import json
import os
import re

import numpy as np

PATTERNS = {   # metric -> regex on the SUMMARY part of a subscriber log
    "e2e_p50_ms": r"end-to-end ms\s+p50\s+([\d.]+)",
    "e2e_p99_ms": r"end-to-end ms.*p99\s+([\d.]+)",
    "from_send_p50_ms": r"from 1st send\s+p50\s+([\d.]+)",
    "complete_pct": r"complete ticks\s+([\d.]+) %",
    "within_1s_pct": r"within 1 s\s+([\d.]+) %",
    "compute_med_ms": r"compute_ms\s+median\s+([\d.]+)",
    "infer_med_ms": r"infer_ms\s+median\s+([\d.]+)",
    "samples_lost": r"samples lost (\d+)",
    "macro_f1": r"macro-F1 \(faults present\) ([\d.]+)",
    "fault_f1": r"model\+persistence ([\d.]+)",
    "false_alarm_pct": r"falsely flagged: ([\d.]+)%",
}


def parse_log(path):
    txt = open(path, errors="replace").read()
    txt = txt[txt.find("SUMMARY"):] if "SUMMARY" in txt else ""
    out = {}
    for k, rx in PATTERNS.items():
        m = re.search(rx, txt)
        if m:
            out[k] = float(m.group(1))
    return out


def setting_of(path):
    """Strip the repeat marker so the repeats of one setting share a name."""
    base = os.path.basename(path)
    m = re.match(r"^([A-Za-z0-9]+)_r\d+_(.*)_sub(\d)\.log$", base)    # multi-node: <prefix>_r<i>_<setting>_sub<k>.log
    if m:
        pre = "" if m.group(1) == "rep" else m.group(1) + "_"
        return f"multi_{pre}{m.group(2)}" + ("" if m.group(3) == "0" else f"_sub{m.group(3)}")
    name = base.replace("_sub.log", "")
    return re.sub(r"_rep\d+", "", name)


def stats(v):
    v = np.array(v, float)
    sd = v.std(ddof=1) if len(v) > 1 else 0.0
    return {"n": len(v), "mean": v.mean(), "std": sd, "min": v.min(), "max": v.max(), "values": v.tolist()}


def show(title, groups):
    print(f"\n==== {title} ====")
    for setting in sorted(groups):
        runs = groups[setting]
        print(f"\n{setting}   ({len(runs)} runs)")
        keys = [k for k in PATTERNS if all(k in r for r in runs)]
        for k in keys:
            s = stats([r[k] for r in runs])
            print(f"  {k:<18} {s['mean']:10.2f} +- {s['std']:7.2f}   (min {s['min']:.2f}, max {s['max']:.2f})")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--root", default=os.path.expanduser("~/solar_project"))
    a.add_argument("--out", default="repeats_summary.json")
    args = a.parse_args()
    r = args.root
    sections = {
        "step 2, single node": glob.glob(f"{r}/step2/results/*_rep[0-9]*_sub.log"),
        "step 2, multi-node": [f for f in glob.glob(f"{r}/step2/results_multi/*_r[0-9]*_sub[0-9].log")
                               if re.match(r"^[A-Za-z0-9]+_r\d+_", os.path.basename(f))],
        "step 3, live loop": glob.glob(f"{r}/step3/results/*_rep[0-9]*_sub.log"),
    }
    report = {}
    for title, files in sections.items():
        groups = {}
        for f in sorted(files):
            res = parse_log(f)
            if res:
                groups.setdefault(setting_of(f), []).append(res)
            else:
                print(f"(no SUMMARY in {f}: run failed or still running)")
        show(title, groups)
        report[title] = {s: {k: stats([x[k] for x in runs]) for k in PATTERNS if all(k in x for x in runs)}
                         for s, runs in groups.items()}

    # offline training, one report per seed
    reps = sorted(glob.glob(f"{r}/step3/models_seed[0-9]*/report.json"))
    if reps:
        rows = [json.load(open(p)) for p in reps]
        print(f"\n==== step 3, offline training ({len(rows)} seeds: {[x.get('seed') for x in rows]}) ====")
        tr = {}
        for h in ("1min", "15min", "60min"):
            tr[f"forecast_MAE_{h}"] = [x["forecast"]["mlp_residual_on_smart_persistence"][h]["MAE_W"] for x in rows]
            tr[f"forecast_RMSE_{h}"] = [x["forecast"]["mlp_residual_on_smart_persistence"][h]["RMSE_W"] for x in rows]
        tr["anomaly_macro_F1"] = [x["anomaly"]["mlp_per_class"]["macro_f1_faults"] for x in rows]
        tr["anomaly_fault_F1"] = [x["anomaly"]["mlp_binary"]["f1"] for x in rows]
        for c in ("soiling", "degradation"):
            if c in rows[0]["anomaly"]["mlp_per_class"]:
                tr[f"F1_{c}"] = [x["anomaly"]["mlp_per_class"][c]["f1"] for x in rows]
        tr["train_s_forecaster"] = [x["forecast"]["train_seconds"] for x in rows]
        tr["train_s_anomaly"] = [x["anomaly"]["train_seconds"] for x in rows]
        for k, v in tr.items():
            s = stats(v)
            print(f"  {k:<22} {s['mean']:9.3f} +- {s['std']:7.3f}   (min {s['min']:.3f}, max {s['max']:.3f})")
        report["step 3, offline training"] = {k: stats(v) for k, v in tr.items()}
        print("  (smart-persistence baseline does not depend on the seed: see any report.json)")

    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
