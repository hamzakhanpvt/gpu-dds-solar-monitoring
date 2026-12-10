"""Turn the COE509 result files into small JSON datasets for the dashboard.
Inputs (from step3/results on the PC): live 100k GPU run (job 44215) ticks/analytics,
full-day fast-mode run (job 44141) rollups/analytics, repeats_summary.json (jobs 46751-46754).
Each output is {rows, meta}; meta carries this script's own text."""
import json, sys, os
U = sys.argv[1]; OUT = sys.argv[2]
code = open(__file__).read()
def save(name, rows, inputs):
    meta = [{"label": "prepare_dashboard_data.py", "value": code, "type": "code", "lang": "python"},
            {"label": "Input", "value": ", ".join(inputs)}]
    json.dump({"rows": rows, "meta": meta}, open(os.path.join(OUT, name), "w"))

# per-minute: actual farm power and the forecast that TARGETED each minute
# (a forecast logged at minute m for horizon h targets minute m+h)
f_roll = "N100000_gpu-pinned_p0.1_x100_rollups.jsonl"
recs = [json.loads(l) for l in open(os.path.join(U, f_roll)) if l.strip()]
mins = [r for r in recs if r.get("type") == "minute"]
day = [r for r in recs if r.get("type") == "day"]
target = {}
for r in mins:
    for k, v in (r.get("forecast_farm_kw") or {}).items():
        h = int(k.strip("+min"))
        target[(r["minute"] + h, h)] = v
rows = []
for r in mins[:1440]:                       # simulated day 160, 00:00-23:59
    m = r["minute"]
    rows.append({"time": r["tod"], "actual_kw": r["farm_kw"],
                 "forecast_1min_kw": target.get((m, 1)), "forecast_15min_kw": target.get((m, 15)),
                 "forecast_60min_kw": target.get((m, 60))})
save("day_minutes.json", rows, [f_roll])

# daily: energy per analysis group (250 panels each)
d = day[0]
save("day_energy.json", [{"group": i, "kwh": v} for i, v in enumerate(d["group_kwh"])], [f_roll])

# live forecast scores over the full day
f_fa = "N100000_gpu-pinned_p0.1_x100_analytics.json"
fa = json.load(open(os.path.join(U, f_fa)), parse_constant=lambda c: None)
rows = []
for h, dd in fa["forecast"].items():
    rows.append({"horizon": "+" + h.replace("min", " min"),
                 "model_mae_w": round(dd["model"]["MAE_W"], 2), "model_rmse_w": round(dd["model"]["RMSE_W"], 2),
                 "smart_mae_w": round(dd["smart"]["MAE_W"], 2), "smart_rmse_w": round(dd["smart"]["RMSE_W"], 2),
                 "persist_mae_w": round(dd["persist"]["MAE_W"], 2), "persist_rmse_w": round(dd["persist"]["RMSE_W"], 2),
                 "n": dd["model"]["n"]})
save("forecast_scores.json", rows, [f_fa])

# live anomaly detection per class (100k panels, 300 scored ticks)
f_la = "N100000_gpu-pinned_p1_x1_analytics.json"
la = json.load(open(os.path.join(U, f_la)), parse_constant=lambda c: None)
rows = []
for c, r in la["per_class"].items():
    raw = la["raw_per_class"][c]
    rows.append({"class": c.replace("_", " "), "precision": round(r["precision"], 3), "recall": round(r["recall"], 3),
                 "f1": round(r["f1"], 3), "raw_f1": round(raw["f1"], 3), "support": r["support"]})
save("live_anomaly.json", rows, [f_la])
summ = [{"macro_f1": round(la["macro_f1_faults"], 3), "fault_f1": round(la["binary_model"]["f1"], 3),
         "raw_fault_f1": round(la["raw_binary_model"]["f1"], 3), "rule_fault_f1": round(la["binary_rule"]["f1"], 3),
         "false_alarm_pct": round(100 * la["normal_false_alarm_rate"], 2),
         "raw_false_alarm_pct": round(100 * la["raw_normal_false_alarm_rate"], 2), "ticks_scored": la["ticks_scored"]}]
save("live_anomaly_summary.json", summ, [f_la])

# repeated runs (3 each)
f_rep = "repeats_summary.json"
rep = json.load(open(os.path.join(U, f_rep)))
names = {
    "N1000000_gpu-pinned_ppg2500_tuned": ("Comm only, 1 node, GPU", "step 2"),
    "N1000000_cpu_ppg2500_tuned": ("Comm only, 1 node, CPU", "step 2"),
    "multi_N1000000_ppg2500_subs1_spread150": ("Comm only, 2 nodes, GPU", "step 2"),
    "N1000000_gpu-pinned_p1_x1": ("Full analytics, GPU", "step 3"),
    "N1000000_gpu-pinned_p1_x1_triton-http": ("Full analytics, Triton HTTP", "step 3"),
    "N1000000_gpu-pinned_p1_x1_triton-grpc": ("Full analytics, Triton gRPC", "step 3"),
    "N1000000_cpu_p1_x1": ("Full analytics, CPU", "step 3"),
}
rows = []
for sec in ("step 2, single node", "step 2, multi-node (subscriber 0)", "step 3, live loop"):
    for k, v in rep[sec].items():
        lab, st = names[k]
        e = v["e2e_p50_ms"]; p = v["e2e_p99_ms"]
        rows.append({"setting": lab, "step": st, "runs": e["n"],
                     "p50_mean_ms": round(e["mean"], 2), "p50_std_ms": round(e["std"], 2),
                     "p50_min_ms": e["min"], "p50_max_ms": e["max"],
                     "p99_mean_ms": round(p["mean"], 2),
                     "compute_ms": round(v["compute_med_ms"]["mean"], 2),
                     "within_1s_pct": round(v["within_1s_pct"]["mean"], 2),
                     "within_1s_min_pct": v["within_1s_pct"]["min"],
                     "samples_lost": int(v["samples_lost"]["max"])})
order = [n[0] for n in names.values()]
rows.sort(key=lambda r: order.index(r["setting"]))
save("repeats.json", rows, [f_rep])

tr = rep["step 3, offline training"]
lab = {"forecast_MAE_1min": "Forecast MAE +1 min (W)", "forecast_MAE_15min": "Forecast MAE +15 min (W)",
       "forecast_MAE_60min": "Forecast MAE +60 min (W)", "forecast_RMSE_1min": "Forecast RMSE +1 min (W)",
       "forecast_RMSE_15min": "Forecast RMSE +15 min (W)", "forecast_RMSE_60min": "Forecast RMSE +60 min (W)",
       "anomaly_macro_F1": "Anomaly macro-F1 (8 faults)", "anomaly_fault_F1": "Fault / no-fault F1",
       "F1_soiling": "Soiling F1", "F1_degradation": "Degradation F1",
       "train_s_forecaster": "Training time, forecaster (s)", "train_s_anomaly": "Training time, anomaly model (s)"}
dec = lambda k: 3 if "F1" in k else 2
rows = [{"metric": lab[k], "mean": round(v["mean"], dec(k)), "std": round(v["std"], dec(k) + 1),
         "min": round(v["min"], dec(k)), "max": round(v["max"], dec(k)), "seeds": v["n"]} for k, v in tr.items()]
save("train_seeds.json", rows, [f_rep])
print("ok")
