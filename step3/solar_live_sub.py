"""
Step 3b live subscriber: the step-2 subscriber (same DDS path, assembly and
timing) with the trained models running inside the 1 s loop:
  per tick  : features (10 s window) -> anomaly model -> per-class scoring
  per minute: rollup per group -> forecaster (+1/+15/+60 min), scored live
  per day   : energy per group
See live_analytics.py. Models come from train.py (--models).

Modes (the three proposal configurations):
  cpu           numpy on the CPU
  gpu-pageable  ordinary host buffer -> GPU copy -> cupy
  gpu-pinned    pinned host buffer   -> async GPU copy on a CUDA stream -> cupy

Outputs (prefix --out):
  <out>_ticks.csv     one row per tick with every stage time
  <out>_results.jsonl what the dashboard would receive (farm kW, flagged panels)
  summary printed at the end (p50/p95/p99 latency, % within 1 s, F1, ...)

Example:
  python solar_batch_sub.py --panels 100000 --mode gpu-pinned --duration 90 --out results/N100k_pinned
"""
import argparse
import csv
import json
import os
import platform
import queue
import threading
import time

import numpy as np
import rti.connextdds as dds

from live_analytics import HORIZONS, LiveAnalytics
from solar_sim2 import LABEL_NAMES

N_ROWS, ROW_V, ROW_I, ROW_P, ROW_STATUS, ROW_LABEL = 5, 0, 1, 2, 3, 4
from solar_batch_types import PanelBatch

TOPIC = "solarBatchTopic"
WARMUP_TICKS = 3


def _hostname() -> str:
    if hasattr(os, "uname"):
        return os.uname().nodename
    return platform.node() or os.environ.get("COMPUTERNAME") or os.environ.get("HOSTNAME") or "unknown"


def make_participant(qos, domain, tag):
    """Use the QoS file's Participant profile if it has one, else defaults."""
    try:
        pq = qos.participant_qos_from_profile("Batch_Library::Participant")
        print(f"{tag} participant QoS: Batch_Library::Participant", flush=True)
        return dds.DomainParticipant(domain, pq)
    except Exception:
        return dds.DomainParticipant(domain)


def parse():
    a = argparse.ArgumentParser()
    a.add_argument("--panels", type=int, default=1000)
    a.add_argument("--ppg", type=int, default=250)
    a.add_argument("--nsubs", type=int, default=1, help="number of subscribers sharing the farm")
    a.add_argument("--sub-index", type=int, default=0, help="which partition this subscriber reads")
    a.add_argument("--mode", choices=["cpu", "gpu-pageable", "gpu-pinned"], default="cpu")
    a.add_argument("--duration", type=float, default=60.0, help="max seconds to run")
    a.add_argument("--idle-exit", type=float, default=30.0,
                   help="exit after this many s without data (once data has arrived)")
    a.add_argument("--assembly-timeout", type=float, default=0.5,
                   help="process an incomplete tick after this many s")
    a.add_argument("--pool", type=int, default=4, help="host buffers (ticks in flight)")
    a.add_argument("--domain", type=int, default=int(os.environ.get("SOLAR_DOMAIN", 47)))
    a.add_argument("--qos", default="solar_batch_qos.xml")
    a.add_argument("--out", default="results/run")
    a.add_argument("--models", default="models")
    a.add_argument("--infer", choices=["inproc", "triton-grpc", "triton-http", "triton-grpc-shm", "triton-http-shm"],
                   default="inproc",
                   help="run the anomaly model in this process, or send it to a Triton server "
                        "(-shm: features and classes stay on the GPU via CUDA shared memory)")
    a.add_argument("--triton-url", default="localhost:18001")
    a.add_argument("--analysis-group", type=int, default=250,
                   help="panels per analytics group (must match training: 250); independent "
                        "of --ppg, the panels per DDS message")
    a.add_argument("--score-after", type=int, default=180,
                   help="score anomalies only from this tick on: the 2-minute alarm persistence "
                        "needs time to fill (a deployed system runs continuously)")
    a.add_argument("--no-anomaly-score", action="store_true",
                   help="fast-mode runs (>1 sim s per tick): skip anomaly scoring, which "
                        "only makes sense at 1 s ticks (the model's training resolution)")
    a.add_argument("--clock-offset-ms", type=float, default=0.0,
                   help="publisher clock minus this machine's clock (ms), when the publishers run on "
                        "another machine (e.g. a Jetson); measured with clock_offset.py. Publisher "
                        "timestamps are shifted into this machine's clock before any latency is computed")
    a.add_argument("--live-port", type=int, default=0,
                   help="serve a live web view on this port (0 = off); the page acknowledges each "
                        "tick once painted, giving sample -> on-screen latency (live_view.py)")
    a.add_argument("--period", type=float, default=1.0,
                   help="publisher tick period (s), for the throughput line only")
    return a.parse_args()


def as_np(seq, dtype):
    try:
        return np.frombuffer(seq, dtype=dtype)
    except (TypeError, ValueError):
        return np.asarray(seq, dtype=dtype)


class Tick:
    __slots__ = ("seq", "buf_i", "groups", "t_sample", "t_first", "t_last",
                 "lat", "pack_ns", "sim_s", "partial", "t_ready", "t_pub_min")

    def __init__(self, seq, buf_i, t_sample, sim_s):
        self.seq, self.buf_i, self.t_sample, self.sim_s = seq, buf_i, t_sample, sim_s
        self.groups, self.lat, self.pack_ns, self.partial = 0, [], 0, False
        self.t_first = self.t_last = self.t_ready = 0
        self.t_pub_min = 1 << 62


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def main():
    args = parse()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    n_groups_all = -(-args.panels // args.ppg)
    # this subscriber owns groups g with g % nsubs == sub_index; slot = g // nsubs
    n_groups = len(range(args.sub_index, n_groups_all, args.nsubs))
    n_pad = n_groups * args.ppg
    assert n_pad % args.analysis_group == 0, "--ppg must be a multiple of --analysis-group"
    my_panels = min(n_pad, args.panels)
    gpu = args.mode.startswith("gpu")

    if gpu:
        import cupy as cp
    # ---- host buffer pool (pinned for gpu-pinned) ----
    bufs = []
    for _ in range(args.pool):
        if args.mode == "gpu-pinned":
            mem = cp.cuda.alloc_pinned_memory(N_ROWS * n_pad * 4)
            bufs.append(np.frombuffer(mem, np.float32, N_ROWS * n_pad).reshape(N_ROWS, n_pad))
        else:
            bufs.append(np.empty((N_ROWS, n_pad), np.float32))
    free = queue.Queue()
    for i in range(args.pool):
        free.put(i)
    ready = queue.Queue()

    counters = {"stale": 0, "overflow": 0, "partial": 0, "samples": 0}
    rows = []
    eng = {}
    results_f = open(args.out + "_results.jsonl", "w")
    stop = threading.Event()
    warm = threading.Event()          # set when GPU kernels are compiled
    dropped_ticks = set()

    # ---------------- worker: analytics + delivery ----------------
    def worker():
        tw = time.perf_counter()
        remote = None
        if args.infer != "inproc":
            from triton_infer import TritonInfer
            remote = TritonInfer(args.triton_url, args.infer.split("-")[1],
                                 shm="cuda" if args.infer.endswith("-shm") else None, max_rows=n_pad)
            assert remote.ready(), f"Triton server not ready at {args.triton_url}"
        if gpu:
            stream = cp.cuda.Stream(non_blocking=True)
            d_buf = cp.empty((N_ROWS, n_pad), cp.float32)
            with stream:                         # compile kernels before data arrives
                la = LiveAnalytics(cp, n_pad, args.analysis_group, args.models,
                                   sync=stream.synchronize, infer=remote)
                la.warm()
                z = cp.zeros(8, cp.int64)               # subscriber-side kernels too
                cp.bincount(z, minlength=len(LABEL_NAMES)).get(); cp.flatnonzero(z > 0)[:4].get()
            stream.synchronize()
        else:
            la = LiveAnalytics(np, n_pad, args.analysis_group, args.models, infer=remote)
            la.warm()
        eng["la"] = la
        print(f"[sub] warm-up (kernel compile) {time.perf_counter() - tw:.1f} s", flush=True)
        warm.set()

        while not (stop.is_set() and ready.empty()):
            try:
                tk = ready.get(timeout=0.2)
            except queue.Empty:
                continue
            t_deq = time.time_ns()
            b = bufs[tk.buf_i]
            xp = cp if gpu else np
            if gpu:
                with stream:
                    t1 = time.perf_counter()
                    d_buf.set(b, stream=stream)
                    stream.synchronize()
                    t2 = time.perf_counter()
                    pred, st = la.process(d_buf, tk.sim_s, score=tk.seq >= max(WARMUP_TICKS, args.score_after) and not args.no_anomaly_score)
                    t3 = time.perf_counter()
                    if pred is not None:
                        counts = cp.bincount(pred, minlength=len(LABEL_NAMES)).get()
                        flagged = cp.flatnonzero(pred > 0)[:100]
                        flagged_codes = pred[flagged].get(); flagged = flagged.get()
                    t4 = time.perf_counter()
            else:
                t1 = t2 = time.perf_counter()
                pred, st = la.process(b, tk.sim_s, score=tk.seq >= max(WARMUP_TICKS, args.score_after) and not args.no_anomaly_score)
                t3 = time.perf_counter()
                if pred is not None:
                    counts = np.bincount(pred, minlength=len(LABEL_NAMES))
                    flagged = np.flatnonzero(pred > 0)[:100]
                    flagged_codes = pred[flagged]
                t4 = time.perf_counter()
            farm_kw = float(np.nansum(b[ROW_P, :my_panels])) / 1e3 if feed else None   # live view only
            free.put(tk.buf_i)                      # buffer can be reused now

            t5 = time.perf_counter()
            if pred is None:                        # window not full yet (first 10 ticks)
                counts, flagged, flagged_codes = np.zeros(len(LABEL_NAMES), int), [], []
            rec = {"seq": tk.seq, "sim_time_s": round(tk.sim_s, 1),
                   "n_flagged": int(counts[1:].sum()),
                   "by_class": {LABEL_NAMES[c]: int(counts[c]) for c in range(1, len(LABEL_NAMES)) if counts[c]},
                   "flagged": [[int(((p // args.ppg) * args.nsubs + args.sub_index) * args.ppg
                                    + p % args.ppg), int(cd)] for p, cd in zip(flagged, flagged_codes)]}
            if la.minute_recs and la.minute_recs[-1].get("_sent") is None:
                rec["minute_rollup"] = la.minute_recs[-1]          # new minute closed this tick
                la.minute_recs[-1]["_sent"] = True
            results_f.write(json.dumps(rec) + "\n")
            results_f.flush()
            t_deliv = time.time_ns()
            t6 = time.perf_counter()
            if feed:                                # after t_deliv: the view does not count as processing
                tod = tk.sim_s % 86400
                zones = None                        # farm map: flagged panels per zone and class
                if pred is not None:
                    from live_view import LIVE_ZONES
                    zx = np if isinstance(pred, np.ndarray) else cp      # GPU path: pred is still on the GPU
                    pz = pred[:my_panels]
                    fi = zx.flatnonzero(pz > 0)
                    nc = len(LABEL_NAMES)
                    if int(fi.size):                    # CuPy 13.0 fails on an empty bincount
                        zc = zx.bincount((fi * LIVE_ZONES // my_panels) * nc + pz[fi].astype(fi.dtype),
                                         minlength=LIVE_ZONES * nc).reshape(LIVE_ZONES, nc)
                        zc = zc.get() if zx is not np else zc
                    else:
                        zc = np.zeros((LIVE_ZONES, nc), dtype=np.int64)
                    zones = {"n": LIVE_ZONES, "per_class": {LABEL_NAMES[c]: zc[:, c].tolist()
                                                           for c in range(1, nc) if zc[:, c].any()}}
                feed.publish(tk.seq, tk.t_sample, {
                    "seq": tk.seq, "tod": f"{int(tod // 3600):02d}:{int(tod % 3600 // 60):02d}:{int(tod % 60):02d}",
                    "farm_kw": round(farm_kw, 1), "panels": my_panels, "n_flagged": rec["n_flagged"],
                    "by_class": rec["by_class"], "e2e_ms": round((t_deliv - tk.t_sample) / 1e6, 1),
                    "minute_rollup": rec.get("minute_rollup"), "zones": zones})

            lat = np.array(tk.lat) / 1e6
            rows.append({
                "seq": tk.seq, "groups": tk.groups, "partial": int(tk.partial),
                "dds_lat_med_ms": round(float(np.median(lat)), 3),
                "dds_lat_max_ms": round(float(lat.max()), 3),
                "assemble_ms": round((tk.t_ready - tk.t_sample) / 1e6, 3),
                "pack_ms": round(tk.pack_ns / 1e6, 3),
                "queue_ms": round((t_deq - tk.t_ready) / 1e6, 3),
                "h2d_ms": round((t2 - t1) * 1e3, 3),
                "compute_ms": round((t3 - t2) * 1e3, 3),
                "feat_ms": round(st["feat_ms"], 3), "infer_ms": round(st["infer_ms"], 3),
                "score_ms": round(st["score_ms"], 3), "rollup_ms": round(st["rollup_ms"], 3),
                "minute_ms": round(st["minute_ms"], 3),
                "d2h_ms": round((t4 - t3) * 1e3, 3),
                "deliver_ms": round((t6 - t5) * 1e3, 3),
                "e2e_ms": round((t_deliv - tk.t_sample) / 1e6, 3),
                # same, but starting when the first message was SENT, i.e. without
                # the simulator's time to generate the data (a real sensor has none)
                "e2e_from_send_ms": round((t_deliv - tk.t_pub_min) / 1e6, 3),
                "backlog": ready.qsize(),
                "n_flagged": int(counts[1:].sum()),
            })

    feed = None
    if args.live_port:
        from live_view import LiveFeed
        feed = LiveFeed(args.live_port, f"Solar farm live view: {args.panels:,} panels, {args.mode}")
        print(f"[sub] live view on http://{_hostname()}:{args.live_port}/  (tunnel: ssh -L "
              f"{args.live_port}:{_hostname()}:{args.live_port} <login node>)", flush=True)

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    # Do not join DDS until analytics are ready: the first GPU call compiles
    # kernels (can take ~30 s), and data arriving meanwhile would pile up.
    if not warm.wait(timeout=300):
        print("[sub] warm-up did not finish in 300 s", flush=True)

    # ---------------- DDS reader ----------------
    qos = dds.QosProvider(os.path.abspath(args.qos))
    participant = make_participant(qos, args.domain, "[sub]")
    topic_name = TOPIC if args.nsubs == 1 else f"{TOPIC}_{args.sub_index}"
    topic = dds.Topic(participant, topic_name, PanelBatch)
    reader = dds.DataReader(dds.Subscriber(participant), topic,
                            qos.datareader_qos_from_profile("Batch_Library::Reader"))

    ticks, last_done = {}, [-1]
    off_ns = int(args.clock_offset_ms * 1e6)        # 0 when publishers share this machine's clock

    def finish(seq):
        tk = ticks.pop(seq)
        tk.t_ready = time.time_ns()
        last_done[0] = max(last_done[0], seq)
        ready.put(tk)

    def on_data():
        for s in reader.take():
            if not s.info.valid:
                continue
            now = time.time_ns()
            d = s.data
            seq = d.seq
            if seq <= last_done[0] and seq not in ticks:
                counters["stale"] += 1
                continue
            tk = ticks.get(seq)
            if tk is None:
                try:
                    bi = free.get_nowait()
                except queue.Empty:
                    if seq not in dropped_ticks:    # analytics can't keep up
                        dropped_ticks.add(seq)
                        counters["overflow"] += 1
                    continue
                bufs[bi].fill(np.nan)
                tk = ticks[seq] = Tick(seq, bi, d.t_sample_ns - off_ns, d.sim_time_s)
                tk.t_first = now
            a = time.perf_counter_ns()
            b, f = bufs[tk.buf_i], (d.group_id // args.nsubs) * args.ppg
            v = as_np(d.voltage, np.float32)
            n = v.size
            b[ROW_V, f:f + n] = v
            b[ROW_I, f:f + n] = as_np(d.current, np.float32)
            b[ROW_P, f:f + n] = as_np(d.power, np.float32)
            b[ROW_STATUS, f:f + n] = as_np(d.status, np.uint8)
            b[ROW_LABEL, f:f + n] = as_np(d.label, np.uint8)
            tk.pack_ns += time.perf_counter_ns() - a
            tk.lat.append(now - (d.t_pub_ns - off_ns))
            tk.t_pub_min = min(tk.t_pub_min, d.t_pub_ns - off_ns)
            tk.groups += 1
            tk.t_last = now
            counters["samples"] += 1
            if tk.groups >= n_groups:
                finish(seq)

    cond = dds.StatusCondition(reader)
    cond.enabled_statuses = dds.StatusMask.DATA_AVAILABLE
    cond.set_handler(lambda _: on_data())
    waitset = dds.WaitSet()
    waitset += cond

    print(f"[sub {args.sub_index}/{args.nsubs}] mode={args.mode} N={args.panels} groups={n_groups} "
          f"topic={topic_name} host={_hostname()} domain={args.domain} "
          f"waiting for data ...", flush=True)
    t_start = time.time()
    t_last_data, n_seen = time.time(), 0
    while time.time() - t_start < args.duration:
        waitset.dispatch(dds.Duration(seconds=0, nanoseconds=50_000_000))
        now = time.time_ns()
        for seq in [s for s, tk in ticks.items()
                    if now - tk.t_first > args.assembly_timeout * 1e9]:
            ticks[seq].partial = True
            counters["partial"] += 1
            finish(seq)
        if counters["samples"] != n_seen:
            n_seen, t_last_data = counters["samples"], time.time()
        elif n_seen and time.time() - t_last_data > args.idle_exit:
            break
        if len(rows) and len(rows) % 10 == 0 and rows[-1]["seq"] != getattr(main, "_p", -1):
            r = rows[-1]
            main._p = r["seq"]
            print(f"[sub] tick {r['seq']} e2e {r['e2e_ms']:.1f} ms "
                  f"(dds {r['dds_lat_med_ms']:.2f} | asm {r['assemble_ms']:.1f} | "
                  f"h2d {r['h2d_ms']:.3f} | comp {r['compute_ms']:.2f}) backlog {r['backlog']}",
                  flush=True)

    for seq in list(ticks):
        ticks[seq].partial = True
        finish(seq)
    stop.set()
    th.join(timeout=30)
    results_f.close()

    # ---------------- summary ----------------
    rows.sort(key=lambda r: r["seq"])
    with open(args.out + "_ticks.csv", "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    m = [r for r in rows if r["seq"] >= WARMUP_TICKS]
    print("\n========== SUMMARY ==========")
    print(f"inference={args.infer}")
    print(f"mode={args.mode}  N={args.panels}  subscriber {args.sub_index + 1} of {args.nsubs} "
          f"({my_panels:,} panels)  groups/tick={n_groups}  ticks measured={len(m)}")
    print(f"partial ticks={counters['partial']}  dropped ticks={counters['overflow']}  "
          f"stale samples={counters['stale']}")
    if m:
        col = lambda k: np.array([r[k] for r in m])
        e2e = col("e2e_ms")
        print(f"end-to-end ms   p50 {pct(e2e,50):8.2f}  p95 {pct(e2e,95):8.2f}  "
              f"p99 {pct(e2e,99):8.2f}  max {e2e.max():8.2f}")
        complete = col("partial") == 0
        e2s = col("e2e_from_send_ms")
        print(f"from 1st send   p50 {pct(e2s,50):8.2f}  p95 {pct(e2s,95):8.2f}  "
              f"p99 {pct(e2s,99):8.2f}   (excludes simulator time)")
        print(f"complete ticks  {100 * np.mean(complete):.1f} % (all {n_groups} groups arrived)")
        print(f"within 1 s      {100 * np.mean(complete & (e2e <= 1000)):.1f} % of ticks "
              f"(complete AND <= 1000 ms)")
        for k in ["dds_lat_med_ms", "dds_lat_max_ms", "assemble_ms", "pack_ms", "queue_ms",
                  "h2d_ms", "compute_ms", "feat_ms", "infer_ms", "score_ms", "rollup_ms",
                  "d2h_ms", "deliver_ms"]:
            print(f"  {k:<16} median {np.median(col(k)):9.3f}   p99 {pct(col(k), 99):9.3f}")
        mm = col("minute_ms"); mm = mm[mm > 0]
        if mm.size:
            print(f"  minute close + forecast: median {np.median(mm):.3f} ms  max {mm.max():.3f} ms "
                  f"({mm.size} minutes)")
        dur = (m[-1]["seq"] - m[0]["seq"] + 1) if len(m) > 1 else 1
        print(f"throughput      {sum(r['groups'] for r in m) * args.ppg / dur / args.period:,.0f} "
              f"panel-samples/s (arrival target {my_panels / args.period:,.0f}/s)")
        print(f"max backlog     {col('backlog').max()} ticks")
    try:
        print(f"DDS status      samples lost {reader.sample_lost_status.total_count}  "
              f"rejected {reader.sample_rejected_status.total_count}", flush=True)
    except Exception as e:
        print(f"DDS status      unavailable ({type(e).__name__})")
    rep = eng["la"].summary()
    print(f"\n---- live anomaly detection ({rep['ticks_scored']} ticks, daylight panels) ----"
          + ("   [scoring off: fast mode]" if args.no_anomaly_score else ""))
    for nm, r in rep["per_class"].items():
        if r["support"]:
            print(f"  {nm:>13}  P {r['precision']:.3f}  R {r['recall']:.3f}  F1 {r['f1']:.3f}  "
                  f"support {r['support']:,}")
    bm, br, bw = rep["binary_model"], rep["binary_rule"], rep["raw_binary_model"]
    print(f"  macro-F1 (faults present) {rep['macro_f1_faults']:.3f}   (raw model {rep['raw_macro_f1_faults']:.3f})")
    print(f"  fault/no-fault F1: model+persistence {bm['f1']:.3f}  raw model {bw['f1']:.3f}  rule {br['f1']:.3f}")
    print(f"  healthy panels falsely flagged: {100 * rep['normal_false_alarm_rate']:.2f}% "
          f"(raw model {100 * rep['raw_normal_false_alarm_rate']:.2f}%)")
    print(f"---- live forecasting ({rep['minutes']} minutes rolled up, {rep['days_closed']} days closed) ----")
    for h, d in rep["forecast"].items():
        if d:
            print(f"  +{h:>6}  " + "   ".join(f"{k}: MAE {v['MAE_W']:.2f} RMSE {v['RMSE_W']:.2f} W"
                                           for k, v in d.items()) + f"   (n={d['model']['n']})")
    if not any(rep["forecast"].values()):
        print("  no forecast reached its target minute (needs >60 simulated minutes of data)")
    with open(args.out + "_rollups.jsonl", "w") as fh:
        for r in eng["la"].minute_recs:
            r.pop("_sent", None)
            fh.write(json.dumps({"type": "minute", **r}) + "\n")
        for r in eng["la"].daily_recs:
            fh.write(json.dumps({"type": "day", **r}) + "\n")
    if feed:
        scr = feed.screen_ms()
        hid = feed.screen_hidden() if hasattr(feed, "screen_hidden") else set()
        with open(args.out + "_screen.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["seq", "e2e_ms", "screen_ms", "hidden"])
            e2e_by = {r["seq"]: r["e2e_ms"] for r in rows}
            for sq in sorted(scr):
                w.writerow([sq, e2e_by.get(sq, ""), round(scr[sq], 3), int(sq in hid)])
        v = np.array([x for sq, x in scr.items() if sq >= WARMUP_TICKS and sq not in hid])
        n_hid = sum(1 for sq in hid if sq >= WARMUP_TICKS)
        print(f"\n---- live view (panel sample -> painted in a browser -> ack back) ----")
        if v.size:
            print(f"  ticks shown {v.size} of {len(m)}   screen ms p50 {pct(v, 50):.1f}  p95 {pct(v, 95):.1f}  "
                  f"p99 {pct(v, 99):.1f}  max {v.max():.1f}   within 1 s {100 * np.mean(v <= 1000):.1f} %")
            print(f"  (upper bound: includes the ack's trip back from the browser; file {args.out}_screen.csv)")
        else:
            print("  no browser acknowledged any tick while visible (was the page open?)")
        if n_hid:
            print(f"  ticks drawn after the page was hidden: {n_hid} (kept out of the numbers above)")
        feed.close()
    with open(args.out + "_analytics.json", "w") as fh:
        json.dump(rep, fh, indent=2)
    print(f"files: {args.out}_ticks.csv  _results.jsonl  _rollups.jsonl  _analytics.json")
    remote = getattr(eng.get("la"), "infer", None)
    if remote is not None and hasattr(remote, "close"):
        remote.close()                     # unregister + free CUDA shared memory before leaving


if __name__ == "__main__":
    import sys
    main()
    # Leave without Python's interpreter shutdown: DDS, Triton client threads and
    # CUDA IPC buffers can make the normal exit hang (seen in job 47874). Every
    # result file is already written and closed at this point.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
