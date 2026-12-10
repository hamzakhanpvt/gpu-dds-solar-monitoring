"""
Step 2 subscriber: receive batches, assemble each tick, run analytics on CPU or
GPU, deliver results, and timestamp every stage against the 1 s budget.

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
import queue
import threading
import time

import numpy as np
import rti.connextdds as dds

from solar_analytics import N_ROWS, ROW_I, ROW_LABEL, ROW_P, ROW_STATUS, ROW_V, detect, score
from solar_batch_types import PanelBatch, PanelBatch16

TOPIC = "solarBatchTopic"
WARMUP_TICKS = 3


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
    a.add_argument("--idle-exit", type=float, default=8.0,
                   help="exit after this many s without data (once data has arrived)")
    a.add_argument("--assembly-timeout", type=float, default=0.5,
                   help="process an incomplete tick after this many s")
    a.add_argument("--pool", type=int, default=4, help="host buffers (ticks in flight)")
    a.add_argument("--domain", type=int, default=int(os.environ.get("SOLAR_DOMAIN", 47)))
    a.add_argument("--qos", default="solar_batch_qos.xml")
    a.add_argument("--out", default="results/run")
    a.add_argument("--f16", action="store_true",
                   help="receive 16-bit half-float V, I, P (PanelBatch16, topic ...16)")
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
    rows, score_tot = [], [0, 0, 0]
    results_f = open(args.out + "_results.jsonl", "w")
    stop = threading.Event()
    warm = threading.Event()          # set when GPU kernels are compiled
    dropped_ticks = set()

    # ---------------- worker: analytics + delivery ----------------
    def worker():
        tw = time.perf_counter()
        if gpu:
            stream = cp.cuda.Stream(non_blocking=True)
            d_buf = cp.empty((N_ROWS, n_pad), cp.float32)
            with stream:                         # compile kernels before data arrives
                d_buf.fill(1.0)
                detect(cp, d_buf, args.ppg)
            stream.synchronize()
        else:
            detect(np, np.ones((N_ROWS, n_pad), np.float32), args.ppg)
        print(f"[sub] warm-up (kernel compile) {time.perf_counter() - tw:.1f} s", flush=True)
        warm.set()

        while not (stop.is_set() and ready.empty()):
            try:
                tk = ready.get(timeout=0.2)
            except queue.Empty:
                continue
            t_deq = time.time_ns()
            b = bufs[tk.buf_i]
            if gpu:
                with stream:
                    t1 = time.perf_counter()
                    d_buf.set(b, stream=stream)
                    stream.synchronize()
                    t2 = time.perf_counter()
                    code, gkw, day = detect(cp, d_buf, args.ppg)
                    stream.synchronize()
                    t3 = time.perf_counter()
                    code_h, gkw_h, day_h = code.get(), gkw.get(), day.get()
                    t4 = time.perf_counter()
            else:
                t1 = t2 = time.perf_counter()
                code_h, gkw_h, day_h = detect(np, b, args.ppg)
                t3 = t4 = time.perf_counter()

            tp, fp, fn = score(np, code_h, b[ROW_LABEL], day_h)
            free.put(tk.buf_i)                      # buffer can be reused now

            t5 = time.perf_counter()
            flagged = np.flatnonzero(code_h)
            rec = {"seq": tk.seq, "sim_time_s": round(tk.sim_s, 1),
                   "farm_kw": round(float(np.nansum(gkw_h)), 2),
                   "n_flagged": int(flagged.size),
                   "flagged": [[int(((p // args.ppg) * args.nsubs + args.sub_index) * args.ppg
                                    + p % args.ppg), int(code_h[p])] for p in flagged[:100]]}
            results_f.write(json.dumps(rec) + "\n")
            results_f.flush()
            t_deliv = time.time_ns()
            t6 = time.perf_counter()

            if tk.seq >= WARMUP_TICKS:
                score_tot[0] += tp; score_tot[1] += fp; score_tot[2] += fn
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
                "d2h_ms": round((t4 - t3) * 1e3, 3),
                "deliver_ms": round((t6 - t5) * 1e3, 3),
                "e2e_ms": round((t_deliv - tk.t_sample) / 1e6, 3),
                # same, but starting when the first message was SENT, i.e. without
                # the simulator's time to generate the data (a real sensor has none)
                "e2e_from_send_ms": round((t_deliv - tk.t_pub_min) / 1e6, 3),
                "backlog": ready.qsize(),
                "n_flagged": int(flagged.size),
            })

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    # Do not join DDS until analytics are ready: the first GPU call compiles
    # kernels (can take ~30 s), and data arriving meanwhile would pile up.
    if not warm.wait(timeout=300):
        print("[sub] warm-up did not finish in 300 s", flush=True)

    # ---------------- DDS reader ----------------
    qos = dds.QosProvider(os.path.abspath(args.qos))
    participant = make_participant(qos, args.domain, "[sub]")
    base = TOPIC + ("16" if args.f16 else "")
    topic_name = base if args.nsubs == 1 else f"{base}_{args.sub_index}"
    topic = dds.Topic(participant, topic_name, PanelBatch16 if args.f16 else PanelBatch)
    # 16-bit: reinterpret the uint16 bits as half floats; numpy widens to float32 on assignment
    vals = (lambda seq: as_np(seq, np.uint16).view(np.float16)) if args.f16 else (lambda seq: as_np(seq, np.float32))
    reader = dds.DataReader(dds.Subscriber(participant), topic,
                            qos.datareader_qos_from_profile("Batch_Library::Reader"))

    ticks, last_done = {}, [-1]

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
                tk = ticks[seq] = Tick(seq, bi, d.t_sample_ns, d.sim_time_s)
                tk.t_first = now
            a = time.perf_counter_ns()
            b, f = bufs[tk.buf_i], (d.group_id // args.nsubs) * args.ppg
            v = vals(d.voltage)
            n = v.size
            b[ROW_V, f:f + n] = v
            b[ROW_I, f:f + n] = vals(d.current)
            b[ROW_P, f:f + n] = vals(d.power)
            b[ROW_STATUS, f:f + n] = as_np(d.status, np.uint8)
            b[ROW_LABEL, f:f + n] = as_np(d.label, np.uint8)
            tk.pack_ns += time.perf_counter_ns() - a
            tk.lat.append(now - d.t_pub_ns)
            tk.t_pub_min = min(tk.t_pub_min, d.t_pub_ns)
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
          f"topic={topic_name} host={os.uname().nodename} domain={args.domain} "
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
                  "h2d_ms", "compute_ms", "d2h_ms", "deliver_ms"]:
            print(f"  {k:<16} median {np.median(col(k)):9.3f}   p99 {pct(col(k), 99):9.3f}")
        dur = (m[-1]["seq"] - m[0]["seq"] + 1) if len(m) > 1 else 1
        print(f"throughput      {sum(r['groups'] for r in m) * args.ppg / dur:,.0f} panel-samples/s "
              f"(arrival target {my_panels:,}/s for this subscriber at 1 s period)")
        print(f"max backlog     {col('backlog').max()} ticks")
    try:
        print(f"DDS status      samples lost {reader.sample_lost_status.total_count}  "
              f"rejected {reader.sample_rejected_status.total_count}", flush=True)
    except Exception as e:
        print(f"DDS status      unavailable ({type(e).__name__})")
    tp, fp, fn = score_tot
    if tp + fp + fn:
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else float("nan")
        print(f"detection       precision {prec:.3f}  recall {rec:.3f}  F1 {f1:.3f}  "
              f"(TP {tp} FP {fp} FN {fn})")
    print(f"files: {args.out}_ticks.csv  {args.out}_results.jsonl")


if __name__ == "__main__":
    main()
