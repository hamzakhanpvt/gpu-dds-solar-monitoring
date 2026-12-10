"""
Step 2 publisher: batched, typed telemetry for a configurable number of panels.

Every tick (default 1 s) it simulates ALL of its panels and writes one
PanelBatch per group (default 250 panels per group). Several publisher
processes can share the farm: process p of P owns groups g with g % P == p.
This keeps the participant count fixed (license limit: 6) for any N.

Example (4 publishers, 100,000 panels, 120 s):
  for p in 0 1 2 3; do python solar_batch_pub.py --panels 100000 --nprocs 4 --proc $p --duration 120 & done
"""
import argparse
import array
import os
import time

import numpy as np
import rti.connextdds as dds

from solar_batch_types import PanelBatch, MAX_PANELS_PER_GROUP
from solar_sim import FarmSim
from solar_sim2 import FarmSim2

TOPIC = "solarBatchTopic"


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
    a.add_argument("--ppg", type=int, default=250, help="panels per group (<= 2500)")
    a.add_argument("--nprocs", type=int, default=1)
    a.add_argument("--proc", type=int, default=0)
    a.add_argument("--nsubs", type=int, default=1,
                   help="split the farm over this many subscribers (one topic each)")
    a.add_argument("--period", type=float, default=1.0, help="seconds between ticks")
    a.add_argument("--duration", type=float, default=60.0, help="seconds to run")
    a.add_argument("--sim-start-hour", type=float, default=12.0)
    a.add_argument("--time-scale", type=float, default=1.0,
                   help="simulated seconds per real second (e.g. 60 = 1 min per tick)")
    a.add_argument("--anomaly-rate", type=float, default=None,
                   help="fault starts per panel per sim second (default: 5e-5 v1, 2e-5 v2)")
    a.add_argument("--sim", choices=["v1", "v2"], default="v1",
                   help="v1 = step-2 simulator, v2 = step-3 weather + realistic faults")
    a.add_argument("--fault-frac", type=float, default=0.03,
                   help="v2 only: share of panels already in a fault episode at start")
    a.add_argument("--sim-start-day", type=int, default=160,
                   help="v2 only: simulated day (150-179 = days the models never saw)")
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--domain", type=int, default=int(os.environ.get("SOLAR_DOMAIN", 47)))
    a.add_argument("--qos", default="solar_batch_qos.xml")
    a.add_argument("--start-at", type=float, default=0.0,
                   help="common UNIX time (s) of tick 0 for ALL publishers; 0 = next whole period")
    a.add_argument("--spread-ms", type=float, default=0.0,
                   help="spread this process's writes evenly over this many ms "
                        "instead of one burst (pacing for small network buffers)")
    a.add_argument("--wait-sub", type=float, default=30.0,
                   help="wait up to this many s for a subscriber before starting")
    return a.parse_args()


def f32(x):
    out = array.array("f")
    out.frombytes(np.ascontiguousarray(x, dtype=np.float32).tobytes())
    return out


def u8(x):
    out = array.array("B")
    out.frombytes(np.ascontiguousarray(x, dtype=np.uint8).tobytes())
    return out


def main():
    args = parse()
    assert args.ppg <= MAX_PANELS_PER_GROUP
    n_groups = -(-args.panels // args.ppg)
    my_groups = [g for g in range(n_groups) if g % args.nprocs == args.proc]
    # (group, first global panel, start, end) inside this process's arrays
    offs, idx, o = [], [], 0
    for g in my_groups:
        lo, hi = g * args.ppg, min((g + 1) * args.ppg, args.panels)
        offs.append((g, lo, o, o + (hi - lo)))
        idx.append(np.arange(lo, hi))
        o += hi - lo
    idx = np.concatenate(idx) if idx else np.zeros(0, np.int64)

    if args.sim == "v2":
        sim = FarmSim2(idx, args.ppg, seed=args.seed,
                       anomaly_rate=2e-5 if args.anomaly_rate is None else args.anomaly_rate,
                       initial_fault_frac=args.fault_frac)
    else:
        sim = FarmSim(idx, args.ppg, seed=args.seed,
                      anomaly_rate=5e-5 if args.anomaly_rate is None else args.anomaly_rate)

    qos = dds.QosProvider(os.path.abspath(args.qos))

    tag = f"[pub {args.proc}/{args.nprocs}]"
    participant = make_participant(qos, args.domain, tag)
    # one topic per subscriber partition: group g goes to partition g % nsubs
    pub = dds.Publisher(participant)
    wqos = qos.datawriter_qos_from_profile("Batch_Library::Writer")
    writers = []
    for k in range(args.nsubs):
        name = TOPIC if args.nsubs == 1 else f"{TOPIC}_{k}"
        writers.append(dds.DataWriter(pub, dds.Topic(participant, name, PanelBatch), wqos))
    print(f"{tag} N={args.panels} groups={len(my_groups)}/{n_groups} panels_here={idx.size} "
          f"period={args.period}s nsubs={args.nsubs} domain={args.domain}", flush=True)

    t_wait = time.time()
    while args.wait_sub > 0 and time.time() - t_wait < args.wait_sub:
        try:
            if all(w.publication_matched_status.current_count > 0 for w in writers):
                break
        except Exception:
            time.sleep(3)
            break
        time.sleep(0.2)
    time.sleep(1.0)                       # let the reader finish matching

    samples = {g: PanelBatch(group_id=g) for g in my_groups}
    period_ns = int(args.period * 1e9)
    # All publisher processes must use the SAME tick-0 time, otherwise tick k of
    # one process is a different instant from tick k of another (seq mismatch).
    if args.start_at > 0:
        t0_ns = int(args.start_at * 1e9)
    else:
        t0_ns = (time.time_ns() // period_ns + 1) * period_ns
    sim0 = args.sim_start_hour * 3600.0
    if args.sim == "v2":
        sim0 += args.sim_start_day * 86400.0          # absolute time: weather depends on the day
    n_ticks = int(args.duration / args.period)

    sim_ms, write_ms, late = [], [], 0
    for k in range(n_ticks):
        t_tick = t0_ns + k * period_ns
        delay = (t_tick - time.time_ns()) / 1e9
        if delay > 0:
            time.sleep(delay)
        elif delay < -args.period / 2:
            late += 1                     # too late for this tick: skip, don't send stale data
            continue

        a = time.perf_counter()
        sim_s = sim0 + k * args.period * args.time_scale
        v, i, p, st, lab = sim.step(sim_s, dt_s=args.period * args.time_scale)
        b = time.perf_counter()
        gap = args.spread_ms / 1e3 / max(len(offs), 1)
        for j, (g, first, s, e) in enumerate(offs):
            if gap > 0:
                wait = b + j * gap - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            smp = samples[g]
            smp.seq = k
            smp.t_sample_ns = t_tick
            smp.sim_time_s = sim_s
            smp.first_panel = first
            smp.voltage = f32(v[s:e])
            smp.current = f32(i[s:e])
            smp.power = f32(p[s:e])
            smp.status = u8(st[s:e])
            smp.label = u8(lab[s:e])
            smp.t_pub_ns = time.time_ns()
            writers[g % args.nsubs].write(smp)
        c = time.perf_counter()
        sim_ms.append((b - a) * 1e3)
        write_ms.append((c - b) * 1e3)

        if (k + 1) % 10 == 0:
            print(f"{tag} tick {k + 1}/{n_ticks} sim {np.median(sim_ms[-10:]):.2f} ms "
                  f"write {np.median(write_ms[-10:]):.2f} ms late {late}", flush=True)

    if write_ms:
        print(f"{tag} DONE ticks={n_ticks} late={late} "
              f"sim median {np.median(sim_ms):.2f} ms | write median {np.median(write_ms):.2f} ms "
              f"p99 {np.percentile(write_ms, 99):.2f} ms", flush=True)
    time.sleep(2.0)                       # let reliable resends finish


if __name__ == "__main__":
    main()
