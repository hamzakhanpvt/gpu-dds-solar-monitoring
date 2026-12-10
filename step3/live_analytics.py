"""
Online analytics for the live subscriber (step 3b). numpy or cupy (pass xp).

Every tick (1 s of data):
  1. features   : LiveFeatures ring buffers (last W ticks) -> 13 features/panel
  2. inference  : trained anomaly MLP -> one of 9 classes per panel
  3. alarm persistence: soiling / degradation last hours, a cloud edge passes
                  in seconds, so a slow-fault alarm is kept only if the panel was
                  classified as slow-faulty for most of the last ~2 minutes
                  (exponential average, alpha 1/120, threshold 0.6). Fast faults
                  alarm immediately.
  4. scoring    : confusion matrices (raw model and with persistence) against the
                  simulator's true labels (daylight only, window full), plus the
                  rule detector
  4. rollup     : per-panel running sums for the current simulated minute
Every simulated minute:
  5. minute rollup per group -> forecaster (trained MLP on top of smart
     persistence) for +1, +15, +60 min; forecasts are scored when their
     target minute arrives (MAE/RMSE vs. persistence and smart persistence)
Every simulated day:
  6. daily energy per group (kWh)
Only inference runs here: both models were trained offline (train.py).
"""
import math
import os
from collections import deque

import numpy as np

from mlp import MLP
from solar_features import W, LiveFeatures, rule_baseline
from solar_sim2 import DEGRADATION, LABEL_NAMES, N_CLASSES, SOILING, clear_sky

HIST, HORIZONS, DAY_CS = 60, (1, 15, 60), 50.0
SLOW_ALPHA, SLOW_THR = 1 / 120, 0.6


class LiveAnalytics:
    def __init__(self, xp, n, ppg, models_dir, sync=lambda: None, infer=None):
        self.xp, self.n, self.ppg, self.G = xp, n, ppg, n // ppg
        self.sync = sync
        self.infer = infer                     # None = in-process; else callable X -> classes (Triton)
        self.feat = LiveFeatures(xp, n, ppg)
        self.an = MLP.load(os.path.join(models_dir, "anomaly.npz"), xp)
        self.fc = MLP.load(os.path.join(models_dir, "forecaster.npz"), np)   # tiny: CPU is enough
        self._reset_state()

    def _reset_state(self):
        xp, n = self.xp, self.n
        self.feat = LiveFeatures(xp, n, self.ppg)
        self.conf = xp.zeros(N_CLASSES * N_CLASSES, xp.int64)        # with persistence
        self.conf_raw = xp.zeros(N_CLASSES * N_CLASSES, xp.int64)    # raw model output
        self.slow_ema = xp.zeros(n, xp.float32)
        self.rule = xp.zeros(4, xp.int64)                                    # tp fp fn tn
        self.sum_p = xp.zeros(n, xp.float64)
        self.cnt = xp.zeros(n, xp.float64)
        self.minute = None
        self.hist = deque(maxlen=HIST)                                       # (minute, G array W/panel)
        self.pending = {}                                                    # (target minute, h) -> preds
        self.err = {h: {k: [0.0, 0.0, 0] for k in ("model", "smart", "persist")} for h in HORIZONS}
        self.day, self.energy_wh = None, np.zeros(self.G)
        self.minute_recs, self.daily_recs = [], []
        self.ticks_scored = 0

    # ------------------------------------------------------------------ per tick
    def process(self, buf, sim_s, score=True):
        """buf: (5, n) on the device of xp; rows V, I, P, status, label."""
        xp, t = self.xp, {}
        import time
        c = time.perf_counter
        tod = sim_s % 86400.0

        a = c()
        self.feat.push(buf[0], buf[1], buf[2])
        out = None
        if self.feat.ready:
            X, day = self.feat.compute(tod)
            self.sync(); b = c(); t["feat_ms"] = (b - a) * 1e3
            raw = self.infer(X) if self.infer is not None else self.an.predict(X)
            slow = (raw == SOILING) | (raw == DEGRADATION)
            self.slow_ema *= (1 - SLOW_ALPHA)
            self.slow_ema += SLOW_ALPHA * slow
            pred = xp.where(slow & (self.slow_ema < SLOW_THR), 0, raw)
            self.sync(); a = c(); t["infer_ms"] = (a - b) * 1e3
            if score:
                y = buf[4].astype(xp.int64)
                yp = (y * N_CLASSES + pred)[day]
                if yp.size:                    # empty when no panel is in daylight; CuPy 13.0 fails on an empty bincount
                    self.conf += xp.bincount(yp, minlength=N_CLASSES ** 2)
                    self.conf_raw += xp.bincount((y * N_CLASSES + raw)[day], minlength=N_CLASSES ** 2)
                r, yt = rule_baseline(X)[day], (y > 0)[day]
                self.rule += xp.stack([(r & yt).sum(), (r & ~yt).sum(), (~r & yt).sum(), (~r & ~yt).sum()])
                self.ticks_scored += 1
            out = pred
            self.sync(); t["score_ms"] = (c() - a) * 1e3
        else:
            t["feat_ms"] = t["infer_ms"] = t["score_ms"] = 0.0

        # minute rollup (close the previous minute first)
        a = c()
        m = int(sim_s // 60)
        t["minute_ms"] = 0.0
        if self.minute is not None and m != self.minute:
            b = c(); self._close_minute(); t["minute_ms"] = (c() - b) * 1e3
        if self.minute != m:
            self.minute = m
        p = buf[2]
        ok = ~xp.isnan(p)
        self.sum_p += xp.where(ok, p, 0.0)
        self.cnt += ok
        self.sync(); t["rollup_ms"] = (c() - a) * 1e3 - t["minute_ms"]
        return out, t

    # ------------------------------------------------------------------ per minute
    def _close_minute(self):
        xp, m = self.xp, self.minute
        mean_panel = self.sum_p / xp.maximum(self.cnt, 1)
        mean_panel = xp.where(self.cnt > 0, mean_panel, xp.nan).reshape(self.G, self.ppg)
        gm = xp.nanmean(mean_panel, axis=1)
        gm = gm.get() if xp is not np else gm                                 # G values -> host
        self.sum_p[...] = 0.0
        self.cnt[...] = 0.0
        tod = (m * 60.0) % 86400.0
        cs_m = float(clear_sky(tod))

        # score forecasts that targeted this minute
        truth = gm / 400.0
        for h in HORIZONS:
            pr = self.pending.pop((m, h), None)
            if pr is None or cs_m <= DAY_CS:
                continue
            ok = ~np.isnan(truth)
            for k, v in zip(("model", "smart", "persist"), pr):
                d = (v[ok] - truth[ok]) * 400.0
                e = self.err[h][k]
                e[0] += float(np.abs(d).sum()); e[1] += float((d ** 2).sum()); e[2] += int(ok.sum())

        # history, energy, records
        if self.hist and self.hist[-1][0] != m - 1:
            self.hist.clear()                                                 # gap -> restart window
        self.hist.append((m, gm))
        day = m // 1440
        if self.day is None:
            self.day = day
        if day != self.day:
            self.daily_recs.append({"day": self.day, "farm_kwh": round(float(self.energy_wh.sum()) / 1e3, 1),
                                    "group_kwh": np.round(self.energy_wh / 1e3, 2).tolist()})
            self.energy_wh[:] = 0.0
            self.day = day
        self.energy_wh += np.nan_to_num(gm) * self.ppg / 60.0
        rec = {"minute": m, "tod": f"{int(tod // 3600):02d}:{int(tod % 3600 // 60):02d}",
               "farm_kw": round(float(np.nansum(gm)) * self.ppg / 1e3, 2)}

        # new forecasts from the last 60 minutes
        if len(self.hist) == HIST and cs_m > DAY_CS / 2:
            H = np.stack([g for _, g in self.hist], axis=1) / 400.0          # (G, 60)
            H = np.nan_to_num(H)
            cs_now = cs_m / 1000.0
            cs_fut = np.array([clear_sky(((m + h) * 60.0) % 86400.0) for h in HORIZONS]) / 1000.0
            ang = 2 * math.pi * tod / 86400.0
            extra = np.concatenate([[cs_now], cs_fut, [math.sin(ang), math.cos(ang)]])
            X = np.concatenate([H, np.repeat(extra[None], self.G, 0)], axis=1).astype(np.float32)
            p_now = H[:, -1:].repeat(len(HORIZONS), 1)
            smart = p_now * (cs_fut / max(cs_now, 1e-3)) if cs_now * 1000 > DAY_CS else p_now
            model = np.maximum(smart + self.fc.predict(X), 0.0)
            for k, h in enumerate(HORIZONS):
                self.pending[(m + h, h)] = (model[:, k], smart[:, k], p_now[:, k])
            rec["forecast_farm_kw"] = {f"+{h}min": round(float(model[:, k].sum()) * 400 * self.ppg / 1e3, 2)
                                       for k, h in enumerate(HORIZONS)}
        self.minute_recs.append(rec)

    # ------------------------------------------------------------------ warm-up / summary
    def warm(self):
        """
        Compile every GPU kernel before data arrives: features, inference,
        persistence, SCORING and the MINUTE CLOSE. (CuPy compiles a kernel the
        first time it is used; in the first cluster run the scoring and minute
        kernels compiled during live data, stalling the loop for 5-10 s.)
        Runs on a throw-away state; the real state is reset afterwards.
        """
        buf = self.xp.ones((5, self.n), self.xp.float32)
        for k in range(W + 4):                        # crosses one minute boundary
            self.process(buf, 43190.0 + 2 * k, score=True)
        self.sync()
        self._reset_state()

    def summary(self):
        xp = self.xp
        g = (lambda a: a.get()) if xp is not np else (lambda a: a)
        rep = {"ticks_scored": self.ticks_scored}
        for key, conf in (("", self.conf), ("raw_", self.conf_raw)):
            C = g(conf).reshape(N_CLASSES, N_CLASSES)
            pc, f1s = {}, []
            for c in range(N_CLASSES):
                tp, fp, fn = C[c, c], C[:, c].sum() - C[c, c], C[c, :].sum() - C[c, c]
                pr = tp / (tp + fp) if tp + fp else 0.0
                rc = tp / (tp + fn) if tp + fn else 0.0
                f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
                pc[LABEL_NAMES[c]] = {"precision": float(pr), "recall": float(rc),
                                      "f1": float(f1), "support": int(C[c, :].sum())}
                if c and C[c, :].sum():
                    f1s.append(f1)
            rep[key + "per_class"] = pc
            rep[key + "macro_f1_faults"] = float(np.mean(f1s)) if f1s else float("nan")
            tp = C[1:, 1:].sum()
            rep[key + "binary_model"] = _prf(tp, C[:, 1:].sum() - tp, C[1:, :].sum() - tp)
            rep[key + "normal_false_alarm_rate"] = float(C[0, 1:].sum() / max(C[0, :].sum(), 1))
        r = g(self.rule)
        rep["binary_rule"] = _prf(r[0], r[1], r[2])
        rep["forecast"] = {}
        for h in HORIZONS:
            rep["forecast"][f"{h}min"] = {k: {"MAE_W": e[0] / e[2], "RMSE_W": math.sqrt(e[1] / e[2]), "n": e[2]}
                                          for k, e in self.err[h].items() if e[2]}
        rep["minutes"], rep["days_closed"] = len(self.minute_recs), len(self.daily_recs)
        return rep


def _prf(tp, fp, fn):
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": float(pr), "recall": float(rc), "f1": float(2 * pr * rc / (pr + rc)) if pr + rc else 0.0}
