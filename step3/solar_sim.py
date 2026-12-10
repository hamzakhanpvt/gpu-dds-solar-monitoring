"""
Vectorised solar-farm simulator with labelled anomalies (used by the publisher).

Physics per panel (400 W module, hot-climate ambient):
  irradiance G(t)  : clear-sky day curve x slow per-group cloud factor
  module temp      : T = T_amb + 25 * G / 800
  power            : P = P_stc * G/1000 * (1 + gamma (T - 25)) * mismatch
  voltage          : V_mp with temperature and log-irradiance dependence
  current          : I = P / V           (so P = V * I holds exactly)

Injected anomalies (ground-truth label codes):
  1 SHADING       current drops 30-60 % for 1-5 min
  2 OPEN_CIRCUIT  current = 0, voltage -> V_oc, for 1-10 min
  3 DEGRADED      current -15 % for 10-60 min
  4 SENSOR_SPIKE  voltage reading x1.5 for one tick
"""
import numpy as np

P_STC, V_MP, V_OC = 400.0, 37.0, 45.0
GAMMA_P, BETA_V = -0.004, -0.003

NORMAL, SHADING, OPEN_CIRCUIT, DEGRADED, SENSOR_SPIKE = 0, 1, 2, 3, 4
LABEL_NAMES = {0: "normal", 1: "shading", 2: "open_circuit", 3: "degraded", 4: "sensor_spike"}
STATUS_OK, STATUS_WARNING, STATUS_FAULT = 0, 1, 2

# episode duration ranges in simulated seconds
_DURATION_S = {SHADING: (60, 300), OPEN_CIRCUIT: (60, 600),
               DEGRADED: (600, 3600), SENSOR_SPIKE: (1, 1)}


def clear_sky(sim_s):
    h = (sim_s / 3600.0) % 24.0
    return 1000.0 * max(0.0, np.sin(np.pi * (h - 6.0) / 12.0)) ** 1.2


def cloud_factor(groups, sim_s):
    """Deterministic, smooth cloud attenuation per group (same in every process)."""
    phi = (groups * 2.399963) % (2 * np.pi)
    psi = (groups * 1.618034) % (2 * np.pi)
    w = 0.5 + 0.5 * np.sin(2 * np.pi * sim_s / 900.0 + phi) * np.sin(2 * np.pi * sim_s / 2300.0 + psi)
    return 1.0 - 0.35 * np.clip(w, 0.0, 1.0) ** 3


class FarmSim:
    def __init__(self, panel_idx, panels_per_group, seed=0, anomaly_rate=5e-5):
        self.idx = np.asarray(panel_idx, dtype=np.int64)
        self.n = self.idx.size
        self.group = self.idx // panels_per_group
        self.rng = np.random.default_rng([seed, int(self.idx[0]) if self.n else 0])
        self.mismatch = 1.0 + 0.02 * self.rng.standard_normal(self.n)
        self.anomaly_rate = anomaly_rate          # episode starts per panel per tick
        self.ep_type = np.zeros(self.n, np.uint8)
        self.ep_left = np.zeros(self.n, np.float64)   # simulated seconds left
        self.ep_sev = np.ones(self.n, np.float32)

    def step(self, sim_s, dt_s=1.0):
        """Return V, I, P (float32), status, label (uint8) for all panels at sim_s."""
        h = (sim_s / 3600.0) % 24.0
        G = clear_sky(sim_s) * cloud_factor(self.group, sim_s)
        G = G * (1.0 + 0.003 * self.rng.standard_normal(self.n))
        G = np.maximum(G, 0.0)
        t_amb = 30.0 + 8.0 * np.sin(np.pi * (h - 9.0) / 12.0)
        t_mod = t_amb + 25.0 * G / 800.0

        day = G > 5.0
        p = P_STC * G / 1000.0 * (1.0 + GAMMA_P * (t_mod - 25.0)) * self.mismatch
        v = np.where(day, V_MP * (1.0 + BETA_V * (t_mod - 25.0))
                     * (1.0 + 0.05 * np.log(np.clip(G, 5.0, None) / 1000.0)), 0.0)
        i = np.divide(p, v, out=np.zeros_like(p), where=v > 0)
        v = v * (1.0 + 0.002 * self.rng.standard_normal(self.n))
        i = i * (1.0 + 0.002 * self.rng.standard_normal(self.n))

        # --- start new anomaly episodes ---
        idle = self.ep_left <= 0
        start = idle & (self.rng.random(self.n) < self.anomaly_rate)
        k = int(start.sum())
        if k:
            types = self.rng.choice([SHADING, OPEN_CIRCUIT, DEGRADED, SENSOR_SPIKE],
                                    size=k, p=[0.4, 0.2, 0.2, 0.2]).astype(np.uint8)
            lo = np.array([_DURATION_S[t][0] for t in types])
            hi = np.array([_DURATION_S[t][1] for t in types])
            self.ep_type[start] = types
            self.ep_left[start] = self.rng.uniform(lo, hi + 1e-9)
            self.ep_sev[start] = self.rng.uniform(0.4, 0.7, size=k).astype(np.float32)

        active = self.ep_left > 0
        label = np.where(active, self.ep_type, NORMAL).astype(np.uint8)

        # --- apply anomaly effects ---
        m = label == SHADING
        i[m] *= self.ep_sev[m]
        m = label == OPEN_CIRCUIT
        i[m] = 0.0
        v[m] = np.where(day[m], V_OC, 0.0)
        m = label == DEGRADED
        i[m] *= 0.85
        m = label == SENSOR_SPIKE
        v_meas = v.copy()
        v_meas[m] *= 1.5                      # only the reading is wrong
        p = v * i                             # true power

        status = np.full(self.n, STATUS_OK, np.uint8)
        status[(label == OPEN_CIRCUIT) & day] = STATUS_FAULT

        # --- advance episode clocks ---
        self.ep_left[active] -= dt_s
        ended = active & (self.ep_left <= 0)
        self.ep_type[ended] = NORMAL

        return (v_meas.astype(np.float32), i.astype(np.float32), p.astype(np.float32),
                status, label)
