"""
Step 3 farm simulator (v2): stochastic weather + realistic, harder faults.

Same interface as solar_sim.FarmSim (step(sim_s, dt) -> V, I, P, status, label)
so the publisher can use either.

Weather (all deterministic given seed + day, so every process agrees):
  * day type: clear / partly cloudy / overcast (random per day)
  * moving clouds: sum of K sinusoids per day, shifted in time by a lag that
    grows with panel index -> cloud edges sweep across the farm and across
    panels inside a group (this creates real false-alarm risk for a simple
    peer-comparison detector)

Faults (label codes; durations in simulated seconds):
  1 SHADING        current x 0.3-0.8                 2-20 min
  2 OPEN_CIRCUIT   I = 0, V -> V_oc                  1-30 min
  3 BYPASS_DIODE   one of 3 substrings shorted:
                   V x 2/3, I normal                 1-6 h
  4 SOILING        current x (1 - 5..15 %)           6-48 h   (subtle)
  5 DEGRADATION    V and I x (1 - 3..8 %)            12-96 h  (subtle)
  6 STUCK_SENSOR   readings frozen at onset value    1-15 min
  7 NOISY_SENSOR   +1.5-4 % random noise on V and I  5-60 min
  8 DROPOUT        readings missing (NaN)            5 s-2 min
"""
import numpy as np

P_STC, V_MP, V_OC = 400.0, 37.0, 45.0
GAMMA_P, BETA_V = -0.004, -0.003

(NORMAL, SHADING, OPEN_CIRCUIT, BYPASS_DIODE, SOILING, DEGRADATION,
 STUCK_SENSOR, NOISY_SENSOR, DROPOUT) = range(9)
LABEL_NAMES = ["normal", "shading", "open_circuit", "bypass_diode", "soiling",
               "degradation", "stuck_sensor", "noisy_sensor", "dropout"]
N_CLASSES = len(LABEL_NAMES)
STATUS_OK, STATUS_WARNING, STATUS_FAULT = 0, 1, 2

FAULT_TYPES = np.array([SHADING, OPEN_CIRCUIT, BYPASS_DIODE, SOILING, DEGRADATION,
                        STUCK_SENSOR, NOISY_SENSOR, DROPOUT])
FAULT_P = np.array([0.20, 0.10, 0.10, 0.15, 0.15, 0.10, 0.10, 0.10])
DUR_S = {SHADING: (120, 1200), OPEN_CIRCUIT: (60, 1800), BYPASS_DIODE: (3600, 21600),
         SOILING: (21600, 172800), DEGRADATION: (43200, 345600),
         STUCK_SENSOR: (60, 900), NOISY_SENSOR: (300, 3600), DROPOUT: (5, 120)}
K_CLOUD = 4
MEAS_NOISE = 0.003


def clear_sky(tod_s):
    """Clear-sky irradiance (W/m2) for time of day in seconds (scalar or array)."""
    h = np.asarray(tod_s, dtype=np.float64) / 3600.0
    return 1000.0 * np.clip(np.sin(np.pi * (h - 6.0) / 12.0), 0.0, None) ** 1.2


_DAY_CACHE = {}


def day_params(seed, day):
    key = (seed, int(day))
    if key not in _DAY_CACHE:
        r = np.random.default_rng([seed, 7, int(day)])
        kind = r.choice(3, p=[0.5, 0.3, 0.2])          # clear / partly / overcast
        k = [0.97, 0.80, 0.35][kind] * r.uniform(0.95, 1.02)
        depth = [0.06, 0.55, 0.20][kind]
        _DAY_CACHE[key] = dict(
            kind=int(kind), k=k, depth=depth,
            f=r.uniform(1 / 3600, 1 / 240, K_CLOUD),
            ph=r.uniform(0, 2 * np.pi, K_CLOUD),
            a=r.uniform(0.5, 1.0, K_CLOUD),
            lag=r.uniform(0.01, 0.08))                 # cloud lag (s) per panel index:
                                                       # an edge takes 2.5-20 s to cross a group
    return _DAY_CACHE[key]


def irradiance(sim_s, panel_idx, seed):
    """Plane-of-array irradiance for each panel at absolute simulated time sim_s."""
    day, tod = divmod(float(sim_s), 86400.0)
    cs = clear_sky(tod)
    if cs <= 0:
        return np.zeros(panel_idx.size)
    d = day_params(seed, day)
    t = sim_s - panel_idx * d["lag"]
    s = np.zeros(panel_idx.size)
    for j in range(K_CLOUD):
        s += d["a"][j] * np.sin(2 * np.pi * d["f"][j] * t + d["ph"][j])
    shadow = 0.5 + 0.5 * np.tanh(6.0 * s / d["a"].sum())
    return cs * np.clip(d["k"] - d["depth"] * shadow, 0.02, None)


class FarmSim2:
    def __init__(self, panel_idx, panels_per_group, seed=0, anomaly_rate=2e-5,
                 initial_fault_frac=0.0):
        self.idx = np.asarray(panel_idx, dtype=np.int64)
        self.n = self.idx.size
        self.seed = seed
        self.rng = np.random.default_rng([seed, int(self.idx[0]) if self.n else 0, 11])
        self.mismatch = 1.0 + 0.02 * self.rng.standard_normal(self.n)      # current/power
        self.v_mismatch = 1.0 + 0.015 * self.rng.standard_normal(self.n)   # voltage
        self.anomaly_rate = anomaly_rate               # episode starts per panel per sim second
        self.ep_type = np.zeros(self.n, np.uint8)
        self.ep_left = np.zeros(self.n)
        self.sev = np.ones(self.n)
        self.frozen = np.full((3, self.n), np.nan)
        self._new_stuck = np.zeros(self.n, bool)
        if initial_fault_frac > 0:
            self.force_faults(initial_fault_frac)

    def _start(self, mask, mid_episode=False):
        k = int(mask.sum())
        if not k:
            return
        types = self.rng.choice(FAULT_TYPES, size=k, p=FAULT_P).astype(np.uint8)
        lo = np.array([DUR_S[t][0] for t in types], float)
        hi = np.array([DUR_S[t][1] for t in types], float)
        dur = self.rng.uniform(lo, hi)
        if mid_episode:                                # already running for a while
            dur *= self.rng.uniform(0.2, 1.0, k)
        sev = np.ones(k)
        sev[types == SHADING] = self.rng.uniform(0.3, 0.8, (types == SHADING).sum())
        sev[types == SOILING] = 1 - self.rng.uniform(0.05, 0.15, (types == SOILING).sum())
        sev[types == DEGRADATION] = 1 - self.rng.uniform(0.03, 0.08, (types == DEGRADATION).sum())
        sev[types == NOISY_SENSOR] = self.rng.uniform(0.015, 0.04, (types == NOISY_SENSOR).sum())
        self.ep_type[mask] = types
        self.ep_left[mask] = dur
        self.sev[mask] = sev
        self._new_stuck[mask] = types == STUCK_SENSOR

    def force_faults(self, frac):
        """Put a fraction of panels into a fault episode immediately (for training data)."""
        self._start(self.rng.random(self.n) < frac, mid_episode=True)

    def step(self, sim_s, dt_s=1.0):
        tod = float(sim_s) % 86400.0
        G = irradiance(sim_s, self.idx, self.seed)
        h = tod / 3600.0
        t_amb = 30.0 + 8.0 * np.sin(np.pi * (h - 9.0) / 12.0)
        t_mod = t_amb + 25.0 * G / 800.0
        day = G > 5.0
        p = P_STC * G / 1000.0 * (1.0 + GAMMA_P * (t_mod - 25.0)) * self.mismatch
        v = np.where(day, V_MP * (1.0 + BETA_V * (t_mod - 25.0))
                     * (1.0 + 0.05 * np.log(np.clip(G, 5.0, None) / 1000.0)) * self.v_mismatch, 0.0)
        i = np.divide(p, v, out=np.zeros_like(p), where=v > 0)

        # new episodes
        idle = self.ep_left <= 0
        self._start(idle & (self.rng.random(self.n) < self.anomaly_rate * dt_s))
        lab = np.where(self.ep_left > 0, self.ep_type, NORMAL).astype(np.uint8)

        # physical faults (change the true electrical values)
        m = lab == SHADING;      i[m] *= self.sev[m]
        m = lab == OPEN_CIRCUIT; i[m] = 0.0; v[m] = np.where(day[m], V_OC, 0.0)
        m = lab == BYPASS_DIODE; v[m] *= 2.0 / 3.0
        m = lab == SOILING;      i[m] *= self.sev[m]
        m = lab == DEGRADATION;  v[m] *= self.sev[m]; i[m] *= self.sev[m]

        # sensor readings
        vm = v * (1.0 + MEAS_NOISE * self.rng.standard_normal(self.n))
        im = i * (1.0 + MEAS_NOISE * self.rng.standard_normal(self.n))
        m = lab == NOISY_SENSOR
        vm[m] *= 1.0 + self.sev[m] * self.rng.standard_normal(m.sum())
        im[m] *= 1.0 + self.sev[m] * self.rng.standard_normal(m.sum())
        pm = vm * im
        ns = self._new_stuck & (lab == STUCK_SENSOR)
        self.frozen[0, ns], self.frozen[1, ns], self.frozen[2, ns] = vm[ns], im[ns], pm[ns]
        self._new_stuck[ns] = False
        m = lab == STUCK_SENSOR
        vm[m], im[m], pm[m] = self.frozen[0, m], self.frozen[1, m], self.frozen[2, m]
        m = lab == DROPOUT
        vm[m] = im[m] = pm[m] = np.nan

        status = np.full(self.n, STATUS_OK, np.uint8)
        status[(lab == OPEN_CIRCUIT) & day] = STATUS_FAULT

        act = self.ep_left > 0
        self.ep_left[act] -= dt_s
        self.ep_type[act & (self.ep_left <= 0)] = NORMAL
        return (vm.astype(np.float32), im.astype(np.float32), pm.astype(np.float32),
                status, lab)
