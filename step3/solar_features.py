"""
Per-panel features for the learned anomaly model, written once for numpy and
cupy (pass xp). The SAME function is used offline (training data) and online
(live subscriber), so the model sees identical inputs in both places.

Input: a window of the last W ticks, array (W, 3, n): rows V, I, P.
n must be a multiple of panels_per_group (panels of one group are contiguous).
"""
import math

W = 10
FEATURES = ["r_v", "r_i", "r_p",            # latest reading / group median
            "m_v", "m_i", "m_p",            # mean of those ratios over the window
            "sd_v", "sd_i",                 # relative std of raw V, I over the window
            "stuck", "missing",             # share of repeated / missing readings
            "g_p",                          # group median power / 400 W (irradiance proxy)
            "tod_s", "tod_c"]               # time of day
N_FEATURES = len(FEATURES)
DAY_W = 20.0                                # daylight if group median power > 20 W


def features(xp, win, ppg, tod_s):
    Wn, _, n = win.shape
    g = n // ppg
    w = win.reshape(Wn, 3, g, ppg)
    med = xp.nanmedian(w, axis=3, keepdims=True)                 # (W,3,g,1)
    ratio = (w / xp.maximum(med, 1e-3)).reshape(Wn, 3, n)
    latest = ratio[-1]                                           # (3,n)
    mean_r = xp.nanmean(ratio, axis=0)
    mu = xp.nanmean(win[:, :2], axis=0)
    sd = xp.nanstd(win[:, :2], axis=0) / xp.maximum(xp.abs(mu), 1e-3)
    same = (win[1:, 0] == win[:-1, 0]) & (win[1:, 1] == win[:-1, 1])
    stuck = same.mean(axis=0)
    missing = xp.isnan(win[:, 0]).mean(axis=0)
    gp = xp.repeat(med[-1, 2, :, 0], ppg) / 400.0
    a = 2 * math.pi * tod_s / 86400.0
    X = xp.stack([latest[0], latest[1], latest[2],
                  mean_r[0], mean_r[1], mean_r[2],
                  sd[0], sd[1], stuck, missing, gp,
                  xp.full(n, math.sin(a)), xp.full(n, math.cos(a))], axis=1)
    X[:, 6:10] = xp.where(xp.isnan(X[:, 6:10]), 0.0, X[:, 6:10])  # no data -> no spread
    X = xp.where(xp.isnan(X), xp.asarray(1.0, X.dtype), X)       # missing ratio -> neutral
    daylight = gp * 400.0 > DAY_W
    return X.astype(xp.float32), daylight


def rule_baseline(X):
    """Step-2 rule detector on the same inputs: low power or abnormal voltage."""
    r_v, r_p = X[:, 0], X[:, 2]
    return (r_p < 0.90) | (abs(r_v - 1.0) > 0.20)


class LiveFeatures:
    """
    Incremental version of features() for the live loop: each tick, push the
    new V, I, P (length n) and get the same 13 features as features() would
    give for the last W ticks, without recomputing old group medians.
    Ring buffers live on the device of xp (GPU with cupy).
    """

    def __init__(self, xp, n, ppg):
        self.xp, self.n, self.ppg, self.g = xp, n, ppg, n // ppg
        self.raw = xp.full((W, 3, n), xp.nan, xp.float32)      # V, I, P
        self.ratio = xp.full((W, 3, n), xp.nan, xp.float32)    # V, I, P / group median
        self.same = xp.zeros((W - 1, n), xp.float32)           # V and I unchanged vs previous tick
        self.k = 0                                             # ticks pushed so far
        self.gmed_p = xp.zeros(self.g, xp.float32)

    def push(self, v, i, p):
        xp, s = self.xp, self.k % W
        prev = self.raw[(self.k - 1) % W]
        cur = xp.stack([v, i, p])
        med = xp.nanmedian(cur.reshape(3, self.g, self.ppg), axis=2, keepdims=True)
        self.raw[s] = cur
        self.ratio[s] = (cur.reshape(3, self.g, self.ppg) / xp.maximum(med, 1e-3)).reshape(3, self.n)
        if self.k > 0:
            self.same[(self.k - 1) % (W - 1)] = (cur[0] == prev[0]) & (cur[1] == prev[1])
        self.gmed_p = med[2, :, 0]
        self.k += 1

    def compute(self, tod_s):
        xp, s = self.xp, (self.k - 1) % W
        latest = self.ratio[s]
        mean_r = xp.nanmean(self.ratio, axis=0)
        mu = xp.nanmean(self.raw[:, :2], axis=0)
        sd = xp.nanstd(self.raw[:, :2], axis=0) / xp.maximum(xp.abs(mu), 1e-3)
        stuck = self.same.mean(axis=0)
        missing = xp.isnan(self.raw[:, 0]).mean(axis=0)
        gp = xp.repeat(self.gmed_p, self.ppg) / 400.0
        a = 2 * math.pi * tod_s / 86400.0
        X = xp.stack([latest[0], latest[1], latest[2], mean_r[0], mean_r[1], mean_r[2],
                      sd[0], sd[1], stuck, missing, gp,
                      xp.full(self.n, math.sin(a), xp.float32),
                      xp.full(self.n, math.cos(a), xp.float32)], axis=1)
        X[:, 6:10] = xp.where(xp.isnan(X[:, 6:10]), 0.0, X[:, 6:10])
        X = xp.where(xp.isnan(X), xp.asarray(1.0, X.dtype), X)
        return X.astype(xp.float32), gp * 400.0 > DAY_W

    @property
    def ready(self):
        return self.k >= W
