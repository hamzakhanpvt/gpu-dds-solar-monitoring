"""
Per-tick analytics, written once for both CPU (numpy) and GPU (cupy): pass xp.

Peer-comparison anomaly detector: panels in one group see nearly the same
sunlight, so each panel is compared with its group's median.
  code 2  open circuit : power < 5 % of group median
  code 1  shading      : power < 75 % of group median
  code 3  degraded     : power 75-90 % of group median
  code 4  sensor spike : voltage deviates > 20 % from group median
Only evaluated in daylight (group median power > 20 W).

Input buffer layout (float32, shape (5, n_pad)), rows:
  0 voltage, 1 current, 2 power, 3 status, 4 label   (NaN = missing panel)
"""
ROW_V, ROW_I, ROW_P, ROW_STATUS, ROW_LABEL = range(5)
N_ROWS = 5


def detect(xp, buf, panels_per_group):
    v = buf[ROW_V].reshape(-1, panels_per_group)
    p = buf[ROW_P].reshape(-1, panels_per_group)
    med_p = xp.nanmedian(p, axis=1, keepdims=True)
    med_v = xp.nanmedian(v, axis=1, keepdims=True)
    day = med_p > 20.0
    ratio = p / xp.maximum(med_p, 1e-3)
    vdev = xp.abs(v / xp.maximum(med_v, 1e-3) - 1.0)

    code = xp.zeros(p.shape, dtype=xp.uint8)
    code = xp.where(day & (ratio < 0.90), xp.uint8(3), code)
    code = xp.where(day & (ratio < 0.75), xp.uint8(1), code)
    code = xp.where(day & (ratio < 0.05), xp.uint8(2), code)
    code = xp.where(day & (vdev > 0.20), xp.uint8(4), code)
    code = xp.where(xp.isnan(p), xp.uint8(0), code)

    group_kw = xp.nansum(p, axis=1) / 1000.0
    daylight = xp.broadcast_to(day, p.shape)
    return code.ravel(), group_kw, daylight.ravel()


def score(xp, code, label, daylight):
    """Binary detection counts vs ground truth, daylight panels only."""
    pred = (code > 0) & daylight
    true = (label > 0) & daylight
    tp = int((pred & true).sum())
    fp = int((pred & ~true).sum())
    fn = int((~pred & true).sum())
    return tp, fp, fn
