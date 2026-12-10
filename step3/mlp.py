"""
Minimal multilayer perceptron for numpy (CPU) and cupy (GPU): pass xp.
Trained offline with AdamW; for inference only forward() is needed, so the
live subscriber needs no deep-learning framework.

task="clf": softmax cross-entropy (optional class weights)
task="reg": mean squared error (optional per-output mask)
"""
import numpy as np


class MLP:
    def __init__(self, sizes, task, seed=0):
        self.sizes, self.task, self.seed = list(sizes), task, seed
        r = np.random.default_rng(seed)
        self.W = [r.standard_normal((a, b)).astype(np.float32) * np.float32(np.sqrt(2.0 / a))
                  for a, b in zip(sizes[:-1], sizes[1:])]
        self.W[-1] *= np.float32(0.01)      # start with near-zero outputs (residual-friendly)
        self.b = [np.zeros(b, np.float32) for b in sizes[1:]]
        self.mu = np.zeros(sizes[0], np.float32)
        self.sd = np.ones(sizes[0], np.float32)
        self.xp = np

    # ---------- device ----------
    def to(self, xp):
        self.W = [xp.asarray(w) for w in self.W]
        self.b = [xp.asarray(b) for b in self.b]
        self.mu, self.sd = xp.asarray(self.mu), xp.asarray(self.sd)
        self.xp = xp
        return self

    # ---------- inference ----------
    def forward(self, X, keep=False):
        h = (X - self.mu) / self.sd
        hs, zs = [h], []
        for k, (w, b) in enumerate(zip(self.W, self.b)):
            z = h @ w + b
            zs.append(z)
            h = z if k == len(self.W) - 1 else self.xp.maximum(z, 0)
            hs.append(h)
        return (h, hs, zs) if keep else h

    def predict_proba(self, X):
        z = self.forward(X)
        z = z - z.max(axis=1, keepdims=True)
        e = self.xp.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X, batch=262144):
        xp = self.xp
        out = []
        for s in range(0, X.shape[0], batch):
            z = self.forward(X[s:s + batch])
            out.append(z.argmax(axis=1) if self.task == "clf" else z)
        return xp.concatenate(out) if out else xp.zeros(0)

    # ---------- training ----------
    def fit(self, X, Y, epochs=20, batch=2048, lr=2e-3, wd=1e-4, class_w=None, mask=None,
            Xval=None, Yval=None, mval=None, log=print):
        xp = self.xp
        self.mu = X.mean(axis=0).astype(xp.float32)
        self.sd = (X.std(axis=0) + 1e-6).astype(xp.float32)
        params = self.W + self.b
        m1 = [xp.zeros_like(p) for p in params]
        m2 = [xp.zeros_like(p) for p in params]
        b1, b2, t = 0.9, 0.999, 0
        n = X.shape[0]
        rs = np.random.default_rng(getattr(self, "seed", 0) + 1)   # seed 0 -> same order as before
        best, best_state = np.inf, None
        for ep in range(epochs):
            perm = xp.asarray(rs.permutation(n))
            lr_ep = lr * 0.5 * (1 + np.cos(np.pi * ep / epochs))      # cosine schedule
            tot = 0.0
            for s in range(0, n, batch):
                idx = perm[s:s + batch]
                xb, yb = X[idx], Y[idx]
                out, hs, zs = self.forward(xb, keep=True)
                if self.task == "clf":
                    z = out - out.max(axis=1, keepdims=True)
                    p = xp.exp(z); p /= p.sum(axis=1, keepdims=True)
                    wts = class_w[yb] if class_w is not None else xp.ones(len(yb), xp.float32)
                    loss = -(wts * xp.log(p[xp.arange(len(yb)), yb] + 1e-9)).sum() / wts.sum()
                    p[xp.arange(len(yb)), yb] -= 1.0
                    dz = p * (wts / wts.sum())[:, None]
                else:
                    mb = mask[idx] if mask is not None else xp.ones_like(yb)
                    diff = (out - yb) * mb
                    den = xp.maximum(mb.sum(), 1.0)
                    loss = (diff ** 2).sum() / den
                    dz = 2.0 * diff / den
                tot += float(loss) * len(yb)
                grads_W, grads_b = [None] * len(self.W), [None] * len(self.W)
                for k in range(len(self.W) - 1, -1, -1):
                    grads_W[k] = hs[k].T @ dz
                    grads_b[k] = dz.sum(axis=0)
                    if k:
                        dz = (dz @ self.W[k].T) * (zs[k - 1] > 0)
                t += 1
                for j, (prm, g) in enumerate(zip(params, grads_W + grads_b)):
                    m1[j] = b1 * m1[j] + (1 - b1) * g
                    m2[j] = b2 * m2[j] + (1 - b2) * g * g
                    mh = m1[j] / (1 - b1 ** t)
                    vh = m2[j] / (1 - b2 ** t)
                    if j < len(self.W):
                        prm *= (1 - lr_ep * wd)                       # decoupled weight decay
                    prm -= lr_ep * mh / (xp.sqrt(vh) + 1e-8)
            msg = f"  epoch {ep + 1:3d}/{epochs}  train loss {tot / n:.5f}"
            if Xval is not None:
                vl = self.loss(Xval, Yval, class_w, mval)
                msg += f"  val loss {vl:.5f}"
                if vl < best:
                    best = vl
                    best_state = ([w.copy() for w in self.W], [b.copy() for b in self.b])
            log(msg)
        if best_state is not None:                                      # keep best epoch
            for k in range(len(self.W)):
                self.W[k][...] = best_state[0][k]
                self.b[k][...] = best_state[1][k]
        return self

    def loss(self, X, Y, class_w=None, mask=None, batch=262144):
        xp = self.xp
        num = den = 0.0
        for s in range(0, X.shape[0], batch):
            out = self.forward(X[s:s + batch])
            y = Y[s:s + batch]
            if self.task == "clf":
                z = out - out.max(axis=1, keepdims=True)
                lp = z - xp.log(xp.exp(z).sum(axis=1, keepdims=True))
                w = class_w[y] if class_w is not None else xp.ones(len(y), xp.float32)
                num += float(-(w * lp[xp.arange(len(y)), y]).sum()); den += float(w.sum())
            else:
                m = mask[s:s + batch] if mask is not None else xp.ones_like(y)
                num += float((((out - y) * m) ** 2).sum()); den += float(m.sum())
        return num / max(den, 1.0)

    # ---------- save / load ----------
    def save(self, path):
        g = (lambda a: a.get()) if self.xp is not np else (lambda a: a)
        d = {"sizes": np.array(self.sizes), "task": np.array(self.task),
             "mu": g(self.mu), "sd": g(self.sd)}
        for k, (w, b) in enumerate(zip(self.W, self.b)):
            d[f"W{k}"], d[f"b{k}"] = g(w), g(b)
        np.savez(path, **d)

    @staticmethod
    def load(path, xp=np):
        d = np.load(path)
        m = MLP(d["sizes"].tolist(), str(d["task"]))
        m.W = [d[f"W{k}"] for k in range(len(m.sizes) - 1)]
        m.b = [d[f"b{k}"] for k in range(len(m.sizes) - 1)]
        m.mu, m.sd = d["mu"], d["sd"]
        return m.to(xp)
