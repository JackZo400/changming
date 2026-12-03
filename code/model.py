"""CM-2 mini: Elman RNN 主干，纯 numpy，手写 BPTT。

参数划分照 CM-2 §5.1：能力参数 = 全部（本实验没有价值/边界参数通道）。
"""
import numpy as np

DTYPE = np.float32


def init_params(V, d, H, seed=0, dtype=DTYPE):
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((H, H)))
    p = {
        "E": (rng.standard_normal((V, d)) * 0.1).astype(dtype),
        "Wx": (rng.standard_normal((d, H)) / np.sqrt(d)).astype(dtype),
        "Wh": (q * np.sign(np.diag(r))).astype(dtype),
        "bh": np.zeros(H, dtype),
        "Wo": (rng.standard_normal((H, V)) / np.sqrt(H)).astype(dtype),
        "bo": np.zeros(V, dtype),
    }
    return p


def forward(p, x, h0=None):
    """x: (B,T) int64 -> logits (B,T,V), hs (B,T,H), ex (B,T,d)"""
    B, T = x.shape
    H = p["Wh"].shape[0]
    dt = p["Wh"].dtype
    ex = p["E"][x]
    hs = np.empty((B, T, H), dt)
    h = np.zeros((B, H), dt) if h0 is None else h0
    Wx, Wh, bh = p["Wx"], p["Wh"], p["bh"]
    for t in range(T):
        h = np.tanh(ex[:, t, :] @ Wx + h @ Wh + bh)
        hs[:, t, :] = h
    logits = (hs.reshape(B * T, H) @ p["Wo"] + p["bo"]).reshape(B, T, -1)
    return logits, hs, ex


def ce_loss(logits, y):
    """logits (B,T,V), y (B,T) int64 -> mean CE in nats, dlogits"""
    B, T, V = logits.shape
    z = logits.reshape(B * T, V)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    s = e.sum(axis=1, keepdims=True)
    prob = e / s
    yy = y.reshape(B * T)
    n = yy.shape[0]
    ll = -np.log(prob[np.arange(n), yy] + 1e-12)
    loss = ll.mean()
    d = prob
    d[np.arange(n), yy] -= 1.0
    d /= n
    return float(loss), d.reshape(B, T, V)


def backward(p, x, y, hs, ex, dlogits, h0=None):
    B, T = x.shape
    H = p["Wh"].shape[0]
    g = {k: np.zeros_like(v) for k, v in p.items()}
    flat_h = hs.reshape(B * T, H)
    dl = dlogits.reshape(B * T, -1)
    g["Wo"] = flat_h.T @ dl
    g["bo"] = dl.sum(axis=0)
    dh_all = (dl @ p["Wo"].T).reshape(B, T, H)
    dh_next = np.zeros((B, H), p["Wh"].dtype)
    Wh_T = p["Wh"].T
    Wx = p["Wx"]
    for t in range(T - 1, -1, -1):
        dpre = (dh_all[:, t, :] + dh_next) * (1.0 - hs[:, t, :] ** 2)
        g["Wx"] += ex[:, t, :].T @ dpre
        hprev = hs[:, t - 1, :] if t > 0 else (np.zeros((B, H), p["Wh"].dtype) if h0 is None else h0)
        g["Wh"] += hprev.T @ dpre
        g["bh"] += dpre.sum(axis=0)
        np.add.at(g["E"], x[:, t], dpre @ Wx.T)
        dh_next = dpre @ Wh_T
    return g


def grad_check(V=7, d=4, H=5, B=2, T=3, seed=1, eps=1e-5):
    """有限差分：对每个参数抽查若干分量。用 float64。"""
    rng = np.random.default_rng(seed)
    p = init_params(V, d, H, seed=seed, dtype=np.float64)
    x = rng.integers(0, V, size=(B, T))
    y = rng.integers(0, V, size=(B, T))

    def loss_of(pp):
        lg, _, _ = forward(pp, x)
        return ce_loss(lg, y)[0]

    lg, hs, ex = forward(p, x)
    _, dlogits = ce_loss(lg, y)
    g = backward(p, x, y, hs, ex, dlogits)

    report = []
    for k in p:
        flat = p[k].ravel()
        idx = rng.choice(flat.size, size=min(6, flat.size), replace=False)
        worst = 0.0
        for i in idx:
            old = flat[i]
            flat[i] = old + eps
            lp = loss_of(p)
            flat[i] = old - eps
            lm = loss_of(p)
            flat[i] = old
            num = (lp - lm) / (2 * eps)
            ana = g[k].ravel()[i]
            den = max(1e-8, abs(num) + abs(ana))
            rel = abs(num - ana) / den
            worst = max(worst, rel)
        report.append((k, worst))
    return report


if __name__ == "__main__":
    for k, rel in grad_check():
        print(f"{k:4s} worst_rel_err={rel:.3e}  {'OK' if rel < 1e-4 else 'FAIL'}")
