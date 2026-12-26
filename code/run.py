"""CM-2 mini 机制消融：A1 冻结 / A2 槽位+更新无闸门 / A3 加合并闸门。

照 CM-2 v2 §3.4.1（θ 对偶控制）、§5.3（3% 候选准入）、§6.5（三臂）、§6.6（机制消融定位）。
"""
import argparse, copy, glob, json, os, time
import tempfile
from pathlib import Path

import numpy as np
from model import init_params, forward, ce_loss, backward

T_DOM = 64


def load_domain(root, nbytes, suffix="*.py"):
    files = sorted(glob.glob(os.path.join(root, "**", suffix), recursive=True))
    buf = bytearray()
    for f in files:
        try:
            with open(f, "rb") as source:
                buf += source.read(nbytes - len(buf))
        except OSError:
            continue
        buf += b"\n"
        if len(buf) >= nbytes:
            break
    return np.frombuffer(bytes(buf[:nbytes]), dtype=np.uint8).astype(np.int64)


def save_report(path, report):
    """Replace a report only once its complete JSON is on disk."""
    path = Path(path)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    try:
        with tmp:
            json.dump(report, tmp, indent=1, ensure_ascii=False)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _softmax(z):
    z = z - z.max(axis=2, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=2, keepdims=True)


class SlotMem:
    """§3.4.1：θ 对偶控制 + 超预算显式退化（记 rejected_by_budget）+ LRU 淘汰"""

    def __init__(self, S, H, rho, total_budget, theta0=3.0, alpha=0.08, beta=0.04):
        self.S, self.H = S, H
        self.total_budget = int(total_budget)
        self.HB = np.zeros((S, H), np.float32)
        self.y = np.zeros(S, np.int64)
        self.n = 0
        self.ptr = 0
        self.rho, self.theta = rho, theta0
        self.alpha, self.beta = alpha, beta
        self.tmin, self.tmax = 0.05, 20.0
        self.age = np.zeros(S, np.int64)
        self.cnt = 0
        self.frozen = np.zeros(S, bool)
        self.stat = dict(written=0, budget_rejected=0, evicted=0, frozen_rejected=0)
        self.theta_trace = []

    def write(self, hs_flat, ce_flat, y_flat):
        """hs_flat (N,H), ce_flat (N,) nats, y_flat (N,)

        返回答**候选数**（超过 θ 的条数，截断前）——§3.4.1 的 w_t 指这个，
        否则 cap 一卡死 w 永远 ≤ 预算、θ 单调降到下界。
        """
        N = len(ce_flat)
        mask = ce_flat > self.theta
        cand = int(mask.sum())
        if cand == 0:
            return 0
        left = self.total_budget - self.stat["written"]
        if left <= 0:                       # 总预算耗尽：剩下的全记 rejected_by_budget
            self.stat["budget_rejected"] += cand
            return cand
        cap = min(max(1, int(round(self.rho * N))), left)
        if cand > cap:
            idx = np.flatnonzero(mask)
            sel = idx[np.argsort(-ce_flat[idx])[:cap]]
            self.stat["budget_rejected"] += cand - cap
        else:
            sel = np.flatnonzero(mask)
        for i in sel:
            if self.n < self.S:
                j = self.n
                self.n += 1
            else:
                free = np.flatnonzero(~self.frozen)
                if len(free) == 0:          # 全冻结：写不进去，记 frozen_rejected
                    self.stat["frozen_rejected"] += 1
                    continue
                j = int(free[np.argmin(self.age[free])])
                self.stat["evicted"] += 1
            self.HB[j] = hs_flat[i]
            self.y[j] = y_flat[i]
            self.cnt += 1
            self.age[j] = self.cnt
        self.stat["written"] += len(sel)
        return cand

    def freeze_old(self, frac):
        """冻结一部分已占槽位（最旧的优先），后续阶段只能写剩下的池子"""
        if frac <= 0:
            return 0
        occ = np.flatnonzero(~self.frozen & (self.age > 0))
        k = int(len(occ) * frac)
        if k <= 0:
            return 0
        pick = occ[np.argsort(self.age[occ])[:k]]
        self.frozen[pick] = True
        return k

    def tick(self, w_batch, n_batch):
        if w_batch > self.rho * n_batch:
            self.theta += self.alpha
        else:
            self.theta -= self.beta
        self.theta = float(np.clip(self.theta, self.tmin, self.tmax))
        self.theta_trace.append(self.theta)


def _batch(x, B, T, rng):
    idx = rng.integers(0, len(x) - T - 1, size=B)
    xs = np.stack([x[i : i + T] for i in idx])
    ys = np.stack([x[i + 1 : i + T + 1] for i in idx])
    return xs, ys


def train(p, x, mem, cfg, rng, replay=None):
    """replay: 旧域训练字节列表；按 cfg['replay'] 比例混进每个 batch（CM-2 §5.3 等量回放）"""
    B, T, lr, epochs = cfg["B"], T_DOM, cfg["lr"], cfg["epochs"]
    rf = cfg.get("replay", 0.5) if replay else 0.0
    kpre = len(replay) if replay else 1
    nb_old = 0 if rf <= 0 else max(kpre, int(round(B * rf)))
    nb_new = B - nb_old
    keys = list(p)
    m = {k: np.zeros_like(p[k]) for k in keys}
    v = {k: np.zeros_like(p[k]) for k in keys}
    step = 0
    nper = max(1, len(x) // (B * T))
    for ep in range(epochs):
        for _ in range(nper):
            xs, ys = _batch(x, nb_new, T, rng)
            if nb_old > 0 and replay:
                k = len(replay)
                per = max(1, nb_old // k)
                xo_l, yo_l = [], []
                for rp in replay:
                    a1, a2 = _batch(rp, per, T, rng)
                    xo_l.append(a1); yo_l.append(a2)
                xs = np.concatenate([xs] + xo_l, axis=0)
                ys = np.concatenate([ys] + yo_l, axis=0)
            logits, hs, ex = forward(p, xs)
            loss, dlogits = ce_loss(logits, ys)
            g = backward(p, xs, ys, hs, ex, dlogits)
            lam = cfg.get("anchor_lam", 0.0)
            if lam > 0 and cfg.get("anchor_ref") is not None:
                ref = cfg["anchor_ref"]
                for k in keys:
                    g[k] = g[k] + 2.0 * lam * (p[k] - ref[k])
            step += 1
            b1, b2, eps = 0.9, 0.999, 1e-8
            for k in keys:
                m[k] = b1 * m[k] + (1 - b1) * g[k]
                v[k] = b2 * v[k] + (1 - b2) * g[k] ** 2
                mh = m[k] / (1 - b1 ** step)
                vh = v[k] / (1 - b2 ** step)
                p[k] -= lr * mh / (np.sqrt(vh) + eps)
            if mem is not None:
                prob = _softmax(logits)
                ce_tok = -np.log(np.take_along_axis(prob, ys[..., None], axis=2)[..., 0] + 1e-12)
                w = mem.write(hs.reshape(-1, hs.shape[-1]), ce_tok.ravel(), ys.ravel())
                mem.tick(w, B * T)
        print(f"    ep {ep+1}/{epochs} loss={loss:.4f} bpc={loss/np.log(2):.4f} "
              f"theta={(mem.theta if mem else 0):.3f} w={(mem.stat['written'] if mem else 0)}",
              flush=True)
    return step


def eval_bpc(p, x, mem=None, T=T_DOM, bs=64, lam=0.35, k=8):
    nseg = (len(x) - 1) // T
    if nseg <= 0:
        return float("nan"), float("nan")
    xs = np.stack([x[i * T : i * T + T] for i in range(nseg)])
    ys = np.stack([x[i * T + 1 : i * T + T + 1] for i in range(nseg)])
    tot, tot_m, cnt = 0.0, 0.0, 0
    use_mem = mem is not None and mem.n > 0
    if use_mem:
        M = mem.HB[: mem.n]
        Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-8)
        yM = mem.y[: mem.n]
        kk = min(k, mem.n)
    for i in range(0, nseg, bs):
        xb = xs[i : i + bs]
        yb = ys[i : i + bs]
        logits, hs, _ = forward(p, xb)
        prob = _softmax(logits)
        ce = -np.log(np.take_along_axis(prob, yb[..., None], axis=2)[..., 0] + 1e-12)
        tot += ce.sum()
        cnt += ce.size
        if use_mem:
            hf = hs.reshape(-1, hs.shape[-1])
            hn = hf / (np.linalg.norm(hf, axis=1, keepdims=True) + 1e-8)
            sim = hn @ Mn.T
            top = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
            rows = np.arange(len(hf))[:, None]
            s = np.exp((sim[rows, top] - sim[rows, top].max(axis=1, keepdims=True)) / 0.1)
            s = s / s.sum(axis=1, keepdims=True)
            pm = prob.reshape(-1, prob.shape[-1])
            pk = np.zeros_like(pm)
            for j in range(kk):
                pk[np.arange(len(pm)), yM[top[:, j]]] += s[:, j]
            mix = (1 - lam) * pm + lam * pk + 1e-12
            cem = -np.log(mix[np.arange(yb.size), yb.ravel()] + 1e-12)
            tot_m += cem.sum()
    return tot / cnt / np.log(2), (tot_m / cnt / np.log(2)) if use_mem else float("nan")


def run_arm(name, doms, cfg, seed):
    rng = np.random.default_rng(seed)
    V, d, H = 256, cfg.get("d", 32), cfg.get("H", 128)
    p = init_params(V, d, H, seed=seed)
    mem = None if name == "A1" else SlotMem(cfg["S"], H, cfg["rho"],
                                            int(cfg["rho"] * len(doms[0][1]) * cfg["epochs"]))
    ckdir = os.path.join(cfg["out"], name)
    os.makedirs(ckdir, exist_ok=True)
    log = {"arm": name, "seed": seed,
           "cfg": {"B": cfg["B"], "epochs": cfg["epochs"], "lr": cfg["lr"], "S": cfg["S"], "rho": cfg["rho"], "replay": cfg.get("replay", 0.0)},
           "stages": [], "gate": []}
    matrix = []
    replay = []
    base = {}
    for di, (dname, xtr, xval) in enumerate(doms):
        snap = {k: v.copy() for k, v in p.items()}
        msnap = copy.deepcopy(mem) if mem else None
        t0 = time.time()
        print(f"  [{name}] stage {di+1}/{len(doms)} = {dname} train={len(xtr)} val={len(xval)}"
              f"{' replay=%ddom' % len(replay) if replay and name != 'A1' else ''}", flush=True)
        cfg["anchor_ref"] = snap if (cfg.get("anchor_lam", 0.0) > 0 and di > 0) else None
        if not (name == "A1" and di > 0):
            train(p, xtr, mem, cfg, rng, replay if (replay and name != "A1") else None)
        replay.append(xtr)
        dt = time.time() - t0
        scope = len(doms) if name == "A1" else di + 1
        row = []
        for dj in range(scope):
            dn2, _, xv2 = doms[dj]
            b, bm = eval_bpc(p, xv2, mem)
            row.append({"domain": dn2, "bpc": round(b, 4), "bpc_mem": (round(bm, 4) if bm == bm else None)})
        rec = {"stage": dname, "sec": round(dt, 1), "row": row,
               "theta": (round(mem.theta, 3) if mem else None),
               "written": (mem.stat["written"] if mem else 0),
               "budget_rejected": (mem.stat["budget_rejected"] if mem else 0),
               "evicted": (mem.stat["evicted"] if mem else 0),
               "slots": (mem.n if mem else 0)}
        if name == "A3" and di > 0:
            def gate_check(pp):
                deg = []
                for dj in range(di):
                    dn2, _, xv2 = doms[dj]
                    before = eval_bpc(snap, xv2)[0]
                    after = eval_bpc(pp, xv2)[0]
                    deg.append({"domain": dn2, "before": round(before, 4), "after": round(after, 4),
                                "rel": round((after - before) / before, 4)})
                mean_rel = float(np.mean([x["rel"] for x in deg]))
                worst = float(max(x["rel"] for x in deg))
                cum = []
                for dj in range(di):
                    b0 = base.get(doms[dj][0])
                    if b0:
                        cum.append((deg[dj]["after"] - b0) / b0)
                cum_worst = float(max(cum)) if cum else 0.0
                nb_new = eval_bpc(snap, xval)[0]
                na_new = eval_bpc(pp, xval)[0]
                gain = float((nb_new - na_new) / nb_new)
                rej = bool(worst > cfg.get("gate_worst", 0.10) or cum_worst > cfg.get("gate_cum", 0.15) or gain <= 0.0)
                return {"per_domain": deg, "mean_rel": round(mean_rel, 4),
                        "worst_rel": round(worst, 4), "cum_worst": round(cum_worst, 4),
                        "new_gain": round(gain, 4), "rejected": rej}

            def cur_row(pp):
                out = []
                for dn2, _, xv2 in doms[: di + 1]:
                    b, bm = eval_bpc(pp, xv2, mem)
                    out.append({"domain": dn2, "bpc": round(b, 4), "bpc_mem": (round(bm, 4) if bm == bm else None)})
                return out

            gate = gate_check(p)
            print(f"    GATE worst={gate['worst_rel']:+.3f} cum={gate['cum_worst']:+.3f} gain={gate['new_gain']:+.3f}"
                  f" -> {'reject, retry lr/2' if gate['rejected'] else 'accept'}", flush=True)
            if gate["rejected"]:
                p = {k: v.copy() for k, v in snap.items()}
                if mem:
                    mem = copy.deepcopy(msnap)
                cfg2 = dict(cfg); cfg2["lr"] = cfg["lr"] * 0.5
                train(p, xtr, mem, cfg2, rng, replay if (replay and name != "A1") else None)
                g2 = gate_check(p); g2["retry"] = True
                print(f"    GATE retry worst={g2['worst_rel']:+.3f} cum={g2['cum_worst']:+.3f} gain={g2['new_gain']:+.3f}"
                      f" -> {'rollback' if g2['rejected'] else 'accept_retry'}", flush=True)
                if g2["rejected"]:
                    p = snap
                    if mem:
                        mem = copy.deepcopy(msnap)
                    g2["action"] = "rollback"
                    row = cur_row(p)
                else:
                    g2["action"] = "accept_retry"
                    row = cur_row(p)
                    for dj in range(di + 1):
                        base[doms[dj][0]] = row[dj]["bpc"]
                gate = g2
            else:
                gate["action"] = "accept"
                for dj in range(di + 1):
                    base[doms[dj][0]] = row[dj]["bpc"]
            rec["row"] = row
            log["gate"].append({"stage": dname, **gate})
        if name != "A3" or di == 0 or gate.get("action") == "accept":
            for dj in range(len(row)):
                base.setdefault(row[dj]["domain"], row[dj]["bpc"])
        if mem and di < len(doms) - 1 and cfg.get("freeze", 0.0) > 0:
            kfz = mem.freeze_old(cfg["freeze"])
            rec["frozen_added"] = kfz
        matrix.append(row)
        rec["row"] = row
        log["stages"].append(rec)
        np.savez(os.path.join(ckdir, f"params_s{di}.npz"), **p)
        if mem:
            np.savez(os.path.join(ckdir, f"mem_s{di}.npz"), H=mem.HB[: mem.n], y=mem.y[: mem.n])
            np.save(os.path.join(ckdir, "theta.npy"), np.array(mem.theta_trace))
        save_report(os.path.join(ckdir, "log.json"), log)
    log["matrix"] = matrix
    save_report(os.path.join(ckdir, "log.json"), log)
    return log


DOMAINS = [("py_twisted", "/usr/lib/python3/dist-packages/twisted", "*.py"),
           ("c_headers", "/usr/include", "*.h"),
           ("py_numpy", "/usr/lib/python3/dist-packages/numpy", "*.py")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--arm", default="A1,A2,A3")
    ap.add_argument("--out", default="out")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--hidden", type=int, default=384)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--replay", type=float, default=0.5)
    ap.add_argument("--gate-worst", type=float, default=0.10)
    ap.add_argument("--gate-cum", type=float, default=0.15)
    ap.add_argument("--bytes", type=int, default=1000000)
    ap.add_argument("--freeze", type=float, default=0.0)
    ap.add_argument("--anchor-lam", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--check-data", action="store_true", help="只检查语料，不训练、不写文件")
    for name, default_root, _ in DOMAINS:
        ap.add_argument("--" + name.replace("_", "-") + "-root", default=default_root)
    a = ap.parse_args()
    arms = [arm.strip() for arm in a.arm.split(",")]
    if any(not arm.isidentifier() for arm in arms) or len(set(arms)) != len(arms):
        ap.error("--arm 需要互不重复的实验名称，如 A1,A2,A2p,A3")
    if min(a.hidden, a.dim, a.epochs, a.bytes) <= 0 or a.seed < 0:
        ap.error("模型维度、轮数和字节数必须为正，种子不能为负")
    nb = 20_000 if a.quick else a.bytes
    cfg = dict(B=16 if a.quick else 64, epochs=(2 if a.quick else a.epochs),
               lr=3e-3, S=2500, rho=1e-4, out=a.out, bytes=nb,
               H=a.hidden, d=a.dim, replay=a.replay,
               gate_worst=a.gate_worst, gate_cum=a.gate_cum, freeze=a.freeze, anchor_lam=a.anchor_lam)
    if not 0 <= a.replay <= 1 or round(cfg["B"] * a.replay) >= cfg["B"]:
        ap.error("--replay 必须在 [0, 1) 内且至少留一个新域样本")
    doms = []
    for name, _, suf in DOMAINS:
        root = getattr(a, name + "_root")
        x = load_domain(root, nb, suf)
        nv = max(T_DOM * 8, min(16000, int(len(x) * 0.1)))
        tr, va = x[:-nv], x[-nv:]
        if len(tr) < T_DOM + 2:
            option = "--" + name.replace("_", "-") + "-root"
            ap.error(f"{name} 语料不足：{root} ({suf}) 读到 {len(x)} 字节，"
                     f"至少需要 {nv + T_DOM + 2} 字节。检查 {option} 和 --bytes")
        doms.append((name, tr, va))
        print(f"domain {name}: {len(x)} bytes train={len(tr)} val={len(va)}", flush=True)
    if a.check_data:
        return
    os.makedirs(a.out, exist_ok=True)
    for arm in arms:
        log = run_arm(arm, doms, cfg, seed=a.seed)
        save_report(os.path.join(cfg["out"], f"{arm}.json"), log)


if __name__ == "__main__":
    main()
