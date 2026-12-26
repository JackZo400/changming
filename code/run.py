"""CM-2 mini 机制消融：A1 冻结 / A2 槽位+更新无闸门 / A3 加合并闸门。

照 CM-2 v2 §3.4.1（θ 对偶控制）、§5.3（3% 候选准入）、§6.5（三臂）、§6.6（机制消融定位）。
"""
import argparse
import copy
import glob
import hashlib
import json
import math
import os
import time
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
            json.dump(report, tmp, indent=1, ensure_ascii=False, allow_nan=False)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _softmax(z):
    z = z - z.max(axis=2, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=2, keepdims=True)


class SlotMem:
    """§3.4.1：θ 对偶控制 + 超预算显式退化（记 rejected_by_budget）+ 按写入时间淘汰"""

    def __init__(self, S, H, rho, total_budget, theta0=3.0, alpha=0.08, beta=0.04):
        self.S, self.H = S, H
        self.total_budget = int(total_budget)
        self.HB = np.zeros((S, H), np.float32)
        self.y = np.zeros(S, np.int64)
        self.n = 0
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

        返回候选数（超过 θ 的条数，截断前）——§3.4.1 的 w_t 指这个，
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
            self.stat["written"] += 1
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
    idx = rng.integers(0, len(x) - T, size=B)
    xs = np.stack([x[i : i + T] for i in idx])
    ys = np.stack([x[i + 1 : i + T + 1] for i in idx])
    return xs, ys


def steps_per_epoch(train_bytes, batch_size, window=T_DOM):
    return max(1, train_bytes // (batch_size * window))


def replay_counts(batch_size, fraction, domains, step):
    """Distribute odd remainders by rotation without changing the batch size."""
    if not domains or fraction == 0:
        return []
    total = max(1, round(batch_size * fraction))
    if not 0 <= fraction < 1 or total >= batch_size:
        raise ValueError("回放比例必须为新域留出样本")
    each, extra = divmod(total, domains)
    return [each + int((i - step) % domains < extra) for i in range(domains)]


def train(p, x, mem, cfg, rng, replay=None):
    """replay: 旧域训练字节列表；按 cfg['replay'] 比例混进每个 batch（CM-2 §5.3 等量回放）"""
    B, T, lr, epochs = cfg["B"], T_DOM, cfg["lr"], cfg["epochs"]
    rf = cfg.get("replay", 0.5) if replay else 0.0
    replay = replay or []
    keys = list(p)
    m = {k: np.zeros_like(p[k]) for k in keys}
    v = {k: np.zeros_like(p[k]) for k in keys}
    step = 0
    nper = steps_per_epoch(len(x), B, T)
    for ep in range(epochs):
        for _ in range(nper):
            counts = replay_counts(B, rf, len(replay), step)
            xs, ys = _batch(x, B - sum(counts), T, rng)
            if counts:
                batches = [(xs, ys)] + [
                    _batch(old, count, T, rng) for old, count in zip(replay, counts) if count
                ]
                xs = np.concatenate([pair[0] for pair in batches])
                ys = np.concatenate([pair[1] for pair in batches])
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


def assess_gate(before, after, baseline, new_domain, cfg):
    """Compare the candidate with both the snapshot and each domain's first committed score."""
    if not all(math.isfinite(x) and x > 0 for x in before.values()) or not all(
            math.isfinite(x) and x >= 0 for x in after.values()):
        return {"rejected": True, "reason": "invalid_bpc"}
    old = [name for name in before if name != new_domain]
    relative = {name: (after[name] - before[name]) / before[name] for name in old}
    cumulative = [(after[name] - baseline[name]) / baseline[name] for name in old]
    gain = (before[new_domain] - after[new_domain]) / before[new_domain]
    worst, cum_worst = max(relative.values()), max(cumulative)
    # Never use rounded display values to decide a boundary case.
    rejected = gain <= 0 or any(
        after[key] > before[key] * (1 + cfg["gate_worst"])
        or after[key] > baseline[key] * (1 + cfg["gate_cum"])
        for key in old
    )
    return {"per_domain": [{"domain": key, "before": before[key], "after": after[key],
                            "rel": relative[key], "baseline": baseline[key]} for key in old],
            "mean_rel": sum(relative.values()) / len(old), "worst_rel": worst,
            "cum_worst": cum_worst, "new_gain": gain, "rejected": bool(rejected)}


def memory_stats(mem):
    if mem is None:
        return dict(theta=None, written=0, budget_rejected=0, frozen_rejected=0, evicted=0, slots=0)
    return dict(mem.stat, slots=mem.n, theta=round(mem.theta, 3))


def parameter_scores(params, validation):
    return {name: float(eval_bpc(params, x)[0]) for name, x in validation}


def evaluate(params, mem, validation):
    row = []
    for name, x in validation:
        bpc, mixed = eval_bpc(params, x, mem)
        has_slots = mem is not None and mem.n > 0
        if not math.isfinite(bpc) or (has_slots and not math.isfinite(mixed)):
            raise ValueError(f"{name} 评测值无效")
        row.append(dict(domain=name, bpc=float(bpc), bpc_mem=float(mixed) if has_slots else None))
    return row


def gated_update(params, mem, rng, train_data, replay, validation, baseline, cfg):
    """Only a passing attempt replaces the caller's snapshot, including its RNG."""
    current = validation[-1][0]
    before = parameter_scores(params, validation)
    attempts = []
    for scale in (1.0, 0.5):
        trial = {key: value.copy() for key, value in params.items()}
        trial_mem, trial_rng = copy.deepcopy(mem), copy.deepcopy(rng)
        options = dict(cfg, lr=cfg["lr"] * scale)
        train(trial, train_data, trial_mem, options, trial_rng, replay)
        after = parameter_scores(trial, validation)
        result = assess_gate(before, after, baseline, current, cfg)
        attempts.append(dict(result, lr=options["lr"], memory=memory_stats(trial_mem)))
        if not result["rejected"]:
            params, mem, rng = trial, trial_mem, trial_rng
            break
    action = "rollback" if result["rejected"] else ("accept_retry" if len(attempts) > 1 else "accept")
    gate = dict(result, stage=current, retry=len(attempts) > 1, action=action, attempts=attempts)
    print(f"    GATE {current} attempts={len(attempts)} -> {action}", flush=True)
    return params, mem, rng, gate


def sample_info(x):
    return {"bytes": len(x), "sha256": hashlib.sha256(x.astype(np.uint8).tobytes()).hexdigest()}


def run_arm(name, doms, cfg, seed, holdout=()):
    cfg = {"d": 32, "H": 128, "gate_worst": 0.10, "gate_cum": 0.15,
           "replay": 0.5, "freeze": 0.0, "anchor_lam": 0.0, **cfg}
    if name in ("A1", "A2p"):
        cfg["replay"] = 0.0
    if name == "A4" and not cfg["anchor_lam"] > 0:
        raise ValueError("A4 需要正的 --anchor-lam")
    rng = np.random.default_rng(seed)
    p = init_params(256, cfg["d"], cfg["H"], seed=seed)
    budget = int(cfg["rho"] * len(doms[0][1]) * cfg["epochs"])
    mem = None if name == "A1" else SlotMem(cfg["S"], cfg["H"], cfg["rho"], budget)
    ckdir = Path(cfg["out"]) / name
    ckdir.mkdir(parents=True, exist_ok=True)
    settings = {key: value for key, value in cfg.items() if key not in ("out", "anchor_ref")}
    log = {"arm": name, "seed": seed, "protocol": 2, "cfg": settings,
           "domains": [{"name": dn, "train": sample_info(tr), "validation": sample_info(va)}
                       for dn, tr, va in doms],
           "stages": [], "gate": [], "matrix": []}
    replay, baseline = [], {}
    for di, (dname, xtr, _) in enumerate(doms):
        started = time.monotonic()
        scope = len(doms) if name == "A1" else di + 1
        validation = [(dn, va) for dn, _, va in doms[:scope]]
        print(f"  [{name}] stage {di+1}/{len(doms)} = {dname} train={len(xtr)}", flush=True)
        options = dict(cfg)
        if cfg["anchor_lam"] > 0 and di > 0:
            options["anchor_ref"] = {k: v.copy() for k, v in p.items()}

        committed = True
        if name == "A3" and di > 0:
            p, mem, rng, gate = gated_update(p, mem, rng, xtr, replay, validation, baseline, options)
            log["gate"].append(gate)
            committed = not gate["rejected"]
        elif di == 0 or name != "A1":
            train(p, xtr, mem, options, rng, replay)

        row = evaluate(p, mem, validation)
        # A rejected domain remains a validation target, never a replay source.
        baseline[dname] = row[di]["bpc"]
        rec = {"stage": dname, "row": row, "replay_sources": len(replay), **memory_stats(mem)}
        if committed and name != "A1":
            if cfg["replay"] > 0:
                replay.append(xtr)
            if di < len(doms) - 1 and cfg["freeze"] > 0:
                rec["frozen_added"] = mem.freeze_old(cfg["freeze"])
        rec["sec"] = round(time.monotonic() - started, 3)
        log["matrix"].append(row)
        log["stages"].append(rec)
        np.savez(ckdir / f"params_s{di}.npz", **p)
        if mem:
            np.savez(ckdir / f"mem_s{di}.npz", H=mem.HB[:mem.n], y=mem.y[:mem.n],
                     frozen=mem.frozen[:mem.n], age=mem.age[:mem.n])
            np.save(ckdir / "theta.npy", np.array(mem.theta_trace))
        save_report(ckdir / "log.json", log)
    if holdout:
        log["holdout"] = evaluate(p, mem, holdout)
        log["holdout_inputs"] = {dn: sample_info(data) for dn, data in holdout}
        save_report(ckdir / "log.json", log)
    return log


DOMAINS = [("py_twisted", "/usr/lib/python3/dist-packages/twisted", "*.py"),
           ("c_headers", "/usr/include", "*.h"),
           ("py_numpy", "/usr/lib/python3/dist-packages/numpy", "*.py")]


def validation_bytes(size):
    return max(T_DOM * 8, min(16000, int(size * 0.1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--arm", default="A1,A2,A3", help="A1 冻结，A2p 无回放，A2 回放，A3 闸门，A4 锚定")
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
    ap.add_argument("--holdout-bytes", type=int, default=0,
                    help="额外保留每域末尾的字节，仅在全部阶段完成后评测")
    ap.add_argument("--check-data", action="store_true", help="只检查语料，不训练、不写文件")
    for name, default_root, _ in DOMAINS:
        ap.add_argument("--" + name.replace("_", "-") + "-root", default=default_root)
    a = ap.parse_args()
    arms = [arm.strip() for arm in a.arm.split(",")]
    if any(not arm.isidentifier() for arm in arms) or len(set(arms)) != len(arms):
        ap.error("--arm 需要互不重复的实验名称，如 A1,A2,A2p,A3")
    if "A4" in arms and a.anchor_lam <= 0:
        ap.error("A4 需要正的 --anchor-lam")
    if min(a.hidden, a.dim, a.epochs, a.bytes) <= 0 or a.seed < 0:
        ap.error("模型维度、轮数和字节数必须为正，种子不能为负")
    if a.holdout_bytes and a.holdout_bytes < T_DOM + 1:
        ap.error("--holdout-bytes 需为 0 或至少 65")
    if not 0 <= a.freeze <= 1 or not all(math.isfinite(x) and x >= 0
                                       for x in (a.gate_worst, a.gate_cum, a.anchor_lam)):
        ap.error("冻结比例须在 [0, 1] 内，阈值和锚定强度须为非负有限数")
    nb = 20_000 if a.quick else a.bytes
    cfg = dict(B=16 if a.quick else 64, epochs=(2 if a.quick else a.epochs),
               lr=3e-3, S=2500, rho=1e-4, out=a.out, bytes=nb,
               H=a.hidden, d=a.dim, replay=a.replay,
               gate_worst=a.gate_worst, gate_cum=a.gate_cum, freeze=a.freeze, anchor_lam=a.anchor_lam)
    if not 0 <= a.replay <= 1 or round(cfg["B"] * a.replay) >= cfg["B"]:
        ap.error("--replay 必须在 [0, 1) 内且至少留一个新域样本")
    doms, holdout = [], []
    for name, _, suf in DOMAINS:
        root = getattr(a, name + "_root")
        x = load_domain(root, nb + a.holdout_bytes, suf)
        if a.holdout_bytes:
            if len(x) != nb + a.holdout_bytes:
                ap.error(f"{name} 字节数不足以同时提供指定语料和封存集")
            holdout.append((name, x[nb:]))
            x = x[:nb]
        nv = validation_bytes(len(x))
        tr, va = x[:-nv], x[-nv:]
        if len(tr) < T_DOM + 1:
            option = "--" + name.replace("_", "-") + "-root"
            ap.error(f"{name} 语料不足：{root} ({suf}) 读到 {len(x)} 字节，"
                     f"至少需要 {nv + T_DOM + 1} 字节。检查 {option} 和 --bytes")
        doms.append((name, tr, va))
        print(f"domain {name}: {len(x)} bytes train={len(tr)} val={len(va)}", flush=True)
    if a.check_data:
        return
    os.makedirs(a.out, exist_ok=True)
    for arm in arms:
        # 多臂对比时，锚定强度仅作用于 A4，避免改变其他对照组。
        options = dict(cfg, anchor_lam=0.0) if "A4" in arms and arm != "A4" else cfg
        log = run_arm(arm, doms, options, seed=a.seed, holdout=holdout)
        save_report(os.path.join(cfg["out"], f"{arm}.json"), log)


if __name__ == "__main__":
    main()
