#!/usr/bin/env python3
"""把一组 run.py 的终态 JSON 收成一张表：臂 / 种子 / 回放比 / 三域 bpc / bpc_mem / 写入。"""
import json, glob, os, sys

rows = []
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out*", "*.json"))):
    try:
        d = json.load(open(f))
    except Exception:
        continue
    st = d.get("stages", [])
    if not st:
        continue
    last = st[-1]["row"]
    b = [r["bpc"] for r in last]
    bm = [r.get("bpc_mem") for r in last]
    cfg = d.get("cfg", {})
    rows.append(dict(
        run=os.path.basename(os.path.dirname(f)),
        arm=d.get("arm"),
        seed=d.get("seed"),
        replay=cfg.get("replay"),
        bpc=b,
        bmem=bm,
        written=(st[-1].get("written") or 0),
        evicted=(st[-1].get("evicted") or 0),
        gate=[g.get("rejected") for g in d.get("gate", [])],
    ))

def f(v):
    return "  -  " if v is None else f"{v:.3f}"

print(f"{'run':22s} {'arm':4s} {'seed':9s} {'rf':>4s}  {'bpc(3域)':22s} {'bpc_mem(3域)':24s} {'w':>5s} {'ev':>4s}")
for r in rows:
    bpc = " ".join(f"{x:.3f}" for x in r["bpc"])
    bm = " ".join(f(x) for x in r["bmem"])
    print(f"{r['run']:22s} {str(r['arm']):4s} {str(r['seed']):9s} {str(r['replay']):>4s}  {bpc:22s} {bm:24s} {r['written']:5d} {r['evicted']:4d}")

# 同一臂+回放比跨种子的均值/极差
print("\n按 (arm, replay) 归并：")
groups = {}
for r in rows:
    if r["arm"] == "A1":
        continue
    groups.setdefault((r["arm"], r["replay"]), []).append(r)
for k, v in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), kv[0][1] or 0)):
    if len(v) < 2:
        continue
    for i, dom in enumerate(["py_twisted", "c_headers", "py_numpy"]):
        xs = [r["bpc"][i] for r in v]
        print(f"  {k[0]} rf={k[1]} {dom:11s} mean={sum(xs)/len(xs):.3f} min={min(xs):.3f} max={max(xs):.3f} n={len(xs)}")
