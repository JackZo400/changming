#!/usr/bin/env python3
"""汇总终态 JSON，忽略每个实验子目录中的重复 log.json。"""
import argparse
import json
import math
import sys
from pathlib import Path


def result_files(directory):
    if not directory.is_dir():
        raise ValueError(f"结果目录不存在：{directory}")
    return sorted({*directory.glob("out*/*.json"), *directory.glob("*.json")})


def read_result(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    final = data["stages"][-1]
    row = final["row"]
    bpc = [item["bpc"] for item in row]
    bmem = [item.get("bpc_mem") for item in row]
    replay = data.get("cfg", {}).get("replay")
    if len(row) != 3 or not all(math.isfinite(x) for x in bpc):
        raise ValueError("需要三个域的有效 bpc")
    if not all(x is None or math.isfinite(x) for x in [*bmem, replay]):
        raise ValueError("无效的 bpc_mem 或 replay")
    if not isinstance(data["arm"], str):
        raise ValueError("无效的 arm")
    return dict(run=path.parent.name, arm=data["arm"], seed=data["seed"], replay=replay,
                bpc=bpc, bmem=bmem, written=int(final.get("written") or 0),
                evicted=int(final.get("evicted") or 0))


def fmt(v):
    return "  -  " if v is None else f"{v:.3f}"


def print_table(rows):
    print(f"{'run':22s} {'arm':4s} {'seed':9s} {'rf':>4s}  {'bpc(3域)':22s} {'bpc_mem(3域)':24s} {'w':>5s} {'ev':>4s}")
    for r in rows:
        bpc = " ".join(f"{x:.3f}" for x in r["bpc"])
        bm = " ".join(fmt(x) for x in r["bmem"])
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", help="results 或单个输出目录")
    args = parser.parse_args()
    try:
        files = (result_files(args.directory) if args.directory else
                 sorted(Path(__file__).resolve().parent.glob("out*/*.json")))
    except ValueError as error:
        parser.error(str(error))
    rows = []
    failed = False
    for path in files:
        if path.name == "log.json":
            continue
        try:
            rows.append(read_result(path))
        except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError) as error:
            print(f"跳过 {path}: {error}", file=sys.stderr)
            failed = True
    if not rows:
        parser.error("未找到可汇总的实验结果")
    print_table(rows)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
