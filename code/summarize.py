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
    # 旧档缺少阈值、数据指纹等字段，不能仅凭回放比例混合求均值。
    group = None
    if data.get("protocol") == 2 and data.get("domains"):
        group = json.dumps([data["arm"], data["cfg"], data["domains"], data.get("holdout_inputs")],
                           sort_keys=True)
    return dict(run=path.parent.name, arm=data["arm"], seed=int(data["seed"]), replay=replay,
                group=group,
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

    print("\n仅合并协议 2 中配置和语料一致的不同种子，历史表格请用 audit_tables.py 核对。")
    groups = {}
    for row in rows:
        if row["group"]:
            groups.setdefault(row["group"], []).append(row)
    for members in groups.values():
        if len(members) < 2:
            continue
        names = ", ".join(r["run"] for r in members)
        if len({r["seed"] for r in members}) != len(members):
            print(f"  {names} 含重复种子，跳过归并", file=sys.stderr)
            continue
        print(f"  {members[0]['arm']} {names}")
        for i, domain in enumerate(["py_twisted", "c_headers", "py_numpy"]):
            xs = [row["bpc"][i] for row in members]
            print(f"  {domain:11s} mean={sum(xs)/len(xs):.3f} min={min(xs):.3f} "
                  f"max={max(xs):.3f} n={len(xs)}")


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
