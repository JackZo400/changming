"""Recompute the printed CM-2 v3.2 tables from their explicit JSON references."""
import argparse
from decimal import Decimal
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ["py_twisted", "c_headers", "py_numpy"]


class Tables(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables = []
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables.append([])
        elif tag == "tr":
            self.tables[-1].append([])
        elif tag in ("th", "td"):
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in ("th", "td"):
            self.tables[-1][-1].append("".join(self.cell).strip())
            self.cell = None


def report(results, ref):
    if not re.fullmatch(r"out\w*_A\d+p?", ref):
        raise ValueError(f"无法识别的表格引用 {ref}")
    directory, arm = ref.rsplit("_", 1)
    data = json.loads((results / directory / (arm + ".json")).read_text(encoding="utf-8"),
                      parse_float=Decimal)
    row = data["stages"][-1]["row"]
    if data["arm"] != arm or [x["domain"] for x in row] != DOMAINS:
        raise ValueError(f"{ref} 的实验臂或域顺序不符")
    return data


def cells(table, metric, results):
    for index, row in enumerate(table[1:]):
        if row[-1] == "—":
            if row[1:-1] != ["—"] * 3:
                raise ValueError("未运行的行含数值")
            continue
        runs = [report(results, ref) for ref in row[-1].split("、")]
        if len({run["seed"] for run in runs}) != len(runs):
            raise ValueError(f"{row[0]} 含重复种子")
        if metric == "counts":
            stage = runs[0]["stages"][index]
            if stage["stage"] != row[1]:
                raise ValueError(f"{row[1]} 的阶段顺序不符")
            keys = ["written", "budget_rejected", "evicted", "slots"][:len(row) - 3]
            for key, printed in zip(keys, row[2:-1]):
                yield row[1], key, int(printed), stage[key], 0
        else:
            for i, domain in enumerate(DOMAINS):
                values = [run["stages"][-1]["row"][i][metric] for run in runs]
                printed = row[i + 1]
                if printed.startswith("不存在"):
                    if any(x is not None for x in values):
                        raise ValueError(f"{row[0]} 意外出现了槽位读数")
                    continue
                yield row[0], domain, Decimal(printed), mean(values), Decimal("0.0005")


def replay_summary(table, results):
    """Use only the two replay settings and no-replay control cited in table 1."""
    differences = []
    for row in table[1:]:
        if not row[0].startswith(("A2′ 回放", "A2 回放")):
            continue
        runs = [report(results, ref) for ref in row[-1].split("、")]
        changes = []
        for data in runs:
            stages = data["stages"]
            final = stages[-1]["row"]
            changes.append([final[i]["bpc"] - stages[i]["row"][i]["bpc"] for i in range(2)])
            differences.extend(item["bpc_mem"] - item["bpc"] for item in final)
        print(row[0], "旧域终态减首次学习后的 bpc",
              *(f"{mean(column):+.4f}" for column in zip(*changes)))
    if not differences:
        raise ValueError("未找到回放对照")
    print(f"固定混合后 bpc 增大 {sum(d > 0 for d in differences)}/{len(differences)}，"
          f"均差 {mean(differences):+.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, default=ROOT / "layout" / "paper.html")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--strict", action="store_true", help="数值不一致时返回非零退出码")
    args = parser.parse_args()
    html = Tables()
    html.feed(args.paper.read_text(encoding="utf-8"))
    tables = [t for t in html.tables if t and t[0][-1] == "结果文件"]
    metrics = ["bpc", "bpc_mem", "counts", "counts", "bpc"]
    if len(tables) != len(metrics):
        parser.error("预期 v3.2 的五张结果表")
    failed = 0
    for number, (table, metric) in enumerate(zip(tables, metrics), 1):
        total = errors = 0
        for label, key, printed, actual, tolerance in cells(table, metric, args.results):
            total += 1
            if abs(printed - actual) > tolerance:
                errors += 1
                print(f"  {label} {key}: 稿件 {printed}, 归档 {actual}")
        print(f"表 {number} ({metric}) 匹配 {total - errors}/{total}")
        failed += errors
    replay_summary(tables[0], args.results)
    return int(args.strict and failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
