#!/usr/bin/env python3
"""
stats_dataset.py -- Stage1 修正数据集统计

口径说明
--------
一条 jsonl 记录 = 一个"对话"(conversation)，内部含 N 轮(round)。
  * "多轮对话" 指 N >= 2 的对话
  * "总轮次" 指所有对话的 N 之和，即真实训练样本数(若按轮展开)

用法:
  python scripts/stats_dataset.py
  python scripts/stats_dataset.py --data_root Stage1_data_v2/data_r3_v2
  python scripts/stats_dataset.py --data_root ... --json   # 机器可读
"""

import argparse
import collections
import json
import os
import sys


def load_jsonl(path):
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"[warn] {path}:{lineno} 解析失败: {e}", file=sys.stderr)
    return out


def pct(n, d):
    return f"{100.0 * n / d:.1f}%" if d else "-"


def summarize(name, records):
    """单个 split 的统计"""
    n_conv = len(records)
    round_counts = [len(r.get("rounds", [])) for r in records]
    n_rounds = sum(round_counts)

    dist = collections.Counter(round_counts)

    ops = collections.Counter()
    styles = collections.Counter()
    diffs = collections.Counter()
    srcs = collections.Counter()
    for r in records:
        for rd in r.get("rounds", []):
            if rd.get("instr_op"):
                ops[rd["instr_op"]] += 1
            if rd.get("style"):
                styles[rd["style"]] += 1
            if rd.get("difficulty"):
                diffs[rd["difficulty"]] += 1
            if rd.get("instruction_source"):
                srcs[rd["instruction_source"]] += 1

    images = {r["image"] for r in records if r.get("image")}
    concepts = {r.get("concept") for r in records if r.get("concept")}

    ious = [rd["iou_in_gt"] for r in records for rd in r.get("rounds", [])
            if rd.get("iou_in_gt") is not None]

    # 单轮 / 多轮各自的算子构成
    op_by_len = {}
    for label, pred in (("single", lambda n: n == 1), ("multi", lambda n: n >= 2)):
        c = collections.Counter(rd.get("instr_op") for r in records
                                if pred(len(r.get("rounds", [])))
                                for rd in r.get("rounds", []))
        op_by_len[label] = dict(c.most_common(8))

    return {
        "name": name,
        "n_conv": n_conv,
        "n_rounds": n_rounds,
        "avg_rounds": (n_rounds / n_conv) if n_conv else 0.0,
        "dist": dict(sorted(dist.items())),
        "ops": dict(ops.most_common()),
        "op_by_len": op_by_len,
        "styles": dict(styles.most_common()),
        "diffs": dict(diffs.most_common()),
        "srcs": dict(srcs.most_common()),
        "n_images": len(images),
        "n_concepts": len(concepts),
        "iou_mean": (sum(ious) / len(ious)) if ious else None,
        "iou_min": min(ious) if ious else None,
        "iou_max": max(ious) if ious else None,
    }


def print_split(s):
    n_conv, n_rounds = s["n_conv"], s["n_rounds"]
    print(f"\n{'=' * 62}")
    print(f"  {s['name']}")
    print("=" * 62)
    print(f"  对话条数        : {n_conv:,}")
    print(f"  总轮次          : {n_rounds:,}")
    print(f"  平均轮数        : {s['avg_rounds']:.2f}")
    print(f"  唯一图片        : {s['n_images']:,}")
    print(f"  唯一概念        : {s['n_concepts']:,}")

    print(f"\n  -- 轮数分布 --")
    for k, v in s["dist"].items():
        bar = "#" * max(1, int(40 * v / n_conv)) if n_conv else ""
        print(f"    {k} 轮: {v:>6,} 条 ({pct(v, n_conv):>6})  {bar}")

    multi = sum(v for k, v in s["dist"].items() if k >= 2)
    print(f"\n  -- 多轮对话（>=2 轮）--")
    print(f"    {multi:,} / {n_conv:,} 条  占 {pct(multi, n_conv)}")

    # 单轮 / 多轮各自的算子构成，用来判断两类样本是否同质
    for label, key in (("单轮对话", "single"), ("多轮对话", "multi")):
        c = s.get("op_by_len", {}).get(key) or {}
        if not c:
            continue
        top = ", ".join(f"{k}:{v}" for k, v in c.items())
        print(f"    {label}的算子构成: {top}")

    print(f"\n  -- 每轮算子分布 --")
    for k, v in s["ops"].items():
        print(f"    {k:<10}: {v:>6,} ({pct(v, n_rounds)})")

    print(f"\n  -- 指令风格 --")
    for k, v in s["styles"].items():
        print(f"    {k:<10}: {v:>6,} ({pct(v, n_rounds)})")

    print(f"\n  -- 指令难度 --")
    for k, v in s["diffs"].items():
        print(f"    {k:<10}: {v:>6,} ({pct(v, n_rounds)})")

    print(f"\n  -- 指令来源 --")
    for k, v in s["srcs"].items():
        print(f"    {k:<10}: {v:>6,} ({pct(v, n_rounds)})")

    if s["iou_mean"] is not None:
        print(f"\n  -- 输入 mask 与 GT 的 IoU --")
        print(f"    mean {s['iou_mean']:.4f}   min {s['iou_min']:.4f}   max {s['iou_max']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="Stage1_data_v2/data_r3_v2",
                    help="含 train/val/test.jsonl 的目录")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--json", action="store_true", help="只输出 JSON")
    args = ap.parse_args()

    all_stats = []
    for name in [s.strip() for s in args.splits.split(",") if s.strip()]:
        path = os.path.join(args.data_root, f"{name}.jsonl")
        if not os.path.exists(path):
            print(f"[skip] 找不到 {path}", file=sys.stderr)
            continue
        all_stats.append(summarize(name, load_jsonl(path)))

    if not all_stats:
        print("[error] 没有任何 split 被读取", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(all_stats, ensure_ascii=False, indent=2))
        return 0

    for s in all_stats:
        print_split(s)

    # 合计
    print(f"\n{'=' * 62}")
    print("  合计")
    print("=" * 62)
    tot_conv = sum(s["n_conv"] for s in all_stats)
    tot_rounds = sum(s["n_rounds"] for s in all_stats)
    tot_multi = sum(v for s in all_stats for k, v in s["dist"].items() if k >= 2)
    print(f"  对话条数        : {tot_conv:,}")
    print(f"  总轮次          : {tot_rounds:,}")
    print(f"  平均轮数        : {tot_rounds / tot_conv:.2f}")
    print(f"  多轮对话(>=2)   : {tot_multi:,} 条  占 {pct(tot_multi, tot_conv)}")
    print(f"  单轮对话(=1)    : {tot_conv - tot_multi:,} 条")
    print()

    merged_dist = collections.Counter()
    for s in all_stats:
        for k, v in s["dist"].items():
            merged_dist[k] += v
    print("  -- 轮数分布（全量）--")
    for k in sorted(merged_dist):
        v = merged_dist[k]
        print(f"    {k} 轮: {v:>6,} 条 ({pct(v, tot_conv):>6})")
    print()


if __name__ == "__main__":
    sys.exit(main())
