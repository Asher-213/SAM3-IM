#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
汇总 ~/SAM3-I/reports 下所有探针 JSON（含 reports/big/），输出一张可比表。

用法：
    ~/miniconda3/envs/SAM3-I/bin/python ~/SAM3-I/scripts/summarize_probes.py

列说明：
    effect   instruction_effect，逐像素概率平均绝对差，越大说明越受指令影响
    A_vs_GT  A 组（带修正指令）预测与真值的 IoU，衡量修正能力
    B_cfGT   B 组（指令为 keep it as is）预测与"保持"目标的 IoU
    B_GT     B 组预测与真值的 IoU
    ratio    B_cfGT / B_GT，归一化服从度：>=1.0 才说明它真的听了"别动"
             直接用 B_cfGT-B_GT 会有偏——模型整体预测 GT 越准，B_GT 越高，
             差值就越负，看起来像"更不听话"，实际是分割能力变强导致的。
    gtEq     gt_equals_maskin_ratio，数据先验；越高说明"什么都不做"越容易得分
    open     是否出现过输入不一致（应为 0）
"""

import glob
import json
import os
import re

ROOT = os.path.expanduser("~/SAM3-I/reports")


def epoch_of(name):
    m = re.search(r"_e(\d+)_n\d+", name) or re.search(r"checkpoint_(\d+)", name)
    if m:
        return int(m.group(1))
    if "before" in name:
        return 0
    if "after" in name:
        return -1
    return -2


def main():
    rows = []
    for path in glob.glob(os.path.join(ROOT, "**", "*.json"), recursive=True):
        try:
            with open(path) as f:
                d = json.load(f)
        except Exception:
            continue
        s6 = d.get("S6_counterfactual") or {}
        if "instruction_effect" not in s6:
            continue
        name = os.path.basename(path)
        cf = s6.get("iou_B_pred_vs_cfgt")
        gt = s6.get("iou_B_pred_vs_gt")
        ratio = (cf / gt) if (cf and gt) else float("nan")
        rows.append({
            "file": name,
            "split": str(d.get("split", "?")),
            "pairs": s6.get("pairs", 0),
            "ep": epoch_of(name),
            "effect": s6.get("instruction_effect"),
            "a": s6.get("iou_A_pred_vs_gt") or 0.0,
            "cf": cf or 0.0,
            "gt": gt or 0.0,
            "ratio": ratio,
            "eq": s6.get("gt_equals_maskin_ratio") or 0.0,
            "ident": s6.get("input_identical") or 0.0,
        })

    if not rows:
        print("没有找到任何含 S6_counterfactual 的报告")
        return

    rows.sort(key=lambda r: (r["pairs"], r["split"], r["ep"]))

    hdr = "%-26s %-5s %5s %9s %8s %7s %6s %7s %7s %9s" % (
        "file", "split", "pairs", "effect", "A_vs_GT", "B_cfGT", "B_GT", "ratio", "gtEq", "ident")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        flag = "  <== LISTEN" if (r["ratio"] == r["ratio"] and r["ratio"] >= 1.0) else ""
        print("%-26s %-5s %5d %9.6f %8.4f %7.4f %6.4f %7.3f %7.4f %9.4f%s" % (
            r["file"], r["split"], r["pairs"], r["effect"],
            r["a"], r["cf"], r["gt"], r["ratio"], r["eq"], r["ident"], flag))

    print()
    for n in sorted({r["pairs"] for r in rows}):
        sub = [r for r in rows if r["pairs"] == n]
        print("pairs=%-3d 共 %d 份，ratio 范围 %.3f ~ %.3f，effect 范围 %.6f ~ %.6f" % (
            n, len(sub),
            min(r["ratio"] for r in sub), max(r["ratio"] for r in sub),
            min(r["effect"] for r in sub), max(r["effect"] for r in sub)))

    listen = [r["file"] for r in rows if r["ratio"] == r["ratio"] and r["ratio"] >= 1.0]
    print()
    print("服从度 >= 1.0 的报告：%s" % ("、".join(listen) if listen else "无"))

    eqs = {}
    for r in rows:
        eqs.setdefault(r["split"], set()).add(round(r["eq"], 4))
    print("各 split 的 gt_equals_maskin_ratio：%s" % {k: sorted(v) for k, v in eqs.items()})


if __name__ == "__main__":
    main()
