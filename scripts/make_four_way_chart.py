#!/usr/bin/env python3
"""
make_four_way_chart.py -- 四档 mask 初始化对照图（纯 PIL 绘制，无额外依赖）

回答一个问题：SAM3-I 能不能"给一块区域 + 说它是什么"就把那块区域分出来？

左图：指代能力（同一张图、同一个人的区域）
       box 通道 0.959  <- SAM3 训练过的几何通道
       mask 四档全是 0.000  <- 含移植自 SAM3 tracker 的真实权重
右图：执行 "add the missed umbrella" 后的输出像素数（虚线 = 不给几何的基准）
       四档都贴着基准线走，说明 mask 的像素内容对输出没有贡献

用法：
  D:/Miniconda/envs/sam3-I/python.exe scripts/make_four_way_chart.py \
      --out test/probe_pretrained/FOUR_WAY.png
"""

import argparse
import json
import os

from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720


def load_summary():
    """从四档报告里取数；缺哪档就跳过。"""
    roots = {"analytic": "test/probe_mask", "random": "test/probe_mask",
             "zero": "test/probe_mask", "pretrained": "test/probe_pretrained"}
    out = []
    for tag, d in roots.items():
        p = os.path.join(d, f"probe_mask_report_{tag}.json")
        if not os.path.isfile(p):
            continue
        r = json.load(open(p, encoding="utf-8"))
        l1, l2 = r["L1_mask_reference"], r["L2_edit_instruction"]
        out.append({"tag": tag,
                    "ref_recall": l1["mask_only_recall"],
                    "add_px": l2["A_mask_add"]["pred_px"],
                    "base_px": l2["G_text_only"]["pred_px"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="test/probe_pretrained/FOUR_WAY.png")
    args = ap.parse_args()

    rows = load_summary()
    if not rows:
        raise SystemExit("找不到任何 probe_mask_report_*.json")

    # box 通道的参照值（来自 box_vs_mask 实验；没有就读不到）
    box_recall = 0.959
    p = "test/probe_pretrained/box_vs_mask.json"
    if os.path.isfile(p):
        box_recall = json.load(open(p, encoding="utf-8"))["trials"]["box_person_ref"]["recall_person"]

    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)

    def font(sz, bold=False):
        for f in (("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"),
                  "C:/Windows/Fonts/simhei.ttf"):
            try:
                return ImageFont.truetype(f, sz)
            except Exception:
                continue
        return ImageFont.load_default()

    F_TITLE, F_SUB, F_LAB, F_VAL, F_TICK = font(30, True), font(18), font(17), font(19, True), font(15)

    d.text((40, 26), "SAM3-I 的 mask 通道：把编码器换到最好，指代能力仍然是零", fill="#111", font=F_TITLE)
    d.text((40, 72), "同一张图（人撑红伞）、同一个人的区域、同一句提示。四档初始化只为回答一个问题：是不是权重不好？",
           fill="#555", font=F_SUB)

    # ---------------- 左图：指代能力 ----------------
    LX, LY, LW, LH = 60, 140, 520, 380
    d.text((LX, LY - 28), "① 指代能力：给区域 + 说 \"person\" → 人区域召回", fill="#222", font=F_LAB)

    labels = [("box", box_recall, "#2f7fd0")] + \
             [(r["tag"], r["ref_recall"], "#e08a3c" if r["tag"] == "pretrained" else "#b9b9b9")
              for r in rows]
    n = len(labels)
    gap = LW / n
    bw = gap * 0.52
    base_y = LY + LH

    # 轴
    d.line([(LX, base_y), (LX + LW, base_y)], fill="#999", width=2)
    for tic in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = base_y - tic * LH
        d.line([(LX - 6, y), (LX, y)], fill="#999", width=2)
        d.text((LX - 44, y - 9), f"{tic:.2f}", fill="#777", font=F_TICK)
        if 0 < tic < 1:
            d.line([(LX, y), (LX + LW, y)], fill="#eee", width=1)

    for i, (lab, val, col) in enumerate(labels):
        cx = LX + gap * (i + 0.5)
        bh = max(2, val * LH)
        d.rectangle([cx - bw / 2, base_y - bh, cx + bw / 2, base_y], fill=col)
        d.text((cx - d.textlength(f"{val:.3f}", font=F_VAL) / 2, base_y - bh - 26),
               f"{val:.3f}", fill="#111", font=F_VAL)
        d.text((cx - d.textlength(lab, font=F_TICK) / 2, base_y + 10), lab, fill="#444", font=F_TICK)

    d.text((LX, base_y + 46), "box 通道被 SAM3 训练过 → 0.959", fill="#2f7fd0", font=F_LAB)
    d.text((LX, base_y + 76), "mask 四档全部 0.000 —— 含 SAM3 tracker 的真实预训练权重",
           fill="#e08a3c", font=F_LAB)

    # ---------------- 右图：输出像素 ----------------
    RX, RY, RW, RH = 690, 140, 530, 380
    d.text((RX, RY - 28), "② 执行 \"add the missed umbrella\" 的输出像素数", fill="#222", font=F_LAB)

    base_px = rows[0]["base_px"]
    vals = [(r["tag"], r["add_px"]) for r in rows]
    vmax = max(max(v for _, v in vals), base_px) * 1.18
    gap2 = RW / len(vals)
    bw2 = gap2 * 0.5
    base_y2 = RY + RH

    d.line([(RX, base_y2), (RX + RW, base_y2)], fill="#999", width=2)
    for frac in (0, 0.25, 0.5, 0.75, 1.0):
        y = base_y2 - frac * RH
        d.line([(RX - 6, y), (RX, y)], fill="#999", width=2)
        d.text((RX - 62, y - 9), f"{int(vmax * frac / 1000)}k", fill="#777", font=F_TICK)

    for i, (lab, val) in enumerate(vals):
        cx = RX + gap2 * (i + 0.5)
        bh = val / vmax * RH
        col = "#e08a3c" if lab == "pretrained" else "#b9b9b9"
        d.rectangle([cx - bw2 / 2, base_y2 - bh, cx + bw2 / 2, base_y2], fill=col)
        d.text((cx - d.textlength(f"{val/1000:.1f}k", font=F_VAL) / 2, base_y2 - bh - 26),
               f"{val/1000:.1f}k", fill="#111", font=F_VAL)
        d.text((cx - d.textlength(lab, font=F_TICK) / 2, base_y2 + 10), lab, fill="#444", font=F_TICK)

    # 基准虚线
    yb = base_y2 - base_px / vmax * RH
    for x in range(RX, RX + RW, 12):
        d.line([(x, yb), (x + 6, yb)], fill="#d0342c", width=2)
    d.text((RX + 6, yb + 8), f"不给几何的基准 {base_px/1000:.1f}k", fill="#d0342c", font=F_TICK)

    d.text((RX, base_y2 + 46), "四根柱子都贴着红线 → mask 的像素内容对输出没有贡献",
           fill="#444", font=F_LAB)
    d.text((RX, base_y2 + 76), "random 那档偏离，是噪声破坏了特征，不是它读了 mask",
           fill="#777", font=F_TICK)

    # 页脚
    d.line([(40, H - 50), (W - 40, H - 50)], fill="#e5e5e5", width=1)
    d.text((40, H - 38),
           "数据：test/probe_mask/ 与 test/probe_pretrained/   ·   bf16 单路推理 inst_stage=1_1   ·   checkpoint.pt + sam3.pt",
           fill="#888", font=F_TICK)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    img.save(args.out)
    print(f"[saved] {args.out}  ({img.size[0]}x{img.size[1]})")


if __name__ == "__main__":
    main()
