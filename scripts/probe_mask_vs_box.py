#!/usr/bin/env python3
"""
probe_mask_vs_box.py -- 在同一个人的区域上，比较 box 通道与 mask 通道

这是整条论证里最关键的一组对照，用来把"接口写错了"和"权重不存在"分开：

    同一个物体（人） -> box 形式给进去 : geometry_encoder.boxes_* 有权重（checkpoint 里有）
    同一个物体（人） -> mask 形式给进去: geometry_encoder.mask_encoder.* 无权重（19 个张量全缺）

如果 box 能被人消费而 mask 不能，那结论就是"缺训练"而不是"缺接线"。

用法
----
  D:/Miniconda/envs/sam3-I/python.exe scripts/probe_mask_vs_box.py \
      --image "test/images_probe/xxx.png" \
      --checkpoint checkpoints/checkpoint.pt \
      --out_dir test/probe_mask
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
SAM3_PKG = os.path.join(PROJECT_ROOT, "sam3")
if SAM3_PKG not in sys.path:
    sys.path.insert(0, SAM3_PKG)

sys.path.insert(0, SCRIPT_DIR)
from probe_mask_prompt import (  # noqa: E402
    MaskProber, _bbox, iou, recall_of, overlay,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out_dir", default="test/probe_mask")
    ap.add_argument("--mask_init", default="analytic")
    ap.add_argument("--mask_patch", default=None)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    prober = MaskProber(args.image, args.checkpoint, mask_init=args.mask_init,
                        mask_patch=args.mask_patch)
    m_person = prober.run("person")
    m_umbrella = prober.run("umbrella")
    box_person = _bbox(m_person)

    # 参考区域的可视化：证明"我们给它的人 mask 确实覆盖了人"
    ref = [
        (m_person, (0, 200, 255), "prompt mask = person (%.1fk px)" % (m_person.sum() / 1000)),
        (m_umbrella, (255, 220, 0), "reference umbrella (%.1fk px)" % (m_umbrella.sum() / 1000)),
    ]
    overlay(prober.pil, ref).save(os.path.join(args.out_dir, "REF_prompt_masks.png"))

    trials = [
        ("box_person_ref",  "person",                   dict(box=box_person)),
        ("mask_person_ref", "person",                   dict(mask=m_person)),
        ("box_person_add",  "add the missed umbrella",  dict(box=box_person)),
        ("mask_person_add", "add the missed umbrella",  dict(mask=m_person)),
        ("none_add",        "add the missed umbrella",  dict()),
    ]

    out = {}
    layers = []
    colors = {"box_person_ref": (0, 200, 255), "mask_person_ref": (0, 200, 255),
              "box_person_add": (255, 64, 64), "mask_person_add": (255, 160, 0),
              "none_add": (140, 140, 140)}
    for name, text, kw in trials:
        m = prober.run(text, **kw)
        rec_p, rec_u = recall_of(m_person, m), recall_of(m_umbrella, m)
        out[name] = {
            "text": text,
            "geometry": "box" if "box" in kw else ("mask" if "mask" in kw else "none"),
            "box": kw.get("box"),
            "pred_px": int(m.sum()),
            "recall_person": rec_p,
            "recall_umbrella": rec_u,
            "iou_person": iou(m_person, m),
            "iou_umbrella": iou(m_umbrella, m),
        }
        print(f"  {name:16s} geo={out[name]['geometry']:4s} px={m.sum():7d}"
              f"  R_person={rec_p:.3f}  R_umbrella={rec_u:.3f}")
        layers.append((m, colors[name], f"{name}"))
        overlay(prober.pil, [(m, colors[name], name)]).save(
            os.path.join(args.out_dir, f"VB_{name}.png"))

    # box vs mask 的关键对比图
    keys = [("box_person_ref", "box(person) + \"person\""),
            ("mask_person_ref", "mask(person) + \"person\""),
            ("box_person_add", "box(person) + \"add umbrella\""),
            ("mask_person_add", "mask(person) + \"add umbrella\"")]
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 20)
    except Exception:  # noqa: BLE001
        font = ImageFont.load_default()
    tw, th = 520, 347
    canvas = Image.new("RGB", (tw * 2, (th + 30) * 2 + 50), "white")
    dr = ImageDraw.Draw(canvas)
    dr.text((8, 6), "同一个人的区域：box 通道 vs mask 通道", fill="black", font=font)
    for i, (k, label) in enumerate(keys):
        x, y = (i % 2) * tw, 50 + (i // 2) * (th + 30)
        # 用已保存的单张图，避免二次前向
        vis = Image.open(os.path.join(args.out_dir, f"VB_{k}.png")).convert("RGB")
        canvas.paste(vis.resize((tw, th)), (x, y))
        dr.rectangle([x, y + th, x + tw, y + th + 30], fill="black")
        dr.text((x + 6, y + th + 5), label, fill="white", font=font)
    canvas.save(os.path.join(args.out_dir, "BOX_VS_MASK.png"))

    br, mr = out["box_person_ref"], out["mask_person_ref"]
    ba, ma = out["box_person_add"], out["mask_person_add"]
    na = out["none_add"]
    report = {
        "image": args.image,
        "mask_init": args.mask_init,
        "reference": {"person_px": int(m_person.sum()), "umbrella_px": int(m_umbrella.sum()),
                      "person_box_xyxy": box_person},
        "trials": out,
        "verdict": {
            # 几何通道能否"指代"：给人 -> 输出人
            "box_channel_references_ok": br["recall_person"] > 0.5 and br["recall_umbrella"] < 0.1,
            "mask_channel_references_ok": mr["recall_person"] > 0.5 and mr["recall_umbrella"] < 0.1,
            # 给了 mask 之后，输出是否退化成"没有几何提示"的样子
            "mask_equals_no_geometry": abs(ma["pred_px"] - na["pred_px"]) / max(1, na["pred_px"]) < 0.05,
            "box_equals_no_geometry": abs(ba["pred_px"] - na["pred_px"]) / max(1, na["pred_px"]) < 0.05,
            # 指令是否被遵循：加伞应该提升伞召回，而两者都没做到
            "box_adds_umbrella": ba["recall_umbrella"] > 0.5,
            "mask_adds_umbrella": ma["recall_umbrella"] > 0.5
                                 and ma["recall_umbrella"] - mr["recall_umbrella"] > 0.2,
            # 几何通道对"同一个区域"的响应强度差异（box 能拉动，mask 拉不动）
            "geometry_signal_gap": {
                "reference_box_vs_mask_px_diff": abs(br["pred_px"] - mr["pred_px"]) / max(1, br["pred_px"]),
                "person_recall_box": br["recall_person"],
                "person_recall_mask": mr["recall_person"],
            },
        },
    }
    with open(os.path.join(args.out_dir, "box_vs_mask.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("[verdict]", json.dumps(report["verdict"], ensure_ascii=False, indent=2))
    print(f"[done] {os.path.join(args.out_dir, 'BOX_VS_MASK.png')}")


if __name__ == "__main__":
    main()
