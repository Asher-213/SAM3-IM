#!/usr/bin/env python3
"""
eval_edit.py -- Stage1 "修正指令" 专用评测

它回答的不是"分得准不准"，而是"**改得对不对**"：
  ΔIoU            修正增益：修正后 IoU - 输入残缺 mask 的 IoU（核心指标）
  AddRecall       漏掉区域被补回来的比例
  Preservation    原有区域被保留下来的比例（防止"全盘重画"）
  OverAdd         多分出去的面积占比（防止"什么都往里加"）

只有 ΔIoU 明显为正、AddRecall 高、Preservation 高、OverAdd 低，才算真的会"按指令修正"。
再配合"把指令换成乱码，ΔIoU 应掉到 0"的消融，才能说明语言通道真的在起作用。

用法：
  python scripts/eval_edit.py \
      --gt_json  sam3i_datasets/EditRefCOCO/sam3i_val.json \
      --pred_json test/edit_val_pred.json \
      --out_json test/edit_val_metrics.json
"""

import argparse
import json
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np


def rle_to_mask(rle) -> np.ndarray:
    from pycocotools import mask as mask_utils
    if isinstance(rle, dict) and "counts" in rle:
        counts = rle["counts"]
        if isinstance(counts, str):
            counts = counts.encode("ascii")
        return mask_utils.decode({"size": rle["size"], "counts": counts}).astype(np.uint8)
    raise ValueError("unsupported rle")


def masks_union(rles: List) -> Optional[np.ndarray]:
    if not rles:
        return None
    out = None
    for r in rles:
        m = rle_to_mask(r)
        out = m if out is None else np.maximum(out, m)
    return out


def iou(a, b) -> float:
    if a is None or b is None:
        return 0.0
    inter = np.logical_and(a > 0, b > 0).sum()
    union = np.logical_or(a > 0, b > 0).sum()
    return float(inter / union) if union else 0.0


def recall(ref, pred) -> float:
    if ref is None or pred is None:
        return 0.0
    ref = ref > 0
    if ref.sum() == 0:
        return 1.0
    return float(np.logical_and(ref, pred > 0).sum() / ref.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt_json", required=True)
    ap.add_argument("--pred_json", required=True)
    ap.add_argument("--out_json", default=None)
    ap.add_argument("--keep_topk", type=int, default=0, help=">0 时只取前 k 个预测做并集")
    args = ap.parse_args()

    with open(args.gt_json) as f:
        gt = json.load(f)
    with open(args.pred_json) as f:
        preds = json.load(f)

    imgs = {im["id"]: im for im in gt["images"]}
    anns = defaultdict(list)
    for a in gt["annotations"]:
        anns[a["image_id"]].append(a)

    # prediction 以 image_id 为键聚合（inference.py 输出里带 image_id）
    pred_by_img = defaultdict(list)
    for p in preds:
        img_id = p.get("image_id")
        for pr in p.get("predictions", []):
            pred_by_img[img_id].append(pr)

    per_op = defaultdict(lambda: {"n": 0, "iou": 0.0, "iou_in": 0.0, "gain": 0.0,
                                  "add_recall": 0.0, "pres": 0.0, "over": 0.0})
    all_rows = []

    for img_id, im in imgs.items():
        if img_id not in pred_by_img:
            continue
        gt_mask = masks_union([a.get("segmentation") for a in anns[img_id] if a.get("segmentation")])
        if gt_mask is None:
            continue

        plist = sorted(pred_by_img[img_id], key=lambda x: -x.get("score", 0.0))
        if args.keep_topk > 0:
            plist = plist[: args.keep_topk]
        pred_mask = masks_union([p["rle"] for p in plist])
        if pred_mask is None:
            continue

        meta = im.get("edit_meta") or {}
        op = meta.get("defect_op", "unknown")
        prompt_rle = meta.get("prompt_mask_rle")
        partial = rle_to_mask(prompt_rle) if prompt_rle else None

        cur_iou = iou(pred_mask, gt_mask)
        in_iou = iou(partial, gt_mask) if partial is not None else 0.0
        missing = (gt_mask > 0) & ~(partial > 0) if partial is not None else gt_mask > 0

        add_recall = (float(np.logical_and(pred_mask > 0, missing).sum() / missing.sum())
                      if missing.sum() > 0 else 1.0)
        pres = recall(partial, pred_mask) if partial is not None else 1.0
        over = float(np.logical_and(pred_mask > 0, gt_mask == 0).sum() / max(1, pred_mask.sum()))

        row = {"image_id": img_id, "defect_op": op, "iou": cur_iou, "iou_in": in_iou,
               "gain": cur_iou - in_iou, "add_recall": add_recall,
               "preservation": pres, "over_add": over}
        all_rows.append(row)

        d = per_op[op]
        d["n"] += 1
        d["iou"] += cur_iou
        d["iou_in"] += in_iou
        d["gain"] += row["gain"]
        d["add_recall"] += add_recall
        d["pres"] += pres
        d["over"] += over

    print(f"\n{'op':14s} {'n':>6s} {'IoU_in':>8s} {'IoU_out':>8s} {'ΔIoU':>8s} "
          f"{'AddRec':>8s} {'Pres':>8s} {'OverAdd':>8s}")
    print("-" * 74)
    summary = {}
    tot = {"n": 0, "iou": 0.0, "iou_in": 0.0, "gain": 0.0, "add_recall": 0.0, "pres": 0.0, "over": 0.0}
    for op, d in sorted(per_op.items()):
        n = max(1, d["n"])
        summary[op] = {k: (v / n if k != "n" else v) for k, v in d.items()}
        print(f"{op:14s} {d['n']:6d} {d['iou_in']/n:8.3f} {d['iou']/n:8.3f} {d['gain']/n:+8.3f} "
              f"{d['add_recall']/n:8.3f} {d['pres']/n:8.3f} {d['over']/n:8.3f}")
        for k in tot:
            tot[k] += d[k]

    n = max(1, tot["n"])
    print("-" * 74)
    print(f"{'ALL':14s} {tot['n']:6d} {tot['iou_in']/n:8.3f} {tot['iou']/n:8.3f} "
          f"{tot['gain']/n:+8.3f} {tot['add_recall']/n:8.3f} {tot['pres']/n:8.3f} {tot['over']/n:8.3f}")

    summary["ALL"] = {k: (v / n if k != "n" else v) for k, v in tot.items()}
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "rows": all_rows}, f, ensure_ascii=False, indent=2)
        print(f"\n[done] -> {args.out_json}")


if __name__ == "__main__":
    main()
