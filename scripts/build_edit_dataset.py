#!/usr/bin/env python3
"""
build_edit_dataset.py -- Stage1 自监督"修正指令"数据构造器

核心思想
--------
Stage1 要学的是   f(image, M_partial, instruction) -> M_full
其中 M_partial 是"漏了一点"的分割结果，instruction 是"把漏掉的补回来"这类修正指令。

关键在于：**完整 GT mask 一定是已知的**（数据集自带），所以可以反向地、程序化地
把完整 mask 破坏成 M_partial，同时生成与破坏方式严格对应的指令。
整个过程不需要任何人工标注 —— 这就是"自监督"的落脚点。

六种破坏算子（每种都有明确的语义与指令模板一一对应）：

  erase_rect     随机擦掉一块           -> "add the missing part of the X"
  erode          整体腐蚀几像素          -> "the X is too tight, expand it"
  largest_cc     只保留最大连通域        -> "the X is only partially segmented"
  drop_instance  多实例里丢掉一个        -> "there are more X, add the missing one"
  dilate_extra   多分了一块不该分的       -> "remove the extra region that is not X"
  identity       不破坏                 -> "refine the X"（负样本，防止无条件膨胀）

其中 identity 和 dilate_extra 是**负向样本**：没有它们，模型会学成"不管什么指令都往大里分"。

输入：标准 COCO 格式 JSON（SAM3-I 用的那种）
输出：同格式 JSON，区别是
  - 几何提示二选一（--prompt_mode）：
      mask（默认）：edit_meta.prompt_mask_rle = M_partial 的 RLE，走 SAM3 的 mask 通道
      box         ：input_box = M_partial 的外接框（归一化 [x,y,w,h]），走 box 通道
      both        ：两者都写（上游允许共存，但两条编码路径尺度不同，不建议做主实验）
  - text_inst_input 被替换成与破坏方式匹配的修正指令
  - image 上记录 edit_meta，方便统计与后续评测

用法：
  python scripts/build_edit_dataset.py \
      --input_json  sam3i_datasets/RefCOCO/sam3i_train.json \
      --image_root  data/coco2014/train2014 \
      --output_json sam3i_datasets/EditRefCOCO/sam3i_train.json \
      --variants_per_group 2
"""

import argparse
import copy
import json
import os
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# ============================================================================
# RLE <-> mask
# ============================================================================
def segm_to_mask(segm, h: int, w: int) -> np.ndarray:
    """支持 polygon 列表 / uncompressed RLE / compressed RLE 三种 COCO 写法"""
    if segm is None:
        return np.zeros((h, w), dtype=np.uint8)

    if isinstance(segm, list):
        mask = np.zeros((h, w), dtype=np.uint8)
        for poly in segm:
            pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
            if len(pts) < 3:
                continue
            cv2.fillPoly(mask, [pts.round().astype(np.int32)], 1)
        return mask

    if isinstance(segm, dict) and "counts" in segm:
        counts = segm["counts"]
        if isinstance(counts, list):           # uncompressed RLE
            mask = np.zeros(h * w, dtype=np.uint8)
            idx, val = 0, 0
            for c in counts:
                if val:
                    mask[idx:idx + c] = 1
                idx += c
                val ^= 1
            return mask.reshape((w, h)).transpose(1, 0)
        from pycocotools import mask as mask_utils   # compressed RLE
        rle = {"size": segm["size"], "counts": counts.encode("ascii") if isinstance(counts, str) else counts}
        return mask_utils.decode(rle).astype(np.uint8)

    return np.zeros((h, w), dtype=np.uint8)


def mask_to_rle(mask: np.ndarray) -> Dict:
    from pycocotools import mask as mask_utils
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    counts = rle["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("ascii")
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": counts}


def mask_bbox_norm(mask: np.ndarray, W: int, H: int) -> Optional[List[float]]:
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return None
    x0, x1 = float(xs.min()), float(xs.max()) + 1
    y0, y1 = float(ys.min()), float(ys.max()) + 1
    return [x0 / W, y0 / H, max(1.0, x1 - x0) / W, max(1.0, y1 - y0) / H]


# ============================================================================
# 破坏算子：完整 mask -> (残缺 mask, 算子名)
# ============================================================================
def op_erase_rect(mask, rng):
    h, w = mask.shape
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return mask, "erase_rect"
    out = mask.copy()
    for _ in range(8):
        cy, cx = int(rng.choice(ys)), int(rng.choice(xs))
        rw = max(4, int(rng.uniform(0.12, 0.35) * w))
        rh = max(4, int(rng.uniform(0.12, 0.35) * h))
        x0 = max(0, cx - rw // 2); x1 = min(w, x0 + rw)
        y0 = max(0, cy - rh // 2); y1 = min(h, y0 + rh)
        before = out.sum()
        out[y0:y1, x0:x1] = 0
        removed = before - out.sum()
        # 只接受"挖掉了 10%~60%"的操作，太狠或没挖到就重试
        if 0.10 * mask.sum() <= removed <= 0.60 * mask.sum():
            break
    return out, "erase_rect"


def op_erode(mask, rng):
    area = mask.sum()
    r = max(2, int(rng.uniform(0.01, 0.06) * np.sqrt(area) + 2))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    out = cv2.erode(mask, k)
    if out.sum() < 0.25 * area:          # 腐蚀过头就退回轻量腐蚀
        out = cv2.erode(mask, np.ones((3, 3), np.uint8))
    return out, "erode"


def op_largest_cc(mask, rng):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 2:
        return op_erode(mask, rng)
    areas = stats[1:, cv2.CC_STAT_AREA]
    biggest = 1 + int(np.argmax(areas))
    out = (lab == biggest).astype(np.uint8)
    if out.sum() < 0.2 * mask.sum():
        return op_erode(mask, rng)
    return out, "largest_cc"


def op_dilate_extra(mask, rng):
    r = max(3, int(rng.uniform(0.02, 0.08) * np.sqrt(mask.sum()) + 3))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(mask, k), "dilate_extra"


def op_identity(mask, rng):
    return mask.copy(), "identity"


OP_FUNCS = {
    "erase_rect": op_erase_rect,
    "erode": op_erode,
    "largest_cc": op_largest_cc,
    "dilate_extra": op_dilate_extra,
    "identity": op_identity,
}


# ============================================================================
# 指令模板：算子 -> 说法（同一语义多种表述，避免过拟合到单一句式）
# ============================================================================
INSTRUCTION_BANK = {
    "erase_rect": [
        "add the missing part of the {x}",
        "the {x} is incomplete, complete it",
        "you missed a piece of the {x}, add it back",
        "the {x} is not fully segmented, fill in the gap",
        "complete the {x}",
        "part of the {x} is left out, add the missing part",
    ],
    "erode": [
        "the {x} is too tight, expand it to its full extent",
        "grow the {x} so that it covers the whole object",
        "the {x} is smaller than it should be, enlarge it",
        "expand the {x} to the true boundary",
        "the {x} looks shrunken, make it complete",
    ],
    "largest_cc": [
        "the {x} is only partially segmented, complete it",
        "add the separated parts of the {x}",
        "some pieces of the {x} are missing, add them",
        "the {x} is split, segment all of it",
    ],
    "drop_instance": [
        "there are more instances of the {x}, add the missing one",
        "you left out one {x}, add it",
        "add the other {x} in the scene",
        "one {x} is missing, segment it too",
    ],
    "dilate_extra": [
        "remove the extra region that is not {x}",
        "the {x} includes too much, trim it back",
        "shrink the {x} to remove what does not belong",
        "the {x} is oversegmented, cut the extra part",
    ],
    "identity": [
        "refine the {x}",
        "keep the {x} as it is",
        "the {x} is correct, no change needed",
        "adjust the {x} boundary slightly",
    ],
}


def clean_expression(expr: str) -> str:
    """把 referring expression 压成可以直接塞进 "the {x}" 的裸名词短语。

    否则会出现 "refine the the red oval" 这种双冠词；也会把
    "segment the red oval" 里的动词带进模板。
    """
    e = expr.strip().rstrip(".").strip()
    for p in ("segment ", "please ", "can you ", "i want ", "segment all "):
        if e.lower().startswith(p):
            e = e[len(p):].strip()
    for p in ("the ", "a ", "an "):
        if e.lower().startswith(p):
            e = e[len(p):].strip()
    return e or "object"


def pick_expression(text_inst_input) -> str:
    """从三路文本里取一个自然的指代表达作为 X"""
    if isinstance(text_inst_input, dict):
        for key in ("simple_query", "complex_query", "concept"):
            v = text_inst_input.get(key)
            if isinstance(v, list) and v and isinstance(v[0], str) and v[0].strip():
                return clean_expression(v[0])
    if isinstance(text_inst_input, str) and text_inst_input.strip():
        return clean_expression(text_inst_input)
    return "object"


def make_instruction(op: str, expr: str, rng) -> str:
    tpl = rng.choice(INSTRUCTION_BANK[op])
    return tpl.format(x=expr)


def to_text_slots(text: str) -> Dict[str, List[str]]:
    """SAM3-I 的文本槽：三路各填一句（训练时各分支随机取一条）"""
    return {"concept": [text], "simple_query": [text], "complex_query": [text]}


# ============================================================================
# 主构造流程
# ============================================================================
def build(args):
    rng = random.Random(args.seed)
    with open(args.input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    images = {im["id"]: im for im in data["images"]}
    anns_by_img = defaultdict(list)
    for a in data["annotations"]:
        anns_by_img[a["image_id"]].append(a)

    ops = args.ops.split(",")
    out_images, out_anns = [], []
    next_img_id, next_ann_id = 1, 1
    stat = defaultdict(int)
    skipped = 0

    for img_id, anns in anns_by_img.items():
        if img_id not in images:
            continue
        src_img = images[img_id]
        W, H = int(src_img["width"]), int(src_img["height"])

        by_cat = defaultdict(list)
        for a in anns:
            by_cat[a.get("category_id", 0)].append(a)

        for cat_id, cat_anns in by_cat.items():
            # 逐个 ann 解 mask
            masks, kept_anns = [], []
            for a in cat_anns:
                m = segm_to_mask(a.get("segmentation"), H, W)
                if m.sum() < args.min_area:
                    continue
                masks.append(m)
                kept_anns.append(a)
            if not masks:
                skipped += 1
                continue

            union = np.zeros((H, W), dtype=np.uint8)
            for m in masks:
                union |= m
            if union.sum() < args.min_area:
                skipped += 1
                continue

            expr = pick_expression(src_img.get("text_inst_input"))

            for _ in range(args.variants_per_group):
                # drop_instance 需要多实例才有意义
                available = list(ops)
                if len(masks) < 2 and "drop_instance" in available:
                    available.remove("drop_instance")

                op = rng.choice(available)

                if op == "drop_instance":
                    drop_idx = rng.randrange(len(masks))
                    prompt_mask = np.zeros((H, W), dtype=np.uint8)
                    for i, m in enumerate(masks):
                        if i != drop_idx:
                            prompt_mask |= m
                else:
                    prompt_mask, op = OP_FUNCS[op](union, rng)

                box = mask_bbox_norm(prompt_mask, W, H)
                if box is None:
                    continue

                instr = make_instruction(op, expr, rng)

                new_img = {
                    "id": next_img_id,
                    "file_name": src_img["file_name"],
                    "width": W,
                    "height": H,
                    "text_inst_input": to_text_slots(instr),
                    # 关键字段：几何提示（归一化 [x, y, w, h]）
                    # prompt_mode=box 时才写；mask/both 模式下由 prompt_mask_rle 承担
                    "input_box": [round(v, 6) for v in box] if args.prompt_mode in ("box", "both") else None,
                    "input_box_label": [1] if args.prompt_mode in ("box", "both") else None,
                    "edit_meta": {
                        "source_image_id": img_id,
                        "source_category_id": cat_id,
                        "defect_op": op,
                        "instruction": instr,
                        "prompt_area_ratio": float(prompt_mask.sum() / max(1, union.sum())),
                        "gt_area_ratio": float(union.sum() / (W * H)),
                        "prompt_mask_rle": (
                            mask_to_rle(prompt_mask)
                            if args.prompt_mode in ("mask", "both")
                            else None
                        ),
                    },
                }
                out_images.append(new_img)
                stat[op] += 1

                # 目标始终是**完整的** GT（所有同类实例）
                for a in kept_anns:
                    new_ann = copy.deepcopy(a)
                    new_ann["id"] = next_ann_id
                    new_ann["image_id"] = next_img_id
                    out_anns.append(new_ann)
                    next_ann_id += 1

                next_img_id += 1

    out = {
        "info": {
            "description": "Stage1 self-supervised instruction-revision dataset",
            "source": os.path.basename(args.input_json),
            "note": "input_box = 残缺 mask 的外接框（几何提示）；目标 = 完整 GT",
        },
        "images": out_images,
        "annotations": out_anns,
        # COCO_FROM_JSON 需要 categories 才能建类别表；源数据没有就退化成单一类
        "categories": data.get("categories") or [{"id": 1, "name": "object"}],
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)) or ".", exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)

    print(f"[done] {len(out_images)} samples -> {args.output_json}")
    print(f"[done] skipped groups: {skipped}")
    for k in sorted(stat):
        print(f"  {k:14s} {stat[k]:6d}  ({100.0 * stat[k] / max(1, sum(stat.values())):.1f}%)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_json", required=True)
    ap.add_argument("--output_json", required=True)
    ap.add_argument("--image_root", default=None, help="仅用于校验文件存在，可为空")
    ap.add_argument("--variants_per_group", type=int, default=2,
                    help="每个 (image, category) 组生成几个变体")
    ap.add_argument("--ops", default="erase_rect,erode,largest_cc,drop_instance,dilate_extra,identity")
    ap.add_argument("--min_area", type=int, default=64, help="小于该像素数的 mask 跳过")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompt_mode", choices=["box", "mask", "both"], default="mask",
                    help="几何提示形式：box=外接框（旧路线 A）/ mask=dense mask（推荐）"
                         "/ both=两者都写（上游允许共存，但两条编码路径尺度不同）")
    ap.add_argument("--save_prompt_mask", action="store_true",
                    help="已废弃：prompt_mode=mask/both 默认就会写 prompt_mask_rle，保留只为兼容旧命令")
    args = ap.parse_args()
    build(args)


if __name__ == "__main__":
    main()
