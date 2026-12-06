#!/usr/bin/env python3
"""
extract_sam3_mask_encoder.py -- 从 SAM3 官方权重中抽出 mask 提示编码器

背景（这一步是整个对照实验的关键）
-----------------------------------
SAM3 官方权重 ``sam3.pt`` 的顶层是 ``detector`` + ``tracker`` 两部分：

  detector (1156 键)  -- 单图检测/分割，几何提示只有 points / boxes
                          detector.geometry_encoder 共 76 键，**没有 mask_encoder**
  tracker  (309 键)   -- 跨帧记忆（mask memory），其中
                          tracker.maskmem_backbone.mask_downsampler 共 18 键

也就是说 SAM3 的 "mask 作为输入" 能力落在 tracker 的记忆通道上，而不是
detector 的几何提示通道。SAM3-I 的 checkpoint 把整个 tracker 摘掉了，
所以它里面这 18 个张量一个都没有。

本脚本把这 18 个**被真实训练过**的张量抽出来，键名改成
``geometry_encoder.mask_encoder.mask_downsampler.*``，存成一个小 patch 文件。
之后探测脚本用 ``--mask_init pretrained`` 就能把这套权重装回 SAM3-I 的
geometry encoder，做 "mask 通道处于可用状态" 的严格对照。

用法
----
  D:/Miniconda/envs/sam3-I/python.exe scripts/extract_sam3_mask_encoder.py \
      --sam3_pt sam3.pt --out checkpoints/sam3_mask_encoder.pt
"""

import argparse
import os
import sys

import torch

SRC_PREFIX = "tracker.maskmem_backbone.mask_downsampler."
DST_PREFIX = "geometry_encoder.mask_encoder.mask_downsampler."


def _unwrap(sd):
    if isinstance(sd, dict):
        for k in ("model", "state_dict"):
            inner = sd.get(k)
            if isinstance(inner, dict):
                return inner
    return sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sam3_pt", default="sam3.pt")
    ap.add_argument("--out", default="checkpoints/sam3_mask_encoder.pt")
    args = ap.parse_args()

    if not os.path.isfile(args.sam3_pt):
        sys.exit(f"[error] 找不到 {args.sam3_pt}")

    print(f"[read] {args.sam3_pt}")
    sd = _unwrap(torch.load(args.sam3_pt, map_location="cpu", mmap=True,
                            weights_only=True))

    patch = {}
    for k, v in sd.items():
        if k.startswith(SRC_PREFIX):
            patch[DST_PREFIX + k[len(SRC_PREFIX):]] = v.clone()

    if not patch:
        sys.exit("[error] 没找到 tracker.maskmem_backbone.mask_downsampler.*，"
                 "确认这个 sam3.pt 是否是官方完整权重")

    # 自查：必须是 18 个（4 conv + 4 LayerNorm2d + 1 个 1x1 conv，各 2 个张量）
    n_conv = sum(1 for k in patch if k.endswith(".weight") and patch[k].dim() == 4)
    n_norm = sum(1 for k in patch if k.endswith(".weight") and patch[k].dim() == 1)
    print(f"[check] 张量数 {len(patch)}  (conv {n_conv}, norm {n_norm})")
    if len(patch) != 18:
        print(f"[warn] 预期 18 个，实际 {len(patch)} 个")

    total = sum(v.numel() for v in patch.values())
    print(f"[check] 参数量 {total/1e3:.1f}k")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"mask_encoder": patch,
                "source": os.path.basename(args.sam3_pt),
                "src_prefix": SRC_PREFIX,
                "num_tensors": len(patch),
                "num_params": total}, args.out)
    size_mb = os.path.getsize(args.out) / 1024 / 1024
    print(f"[save] {args.out}  ({size_mb:.2f} MB)")
    for k in sorted(patch):
        print("   ", k, tuple(patch[k].shape))


if __name__ == "__main__":
    main()
