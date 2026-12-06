#!/usr/bin/env python3
"""
smoke_mask_pipeline.py -- 验证 "mask 几何提示" 能从标注 JSON 一路走到模型输出

检查四段，任何一段断了都会立刻报出来：

  1. dataset    : edit_meta.prompt_mask_rle -> FindQuery.input_mask (HxW)
  2. transforms : resize / pad 之后 mask 与图像仍然同尺寸
  3. collator   : B x 1 x 288 x 288 + input_masks_mask
  4. model      : geometry encoder 真的吐出 H*W 个 mask token，前向不报错

用法
----
  D:/Miniconda/envs/sam3-I/python.exe scripts/smoke_mask_pipeline.py \
      --ann_file sam3i_datasets/EditRefCOCO/sam3i_train.json \
      --img_root sam3i_datasets/RefCOCO/coco2014 \
      --checkpoint checkpoints/checkpoint.pt

数据要求：`ann_file` 里的 image 项带 `edit_meta.prompt_mask_rle`
（`build_edit_dataset.py --save_prompt_mask` 会写这个字段）。
"""

import argparse
import os
import sys

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "sam3"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))

from sam3.train.data.sam3_image_dataset import CustomCocoDetectionAPI
from sam3.train.data.collator import collate_fn_api as collate
from sam3.train.transforms.basic_for_api import (
    ComposeAPI, NormalizeAPI, PadToSizeAPI, RandomResizeAPI, ToTensorAPI,
)
from sam3.train.transforms.segmentation import DecodeRle


def build_transform(resolution=1008, random_scale=False):
    resize = (
        RandomResizeAPI(sizes=[resolution], max_size=resolution, square=True,
                        consistent_transform=True)
        if not random_scale else
        RandomResizeAPI(sizes=[resolution, resolution // 2], max_size=resolution,
                        square=True, consistent_transform=True)
    )
    return ComposeAPI(transforms=[
        DecodeRle(),
        resize,
        PadToSizeAPI(size=resolution, consistent_transform=True),
        ToTensorAPI(),
        NormalizeAPI(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann_file", required=True)
    ap.add_argument("--img_root", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--resolution", type=int, default=1008)
    ap.add_argument("--random_scale", action="store_true",
                    help="用随机尺度 + PadToSize 压测 mask 的对齐")
    ap.add_argument("--skip_model", action="store_true")
    args = ap.parse_args()

    tf = build_transform(args.resolution, args.random_scale)

    # ---- 1. dataset ----
    ds = CustomCocoDetectionAPI(
        root=args.img_root, annFile=args.ann_file,
        load_segmentation=True, training=False,
    )
    for idx in range(min(2, len(ds))):
        q = ds[idx].find_queries[0]
        txt = q.query_text["simple_query"][0] if isinstance(q.query_text, dict) else q.query_text
        print(f"[1 dataset ] mask={None if q.input_mask is None else tuple(q.input_mask.shape)}"
              f"  bbox={None if q.input_bbox is None else tuple(q.input_bbox.shape)}  text={txt}")
        assert q.input_mask is not None, "input_mask 没从 JSON 里解出来"

    # ---- 2+3. transform + collate ----
    dp = tf(ds[0])
    q = dp.find_queries[0]
    img_h, img_w = dp.images[0].data.shape[-2:]
    print(f"[2 transform] image={img_h}x{img_w}  mask={tuple(q.input_mask.shape)}")
    assert tuple(q.input_mask.shape) == (img_h, img_w), "mask 与图像尺寸不同步"

    batch = collate([dp], dict_key="d")["d"]
    fi = batch.find_inputs[0]
    print(f"[3 collate ] input_masks={tuple(fi.input_masks.shape)} "
          f"dtype={fi.input_masks.dtype} sum={float(fi.input_masks.sum()):.1f} "
          f"attn_mask={fi.input_masks_mask.tolist()}")
    assert fi.input_masks.shape[:2] == (1, 1)
    assert float(fi.input_masks.sum()) > 0

    if args.skip_model:
        print("SKIP MODEL OK")
        return

    # ---- 4. model ----
    from sam3 import build_sam3_image_model
    from sam3.model.utils.misc import copy_data_to_device
    from probe_mask_prompt import _align_module_dtype

    model = build_sam3_image_model(
        bpe_path=os.path.join(PROJECT_ROOT, "sam3", "assets", "bpe_simple_vocab_16e6.txt.gz"),
        checkpoint_path=args.checkpoint, eval_mode=True, enable_segmentation=True,
        device="cpu", load_from_HF=False, inst_stage="1_1",
        adapter_config={"adapter_dim": 64, "adapter_heads": 4, "adapter_scale": 1.0},
        enable_mask_prompt=True,
    )
    print("[4 model   ] mask_encoder attached:",
          model.geometry_encoder.mask_encoder is not None)
    model = model.to(torch.bfloat16)
    _align_module_dtype(model)
    model = model.cuda().eval()

    got = {}
    model.geometry_encoder.register_forward_hook(
        lambda m, a, kw, out: got.update(tokens=int(out[0].shape[0])), with_kwargs=True)

    batch = copy_data_to_device(batch, torch.device("cuda"))
    with torch.autocast("cuda", dtype=torch.bfloat16), torch.inference_mode():
        out = model(batch, "1_1")

    first = out[0] if isinstance(out, (list, tuple)) else out
    first = first[0] if isinstance(first, (list, tuple)) else first
    print("[4 model   ] geometry prompt tokens:", got.get("tokens"))
    print("[4 model   ] pred_masks", tuple(first["pred_masks"].shape))
    assert got.get("tokens", 0) > 10, "mask 分支没有产出 token"
    print("MODEL SMOKE OK")


if __name__ == "__main__":
    main()
