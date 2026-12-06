"""Stage1CorrectiveDataset 的本地烟测（不需要 GPU）。

分三级验证，任一级失败即可定位：
  L1  构造样本：jsonl -> load_queries -> Datapoint，检查字段与形状
  L2  过 transform：DecodeRle -> PadToSizeAPI -> ToTensorAPI -> NormalizeAPI
  L3  过 collate：collate_fn_api -> BatchedDatapoint，检查模型需要的五个字段

用法：
    python scripts/smoke_stage1_dataset.py
    python scripts/smoke_stage1_dataset.py --split val --num 4 --res 1008
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sam3"))

import torch  # noqa: E402

from sam3.train.data.collator import collate_fn_api  # noqa: E402
from sam3.train.data.stage1_corrective_dataset import Stage1CorrectiveDataset  # noqa: E402
from sam3.train.transforms.basic_for_api import (  # noqa: E402
    ComposeAPI,
    NormalizeAPI,
    PadToSizeAPI,
    ToTensorAPI,
)
from sam3.train.transforms.segmentation import DecodeRle  # noqa: E402


def build_transforms(res: int):
    return ComposeAPI(
        transforms=[
            DecodeRle(),
            PadToSizeAPI(size=res, consistent_transform=False),
            ToTensorAPI(),
            NormalizeAPI(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--data-root", default=os.path.join(ROOT, "Stage1_data_v2"))
    ap.add_argument("--num", type=int, default=3)
    ap.add_argument("--res", type=int, default=1008)
    ap.add_argument("--batch", type=int, default=2)
    args = ap.parse_args()

    ann = os.path.join(args.data_root, "data_r3_v2", f"{args.split}.jsonl")
    img_root = os.path.join(args.data_root, "images")

    print("=" * 70)
    print("L1  构造样本")
    print("=" * 70)
    ds = Stage1CorrectiveDataset(
        img_folder=img_root,
        ann_file=ann,
        transforms=[build_transforms(args.res)],
        load_segmentation=True,
        max_ann_per_img=500000,
        multiplier=1,
        training=True,
        use_caching=False,
        limit_ids=args.num,
        max_rounds=3,
        skip_rollback=True,
    )
    print(f"  len(dataset) = {len(ds)}")

    for i in range(len(ds)):
        dp = ds[i]
        q = dp.find_queries[0]
        img = dp.images[0]
        print(f"\n  [sample {i}]")
        print(f"    query_text      : {q.query_text!r}")
        print(f"    input_mask      : {None if q.input_mask is None else tuple(q.input_mask.shape)}"
              f" dtype={None if q.input_mask is None else q.input_mask.dtype}"
              f" 前景={0 if q.input_mask is None else int(q.input_mask.sum())}")
        print(f"    object_ids_output: {q.object_ids_output}")
        print(f"    n_objects       : {len(img.objects)}")
        obj = img.objects[0]
        seg = obj.segment
        print(f"    segment         : {type(seg).__name__} "
              f"{tuple(seg.shape) if hasattr(seg, 'shape') else 'rle-dict'} "
              f"dtype={getattr(seg, 'dtype', 'n/a')}")
        print(f"    image.size(h,w) : {img.size}")
        print(f"    bbox            : {[round(float(v), 4) for v in obj.bbox.tolist()]} (归一化 xyxy)")
        print(f"    area            : {obj.area:.5f}")

    print()
    print("=" * 70)
    print("L2  逐样本过 transform（已在 dataset 内联，检查输出类型）")
    print("=" * 70)
    dp = ds[0]
    img = dp.images[0]
    seg = img.objects[0].segment
    assert torch.is_tensor(seg), f"DecodeRle 后 segment 应是 tensor，实际 {type(seg)}"
    print(f"  OK  segment = tensor {tuple(seg.shape)} {seg.dtype}")
    print(f"  OK  image   = {type(img.data).__name__} {tuple(img.data.shape)} {img.data.dtype}")
    print(f"      取值范围 [{img.data.min():.2f}, {img.data.max():.2f}]（应落在 [-1, 1]）")

    print()
    print("=" * 70)
    print("L3  过 collate_fn_api")
    print("=" * 70)
    batch_items = [ds[i] for i in range(min(args.batch, len(ds)))]
    out = collate_fn_api(batch_items, "all", with_seg_masks=True)
    print(f"  type = {type(out).__name__}, keys = {list(out.keys())}")
    out = out["all"]
    print(f"  img_batch        : {tuple(out.img_batch.shape)} {out.img_batch.dtype}")
    t0 = out.find_text_batch[0]
    keys_ok = isinstance(t0, dict) and {"concept", "simple_query", "complex_query"} <= set(t0.keys())
    print(f"  find_text_batch  : {len(out.find_text_batch)} 条 -> {t0!r}")
    if not keys_ok:
        raise SystemExit("find_text_batch 元素不是 concept/simple_query/complex_query 字典，"
                         "前向会在 x['simple_query'] 处 TypeError")
    print(f"  find_inputs      : {len(out.find_inputs)}")
    fi = out.find_inputs[0]
    for name in ("input_boxes", "input_boxes_label", "input_points", "input_masks", "input_masks_mask"):
        v = getattr(fi, name, None)
        print(f"    {name:<20}: {None if v is None else tuple(v.shape)}")
    print(f"  find_targets     : {len(out.find_targets)}")
    ft = out.find_targets[0]
    from dataclasses import fields as _dc_fields
    for f in _dc_fields(ft):
        v = getattr(ft, f.name)
        shape = tuple(v.shape) if hasattr(v, "shape") else (f"{len(v)} 项" if isinstance(v, list) else v)
        print(f"    {f.name:<20}: {shape}")
    print(f"  find_metadatas   : {len(out.find_metadatas)}")

    print()
    print("[smoke] 全部通过")


if __name__ == "__main__":
    main()
