#!/usr/bin/env python3
"""verify_forward.py -- 开训前的一次性验证（数据 -> 模型 -> 前向 -> loss -> 梯度）。

为什么单独写一个脚本
--------------------
``scripts/smoke_stage1_dataset.py`` 只验证到 collate，证明"数据形状对"。
但形状对不等于能训：冻结策略、mask 通道是否被消费、loss 是否有限、梯度有没有
真的落到 ``mask_encoder`` 上，这几件事只有跑过一次前向 + 反向才能确认。

本脚本按 7 个阶段顺序推进，任一段失败就地停下并打印定位信息：

    S0  环境    数据 / checkpoint / bpe 是否都在，GPU 与显存
    S1  数据    真实 batch 的五个字段形状、mask_in 前景比、文本
    S2  模型    参数量、可训练参数清单、mask encoder 的 stride 与初始化
    S3  前向    find_stages 结构、pred_masks 形状、各项 loss 是否有限
    S4  反向    逐参数 grad norm，冻结参数必须是 None
    S5  优化    N 步 AdamW，loss 是否下降（单批过拟合 = 通路正常）
    S6  探针    同一 mask_in + 相反指令（反事实）-> 输出是否变化

S6 是本脚本的重点。做法是建两个只有 ``counterfactual_ratio`` 不同的 dataset：
    A 组 ratio=0  -> (image, mask_in, 修正指令) -> GT
    B 组 ratio=1  -> (image, mask_in, "keep it as it is") -> mask_in
两者 index 一一对应（同一张图、同一个 mask_in），所以输出的差异只可能来自指令。
指标 ``instruction_effect``：
    ~0.000  模型完全无视指令，只按 mask_in 的形状"补全"
    >0.010  指令已经能改变输出

注意：**训练前**跑这个探针，期望值就是 ~0。它的价值是留一条基线，训练后再跑
同一个脚本，对比 instruction_effect 与两个 IoU 的变化，才能证明"模型学会了听
指令"而不是"学会了把输入抄一遍"。

用法
----
    # 服务器（单卡先验一遍，最稳）
    python scripts/verify_forward.py --device cuda --num 2 --steps 3

    # 只想确认数据与模型接线，不占显存
    python scripts/verify_forward.py --skip-forward

    # 训练后再跑，看指令敏感度是否起来
    python scripts/verify_forward.py --device cuda --steps 0 \
        --counterfactual-num 8 --out reports/verify_after_train.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
SAM3_ROOT = os.path.join(PROJECT_ROOT, "sam3")

if SAM3_ROOT not in sys.path:
    sys.path.insert(0, SAM3_ROOT)

os.environ.setdefault("HYDRA_FULL_ERROR", "1")


# ----------------------------------------------------------------------
# 小工具
# ----------------------------------------------------------------------
def _h(title: str) -> None:
    print()
    print("=" * 74)
    print(title)
    print("=" * 74)


def _jsonable(x: Any) -> Any:
    import numpy as np
    import torch

    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().tolist() if x.numel() <= 16 else float(x.detach().float().mean())
    if isinstance(x, (np.floating, np.integer)):
        return float(x)
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def _first_with_masks(obj: Any, depth: int = 0) -> Optional[Dict[str, Any]]:
    """在嵌套的 find_stages 里找到第一个含 pred_masks 的 dict。

    Sam3Image.forward 的返回是 list(per text_output) -> list(per step) -> dict，
    层数随 inst_stage 变化，所以递归找比写死下标稳。
    """
    if depth > 6:
        return None
    if isinstance(obj, dict):
        if "pred_masks" in obj:
            return obj
        for v in obj.values():
            r = _first_with_masks(v, depth + 1)
            if r is not None:
                return r
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            r = _first_with_masks(v, depth + 1)
            if r is not None:
                return r
    return None


def _describe_structure(obj: Any, depth: int = 0, max_depth: int = 3) -> str:
    pad = "  " * depth
    if isinstance(obj, dict):
        keys = list(obj.keys())
        s = f"dict[{len(keys)}] {keys[:8]}"
        if depth < max_depth:
            for k in keys[:4]:
                s += "\n" + pad + f"  .{k}: " + _describe_structure(obj[k], depth + 1, max_depth)
        return s
    if isinstance(obj, (list, tuple)):
        # SAM3Output 是 list 子类但自身是空的，内容在 .output 里；list() 走它的
        # __iter__（LAST_STEP_PER_STAGE），拿到的才是每个 stage 的最后一步 dict
        items = list(obj)
        s = f"{type(obj).__name__}[{len(items)}]"
        if items and depth < max_depth:
            s += "\n" + pad + "  [0]: " + _describe_structure(items[0], depth + 1, max_depth)
        return s
    if hasattr(obj, "shape"):
        return f"tensor{tuple(obj.shape)} {getattr(obj, 'dtype', '')}"
    return type(obj).__name__


def _mask_iou(a, b) -> float:
    """两个 [B,H,W] 布尔张量的逐样本 IoU 均值。"""
    a = a.bool()
    b = b.bool()
    inter = (a & b).sum(dim=(-1, -2)).float()
    union = (a | b).sum(dim=(-1, -2)).float()
    return float((inter / union.clamp(min=1)).mean())


# ----------------------------------------------------------------------
# S0 环境
# ----------------------------------------------------------------------
def stage0_env(cfg, args) -> Dict[str, Any]:
    _h("S0  环境")
    import torch

    ann = os.path.join(args.data_root, f"{args.split}.jsonl")
    img_dir = os.path.join(args.img_root, "train2017")
    checks = {
        "jsonl": (ann, os.path.isfile(ann)),
        "images/train2017": (img_dir, os.path.isdir(img_dir)),
        "checkpoint": (args.ckpt or "(cfg)", os.path.isfile(args.ckpt) if args.ckpt else True),
        "mask_encoder": (args.mask_encoder or "(cfg)", os.path.isfile(args.mask_encoder) if args.mask_encoder else True),
        "bpe": (os.path.abspath(cfg.paths.bpe_path), os.path.isfile(os.path.abspath(cfg.paths.bpe_path))),
    }
    for name, (path, ok) in checks.items():
        print(f"  [{'OK ' if ok else 'FAIL'}] {name:20s} {path}")
    if not all(ok for _, ok in checks.values()):
        raise SystemExit("[S0] 关键文件缺失，先补齐再跑")

    info = {
        "cwd": os.getcwd(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count(),
        "resolution": int(cfg.scratch.resolution),
        "inst_stage": str(cfg.trainer.inst_stage),
        "mask_total_stride": int(cfg.trainer.model.get("mask_total_stride", 0)),
        "enable_mask_prompt": bool(cfg.trainer.model.get("enable_mask_prompt", False)),
    }
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            info[f"gpu{i}"] = f"{p.name} {p.total_memory / 1024 ** 3:.1f} GiB"
            print(f"  [OK ] gpu{i}                {info[f'gpu{i}']}")
    print(f"  resolution={info['resolution']}  inst_stage={info['inst_stage']}  "
          f"mask_total_stride={info['mask_total_stride']}")
    return info


# ----------------------------------------------------------------------
# S1 数据
# ----------------------------------------------------------------------
def build_dataset(cfg, args, split: str, training: bool,
                  cf_ratio: float = 0.0, fixed_transforms=None):
    """按配置里的 transforms 造 dataset；fixed_transforms 用于反事实配对探针。"""
    from hydra.utils import instantiate

    from sam3.train.data.stage1_corrective_dataset import Stage1CorrectiveDataset

    if fixed_transforms is not None:
        transforms = fixed_transforms
    else:
        key = "train_transforms" if training else "val_transforms"
        transforms = instantiate(cfg.sam3i_datasets_train[key])

    return Stage1CorrectiveDataset(
        img_folder=args.img_root,
        ann_file=os.path.join(args.data_root, f"{split}.jsonl"),
        transforms=transforms,
        load_segmentation=bool(cfg.scratch.enable_segmentation),
        max_ann_per_img=500000,
        multiplier=1,
        max_train_queries=50000,
        max_val_queries=50000,
        training=training,
        use_caching=False,
        max_rounds=3,
        skip_rollback=True,
        counterfactual_ratio=cf_ratio,
        text_template=cfg.trainer.data.train.dataset.datasets[0].text_template,
    )


def fixed_transforms(resolution: int):
    """确定性 transform：方形缩放到 resolution，无随机项。

    反事实探针必须让 A/B 两组看到**逐像素相同**的图像与 mask，否则输出差异会混入
    增强的随机性，指标就废了。

    ``sizes`` 只给一个候选值，``random.choice((res,))`` 恒为 res，所以这条链是
    确定性的；``square=True`` 会把短边也拉到 res，因此不需要后续 pad
    （``PadToSizeAPI`` 的 consistent 分支对单图有 assert 顺序 bug，避开它）。
    """
    from sam3.train.transforms.basic_for_api import (
        ComposeAPI,
        NormalizeAPI,
        RandomResizeAPI,
        ToTensorAPI,
    )
    from sam3.train.transforms.segmentation import DecodeRle

    return [
        ComposeAPI(
            transforms=[
                DecodeRle(),
                RandomResizeAPI(
                    sizes=(resolution,),
                    max_size=resolution,
                    square=True,
                    consistent_transform=False,
                ),
                ToTensorAPI(),
                NormalizeAPI(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )
    ]


def stage1_data(cfg, args) -> Tuple[Any, List[Any], Any]:
    _h("S1  数据")
    from hydra.utils import instantiate

    from sam3.train.data.collator import collate_fn_api

    ds = build_dataset(cfg, args, args.split, training=(args.split == "train"))
    print(f"  dataset: {type(ds).__name__}  len={len(ds)}  "
          f"（{len(ds._samples)} 个样本 / {len(ds._offsets)} 条记录，"
          f"剔除 ROLLBACK {ds._n_skipped} 轮）")
    if len(ds) == 0:
        raise SystemExit("[S1] dataset 为空")

    n = min(args.num, len(ds))
    items = [ds[i] for i in range(n)]
    batch = collate_fn_api(items, "all", with_seg_masks=True)
    if not isinstance(batch, dict):
        raise SystemExit(f"[S1] collate_fn_api 应返回 dict，实际 {type(batch)}")
    key, bd = next(iter(batch.items()))
    print(f"  collate key = {key!r}")

    print(f"  img_batch        : {tuple(bd.img_batch.shape)} {bd.img_batch.dtype}")
    # find_text_batch 的元素必须是字典：前向按 inst_stage 取 x['simple_query'] /
    # x['complex_query'] / x['concept']（sam3_image.py:636-712）。字符串会直接 TypeError。
    t0 = bd.find_text_batch[0]
    need = {"concept", "simple_query", "complex_query"}
    if not isinstance(t0, dict) or not need <= set(t0.keys()):
        raise SystemExit(
            f"[S1] find_text_batch 元素应为含 {sorted(need)} 的字典，实际 {type(t0).__name__}：{t0!r}"
        )
    print(f"  find_text_batch  : {len(bd.find_text_batch)} 条 -> "
          f"concept={t0['concept']} simple_query={t0['simple_query']}")
    fi = bd.find_inputs[0]
    for name in ("input_masks", "input_masks_mask", "input_boxes", "input_points"):
        v = getattr(fi, name, None)
        print(f"    {name:<18}: {None if v is None else tuple(v.shape)}")
    if fi.input_masks is None:
        raise SystemExit("[S1] input_masks 是 None —— mask 提示没进 batch，检查 data_misc/collator")

    ft = bd.find_targets[0]
    print(f"  find_targets     : segments={tuple(ft.segments.shape)} "
          f"{ft.segments.dtype}  前景={int(ft.segments.sum())}")

    m = fi.input_masks.float()
    in_ratio = float(m.mean())
    gt_ratio = float(ft.segments.float().mean())
    print(f"  mask_in 前景比   : {in_ratio:.4f}")
    print(f"  mask_gt 前景比   : {gt_ratio:.4f}")
    if in_ratio <= 0.0:
        raise SystemExit("[S1] 整批 mask_in 全空 —— 几何提示等于没给")

    return ds, items, collate_fn_api


# ----------------------------------------------------------------------
# S2 模型
# ----------------------------------------------------------------------
def stage2_model(cfg, args) -> Tuple[Any, Dict[str, Any]]:
    _h("S2  模型")
    import torch
    from hydra.utils import instantiate

    t0 = time.time()
    model = instantiate(cfg.trainer.model)
    print(f"  build 用时 {time.time() - t0:.1f}s")

    total = sum(p.numel() for p in model.parameters())
    trainable_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    n_train = sum(p.numel() for _, p in trainable_params)
    print(f"  总参数   {total / 1e6:9.2f} M")
    print(f"  可训练   {n_train / 1e6:9.4f} M  （{len(trainable_params)} 个张量）")

    # 几百个 adapter 张量，逐条打印会刷屏，按来源分组汇总
    groups: Dict[str, List[float]] = {}
    for n, p in trainable_params:
        if "mask_encoder" in n:
            g = "geometry_encoder.mask_encoder"
        elif n.startswith("transformer.decoder.layers"):
            g = "decoder.layers.*.adapter"
        elif n.startswith("transformer.encoder"):
            g = "transformer.encoder.adapter"
        elif "mask_predictor_adapter" in n:
            g = "segmentation_head.mask_predictor_adapter*"
        elif n.startswith("backbone.language_backbone"):
            g = "backbone.language_backbone.adapter"
        elif n.startswith("backbone.text"):
            g = "backbone.text.adapter  <-- 前向不用"
        elif n.startswith("backbone.vision_backbone"):
            g = "backbone.vision_backbone  <-- 不该出现"
        else:
            g = n.split(".")[0]
        slot = groups.setdefault(g, [0, 0])
        slot[0] += 1
        slot[1] += p.numel()
    print("  可训练参数分组：")
    for g, (cnt, numel) in sorted(groups.items(), key=lambda kv: -kv[1][1]):
        print(f"    {g:<46} {cnt:4d} 个张量  {numel / 1e6:8.4f} M")

    geo = model.geometry_encoder
    enc = getattr(geo, "mask_encoder", None)
    if enc is None:
        raise SystemExit("[S2] geometry_encoder.mask_encoder 是 None —— enable_mask_prompt 没生效")
    ds = enc.mask_downsampler
    stride = int(cfg.trainer.model.get("mask_total_stride", 16))
    interp = getattr(ds, "interpol_size", None)
    n_conv = sum(1 for m in ds.modules() if isinstance(m, torch.nn.Conv2d))
    grid = (interp[0] // stride) if interp else None
    print(f"  mask_encoder     : {type(enc).__name__}")
    print(f"  mask_downsampler : {type(ds).__name__}  "
          f"stride={stride}  interp={interp}  conv层={n_conv}")
    if grid:
        print(f"  mask token 网格  : {grid}x{grid} = {grid * grid} 个 token"
              f"（输入 288，每 token 覆盖原图 {1008 / grid:.0f}px）")
    if not any("mask_encoder" in n for n, _ in trainable_params):
        raise SystemExit("[S2] mask_encoder 没被解冻 —— TRAINABLE_KEYWORDS 里漏了")

    info = {
        "total_params_m": round(total / 1e6, 3),
        "trainable_params_m": round(n_train / 1e6, 4),
        "trainable_tensors": len(trainable_params),
        "trainable_groups_m": {g: round(v[1] / 1e6, 4) for g, v in groups.items()},
        "mask_downsampler": type(ds).__name__,
        "mask_total_stride": stride,
        "mask_interp_size": interp,
        "mask_grid": grid,
        "mask_tokens": (grid * grid) if grid else None,
    }

    # ---- 冗余子模块自检 ----
    # _replace_text_encoder 把新编码器挂到 model.backbone.text，但 SAM3VLBackbone
    # 前向用的是 self.language_backbone。若两者不是同一个对象，text 就是一份
    # 永不参与前向的死重量（还占着可训练参数与优化器状态）。
    bb = model.backbone
    text_mod = getattr(bb, "text", None)
    lang_mod = getattr(bb, "language_backbone", None)
    orphan = None
    if text_mod is not None and text_mod is not lang_mod:
        p_cnt = sum(p.numel() for p in text_mod.parameters())
        t_cnt = sum(p.numel() for p in text_mod.parameters() if p.requires_grad)
        orphan = {
            "attr": "backbone.text",
            "params_m": round(p_cnt / 1e6, 3),
            "trainable_m": round(t_cnt / 1e6, 3),
            "note": "前向只用 backbone.language_backbone，这份是死重量",
        }
        print()
        print(f"  [warn] 发现冗余模块 backbone.text：{p_cnt / 1e6:.1f}M 参数"
              f"（其中可训练 {t_cnt / 1e6:.1f}M），前向不会经过它。")
        print(f"         修复：model_builder._replace_text_encoder 里的赋值目标应该是")
        print(f"         model.backbone.language_backbone（或删掉这个多余实例）。")
        print(f"         不修也能训（find_unused_parameters=True 会兜住），"
              f"但每卡多占约 {p_cnt * 4 / 1024 ** 3:.1f}GB 权重 + "
              f"{p_cnt * 8 / 1024 ** 3:.1f}GB 优化器状态。")
    info["orphan_text_encoder"] = orphan
    return model, info


# ----------------------------------------------------------------------
# 前向 / loss 公共封装
# ----------------------------------------------------------------------
def run_forward(model, loss_fn, items, collate, inst_stage, device, amp_dtype):
    """一次前向 + loss。返回 (core_loss, loss_items, out, batch)。"""
    import torch

    from sam3.model.utils.misc import copy_data_to_device

    batch = collate(items, "all", with_seg_masks=True)
    key, bd = next(iter(batch.items()))
    bd = copy_data_to_device(bd, device, non_blocking=False)

    use_amp = amp_dtype is not None and device.type == "cuda"
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        out = model(bd, inst_stage)
        targets = [model.back_convert(x) for x in bd.find_targets]
        loss_dict = loss_fn(out, targets, None)

    loss_dict = dict(loss_dict)
    core = loss_dict.pop("core_loss", None)
    if core is None:
        raise SystemExit("[forward] loss 里没有 core_loss，Sam3LossWrapper 版本对不上")
    return core, {k: float(v.detach()) for k, v in loss_dict.items()}, out, bd


def stage3_forward(model, loss_fn, items, collate, cfg, args, device, amp_dtype) -> Dict[str, Any]:
    _h("S3  前向 + loss")
    import torch

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.time()
    core, loss_items, out, bd = run_forward(
        model, loss_fn, items, collate, cfg.trainer.inst_stage, device, amp_dtype
    )
    t_fwd = time.time() - t0

    print(f"  前向用时 {t_fwd:.2f}s")
    print("  find_stages 结构：")
    print("    " + _describe_structure(out).replace("\n", "\n    "))

    hit = _first_with_masks(out)
    pred_shape = tuple(hit["pred_masks"].shape) if hit else None
    print(f"  pred_masks       : {pred_shape}")
    if "pred_logits" in (hit or {}):
        print(f"  pred_logits      : {tuple(hit['pred_logits'].shape)}")

    print(f"  core_loss        : {float(core):.4f}")
    for k, v in loss_items.items():
        print(f"    {k:<28} {v:12.4f}")

    finite = bool(torch.isfinite(core).all())
    bad = [k for k, v in loss_items.items() if not torch.isfinite(torch.tensor(v))]
    print(f"  finite           : {finite}" + (f"  非有限项={bad}" if bad else ""))
    if not finite:
        raise SystemExit("[S3] core_loss 非有限 —— 先查 lr / mask 取值 / AMP")

    info = {
        "forward_seconds": round(t_fwd, 2),
        "core_loss": float(core),
        "loss_items": loss_items,
        "pred_masks_shape": pred_shape,
        "finite": finite,
    }
    if device.type == "cuda":
        info["peak_mem_gib"] = round(torch.cuda.max_memory_allocated(device) / 1024 ** 3, 2)
        print(f"  显存峰值         : {info['peak_mem_gib']} GiB")
    return info, core, out, bd


# ----------------------------------------------------------------------
# S4 反向 + 梯度
# ----------------------------------------------------------------------
def stage4_backward(model, core, device) -> Dict[str, Any]:
    _h("S4  反向 + 梯度")
    import torch

    model.zero_grad(set_to_none=True)
    core.backward()

    rows = []
    frozen_with_grad = []
    for name, p in model.named_parameters():
        g = p.grad
        if p.requires_grad:
            gn = float(g.norm()) if g is not None else None
            rows.append((name, p.numel(), gn))
        elif g is not None:
            frozen_with_grad.append(name)

    nonzero = [r for r in rows if r[2] is not None and r[2] > 0]
    none_grad = [r[0] for r in rows if r[2] is None]
    print(f"  可训练张量 {len(rows)} 个，有非零梯度 {len(nonzero)} 个，grad=None {len(none_grad)} 个")
    print("  grad norm 明细（按从大到小，前 15）：")
    for name, numel, gn in sorted(rows, key=lambda r: -(r[2] or 0))[:15]:
        print(f"    {name:<70} {numel / 1e3:8.1f}k  |g|={0.0 if gn is None else gn:.3e}")

    mask_rows = [r for r in rows if "mask_encoder" in r[0]]
    mask_gn = sum((r[2] or 0.0) for r in mask_rows)
    print(f"  mask_encoder     : {len(mask_rows)} 个张量，梯度范数合计 {mask_gn:.3e}")
    if mask_gn <= 0:
        raise SystemExit(
            "[S4] mask_encoder 梯度为 0 —— 上游把 mask token 丢了，或 loss 与 mask 分支无关"
        )
    if frozen_with_grad:
        raise SystemExit(f"[S4] 冻结参数拿到了梯度：{frozen_with_grad[:3]}")
    if none_grad:
        print(f"  [warn] 以下可训练张量这次没有梯度（可能该分支本步未参与）：{none_grad[:5]}")

    return {
        "trainable_tensors": len(rows),
        "nonzero_grad_tensors": len(nonzero),
        "none_grad_tensors": none_grad,
        "mask_encoder_grad_norm": mask_gn,
        "frozen_with_grad": frozen_with_grad,
    }


# ----------------------------------------------------------------------
# S5 N 步优化
# ----------------------------------------------------------------------
def stage5_opt_steps(model, loss_fn, items, collate, cfg, args, device, amp_dtype) -> Dict[str, Any]:
    _h(f"S5  优化 {args.steps} 步（单批，看 loss 能不能降）")
    import torch

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    model.train()
    hist = []
    t0 = time.time()
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        core, loss_items, _, _ = run_forward(
            model, loss_fn, items, collate, cfg.trainer.inst_stage, device, amp_dtype
        )
        core.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1e9))
        opt.step()
        hist.append(float(core))
        print(f"  step {step + 1}/{args.steps}  loss={float(core):.4f}  |g|={gn:.3e}")
    dt = time.time() - t0
    print(f"  总用时 {dt:.1f}s（{dt / max(1, args.steps):.2f}s/step）")
    if len(hist) >= 2:
        trend = "下降" if hist[-1] < hist[0] else "未下降"
        print(f"  loss {hist[0]:.4f} -> {hist[-1]:.4f}  {trend}")
    return {
        "steps": args.steps,
        "lr": args.lr,
        "loss_history": hist,
        "seconds_per_step": round(dt / max(1, args.steps), 2),
    }


# ----------------------------------------------------------------------
# S6 反事实探针
# ----------------------------------------------------------------------
def _prob_map(out) -> Optional[Any]:
    """把 pred_masks 压成 [B, H, W] 的"最自信响应"概率图。

    不依赖 pred_logits 选 query：对 query 维取 max，等价于"这张图里模型最确信的
    那块响应"。两组用同一规则，比较依然公平。
    """
    import torch
    import torch.nn.functional as F

    hit = _first_with_masks(out)
    if hit is None:
        return None
    m = hit["pred_masks"].float().sigmoid()
    if m.ndim == 5:      # [B, Q, M, H, W]
        m = m.amax(dim=(1, 2))
    elif m.ndim == 4:    # [B, Q, H, W]
        m = m.amax(dim=1)
    elif m.ndim == 3:    # [B, H, W]
        pass
    else:
        return None
    m = F.interpolate(m[:, None], size=(288, 288), mode="bilinear",
                      align_corners=False)[:, 0]
    return m


def _target_to_288(bd):
    """从 batch 里取整批 GT 与 mask_in，统一到 288x288。"""
    import torch
    import torch.nn.functional as F

    ft = bd.find_targets[0]
    gt = ft.segments.float()
    if gt.ndim == 3:      # [B, H, W]
        gt = gt[:, None]
    elif gt.ndim == 4:    # [B, N, H, W] -> 取第一个物体
        gt = gt[:, :1]
    gt = F.adaptive_avg_pool2d(gt, (288, 288))[:, 0] > 0.5

    m = bd.find_inputs[0].input_masks.float()
    if m.ndim == 4:       # [B, 1, 288, 288]
        m = m[:, 0]
    m = F.interpolate(m[:, None], size=(288, 288), mode="nearest")[:, 0] > 0.5
    return gt, m


def stage6_counterfactual(model, cfg, args, device, amp_dtype) -> Dict[str, Any]:
    _h(f"S6  反事实探针（{args.counterfactual_num} 对）")
    print("  A 组：mask_in + 修正指令 -> GT       B 组：同一 mask_in + 'keep it as it is' -> mask_in")
    print("  两组共用确定性 transform，图像与 mask 逐像素相同，差异只来自指令。")

    from sam3.train.data.collator import collate_fn_api

    # 必须关掉 dropout：否则两组的差异里混入随机失活，指标会虚高
    model.eval()

    res = int(cfg.scratch.resolution)
    tf = fixed_transforms(res)
    ds_a = build_dataset(cfg, args, args.split, training=False, cf_ratio=0.0, fixed_transforms=tf)
    ds_b = build_dataset(cfg, args, args.split, training=False, cf_ratio=1.0, fixed_transforms=tf)
    n = min(args.counterfactual_num, len(ds_a), len(ds_b))

    items_a = [ds_a[i] for i in range(n)]
    items_b = [ds_b[i] for i in range(n)]

    def fwd(items):
        batch = collate_fn_api(items, "all", with_seg_masks=True)
        _, bd = next(iter(batch.items()))
        from sam3.model.utils.misc import copy_data_to_device
        bd = copy_data_to_device(bd, device, non_blocking=False)
        import torch
        use_amp = amp_dtype is not None and device.type == "cuda"
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model(bd, cfg.trainer.inst_stage)
        return out, bd

    out_a, bd_a = fwd(items_a)
    out_b, bd_b = fwd(items_b)

    pa, pb = _prob_map(out_a), _prob_map(out_b)
    if pa is None or pb is None:
        print("  [warn] 取不到 pred_masks，跳过敏度指标")
        return {"skipped": "pred_masks not found"}

    gt_a, in_a = _target_to_288(bd_a)
    gt_b, in_b = _target_to_288(bd_b)

    effect = float((pa - pb).abs().mean())
    same_input = float((in_a.float() - in_b.float()).abs().mean())

    ba, bb = pa > 0.5, pb > 0.5
    metrics = {
        "pairs": n,
        "input_identical": round(same_input, 6),
        "instruction_effect": round(effect, 6),
        "iou_A_pred_vs_gt": round(_mask_iou(ba, gt_a), 4),
        "iou_B_pred_vs_cfgt": round(_mask_iou(bb, in_b), 4),
        "iou_B_pred_vs_gt": round(_mask_iou(bb, gt_a), 4),
        "iou_pred_A_vs_B": round(_mask_iou(ba, bb), 4),
        "gt_equals_maskin_ratio": round(_mask_iou(gt_a, in_a), 4),
    }
    print(f"  输入一致性        : {metrics['input_identical']}（0 = 两组看到完全相同的 mask）")
    print(f"  instruction_effect: {metrics['instruction_effect']}")
    print(f"  iou A_pred vs GT  : {metrics['iou_A_pred_vs_gt']}")
    print(f"  iou B_pred vs cfGT: {metrics['iou_B_pred_vs_cfgt']}  （cfGT = mask_in）")
    print(f"  iou B_pred vs GT  : {metrics['iou_B_pred_vs_gt']}  （越高 = 越像无视指令）")
    print(f"  iou pred A vs B   : {metrics['iou_pred_A_vs_B']}")

    if effect < 0.002:
        print("  => 指令目前几乎没有作用（训练前预期的基线）。训练后重跑本段，看它是否上升。")
    else:
        print("  => 输出已经随指令变化。")
    if metrics["input_identical"] > 1e-6:
        print("  [warn] 两组输入不一致，指标可疑：检查 fixed_transforms 是否被随机化")
    return metrics


# ----------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="Stage1 开训前验证")
    ap.add_argument("--config", default="configs/sam3i/corrective_s1",
                    help="Hydra config 名（相对 sam3/train/）")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--num", type=int, default=2, help="S1/S3/S4/S5 用的样本数 = batch size")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--amp", default="bf16", choices=["bf16", "fp32"],
                    help="与训练一致用 bf16；排查 NaN 时切 fp32")
    ap.add_argument("--steps", type=int, default=3, help="S5 优化步数，0 = 跳过")
    ap.add_argument("--lr", type=float, default=1e-3, help="只用于 S5 的探针学习率")
    ap.add_argument("--counterfactual-num", type=int, default=4,
                    help="S6 的反事实配对数，0 = 跳过")
    ap.add_argument("--skip-forward", action="store_true", help="只跑 S0-S2，不建 batch 上模型")
    ap.add_argument("--skip-model", action="store_true", help="只跑 S0-S1")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--img-root", default=None)
    ap.add_argument("--ckpt", default=None, help="覆盖 SAM3I_CKPT")
    ap.add_argument("--mask-encoder", default=None, help="覆盖 SAM3I_MASK_ENCODER")
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, "reports", "verify_forward.json"))
    return ap.parse_args()


def main():
    args = parse_args()

    # 环境变量必须在 hydra compose 之前设置（配置里用 ${oc.env:...}）
    if args.ckpt:
        os.environ["SAM3I_CKPT"] = os.path.abspath(args.ckpt)
    if args.mask_encoder:
        os.environ["SAM3I_MASK_ENCODER"] = os.path.abspath(args.mask_encoder)
    if args.data_root:
        os.environ["STAGE1_ROOT"] = os.path.abspath(args.data_root)

    # 配置里的 ./assets 与 ../checkpoints 都以 sam3/ 为基准（train.sh 也 cd 到这里）
    args.out = os.path.abspath(args.out)  # 必须在 chdir 之前定锚，否则会写到 sam3/reports
    os.chdir(SAM3_ROOT)

    # 数据根目录不再在这里定死：--data-root 已通过 STAGE1_ROOT 影响 hydra 配置，
    # 真正的路径在 compose 之后从 cfg.paths 解析（见下方 [paths] 日志）。
    # 以前这里写死 "data_r3_v2"，导致 yaml 切到 v3 后脚本仍静默读旧数据。

    import torch
    from hydra import compose, initialize_config_module
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from sam3.train.utils.train_utils import register_omegaconf_resolvers

    register_omegaconf_resolvers()
    with initialize_config_module("sam3.train", version_base="1.2"):
        cfg = compose(config_name=args.config)

    # 数据路径以配置为准：yaml 里 paths.stage1_ann_root / stage1_img_root 指向
    # 哪里，这里就读哪里（当前是 data_r3_v3 / images_v3）。--img-root 显式给出时优先。
    args.data_root = os.path.abspath(str(cfg.paths.stage1_ann_root))
    args.img_root = os.path.abspath(
        args.img_root or os.environ.get("STAGE1_IMG_ROOT") or str(cfg.paths.stage1_img_root)
    )
    print(f"  [paths] ann={args.data_root}  img={args.img_root}")

    report: Dict[str, Any] = {
        "config": args.config,
        "split": args.split,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    try:
        report["S0_env"] = stage0_env(cfg, args)
        ds, items, collate = stage1_data(cfg, args)
        report["S1_data"] = {"len": len(ds), "batch": args.num}
        if args.skip_model:
            _finish(report, args)
            return
        if args.skip_forward:
            model, minfo = stage2_model(cfg, args)
            report["S2_model"] = minfo
            _finish(report, args)
            return

        device = torch.device(
            "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()))
            else "cpu"
        )
        print(f"\n[device] {device}")

        model, minfo = stage2_model(cfg, args)
        report["S2_model"] = minfo
        model.train()

        # loss 的 global 归一化会 all_reduce，没有 dist group 会直接抛错。
        # 用 file:// 而不是 env:// 初始化：env:// 需要 MASTER_ADDR/MASTER_PORT，
        # 而直接 python 跑或 sbatch 跑时这两个变量不存在（只有 torchrun 才设）。
        import torch.distributed as dist
        if not dist.is_initialized():
            _store = os.path.join(
                tempfile.gettempdir(), f"sam3i_verify_store_{os.getpid()}"
            )
            if os.path.exists(_store):
                os.remove(_store)
            dist.init_process_group(
                backend="nccl" if device.type == "cuda" else "gloo",
                rank=0, world_size=1,
                init_method=f"file://{_store}",
            )
            print(f"[dist] 单进程 group 已初始化（world_size=1, init=file://{_store}）")

        loss_fn = instantiate(cfg.sam3i_datasets_train.loss).to(device)
        amp_dtype = torch.bfloat16 if args.amp == "bf16" else None

        fwd_info, core, out, bd = stage3_forward(
            model, loss_fn, items, collate, cfg, args, device, amp_dtype
        )
        report["S3_forward"] = fwd_info

        report["S4_backward"] = stage4_backward(model, core, device)
        del core, out, bd
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if args.steps > 0:
            report["S5_opt"] = stage5_opt_steps(
                model, loss_fn, items, collate, cfg, args, device, amp_dtype
            )
        else:
            print("\n[S5] steps=0，跳过")

        if args.counterfactual_num > 0:
            report["S6_counterfactual"] = stage6_counterfactual(model, cfg, args, device, amp_dtype)
        else:
            print("\n[S6] counterfactual_num=0，跳过")

        print()
        print("=" * 74)
        print("全部通过 —— 可以开训")
        print("=" * 74)
    except SystemExit as e:
        report["error"] = str(e)
        _finish(report, args)
        raise
    except Exception:
        report["error"] = traceback.format_exc()
        _finish(report, args)
        raise

    _finish(report, args)


def _finish(report: Dict[str, Any], args) -> None:
    report["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(_jsonable(report), f, ensure_ascii=False, indent=2)
    print(f"\n[report] {args.out}")


if __name__ == "__main__":
    main()
