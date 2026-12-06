#!/usr/bin/env python3
"""diagnose_val_loss.py -- 验证 trainer 的 val 到底用的是哪个 loss，以及修好之后能不能算。

背景（2026-11-25 定位）
-----------------------
``base.yaml`` 里 train / val 的 collate 用了不同的 ``dict_key``：

    scratch.collate_fn       dict_key: all              <- 训练 batch 的 key
    scratch.collate_fn_val   dict_key: sam3i_datasets   <- 验证 batch 的 key

而 ``trainer.loss`` 只有两个键：

    all      -> Sam3LossWrapper  （真 loss）
    default  -> DummyLoss        （写死返回 0 的占位符）

``trainer._find_loss(key)`` 在 key 找不到时退回 ``default``。于是 val 每一步都在
算 0，而且只有 core_loss 一个键，日志里连 loss_mask / loss_dice 都不会出现。

还有第二层问题（本脚本 B 组要验证的）
------------------------------------
``sam3_image.py:563``::

    if self.training or self.num_interactive_steps_val > 0:
        self._compute_matching(out, self.back_convert(find_target))

``num_interactive_steps_val`` 默认 0，``model_builder`` 也没暴露这个参数。所以
``model.eval()`` 时**根本不会算 matcher indices**，而 ``sam3_loss.py:126`` 是
``indices = out["indices"]``（硬取）。这意味着只把 DummyLoss 换成真 loss 会直接
KeyError —— 一行配置修复不够。

本脚本做 5 组对照（不改任何文件、不写配置）
-------------------------------------------
    A 现状       eval + _find_loss(batch_key)  -> 预期 DummyLoss，core = 0，无子项
    B 只修 loss  eval + trainer.loss.all，不补 indices -> 预期 KeyError
    C 补 indices eval + trainer.loss.all + 手动 _compute_matching -> 预期 core > 0
    D 对照       train + trainer.loss.all     -> 预期 core > 0（与探针 S3 一致）
    E 修配置     内存里把 collate_fn_val.dict_key 改成 all，重建 loader -> 看 batch key
                 与 _find_loss 选中谁（不做前向，由 C 已证明能算）

判据
----
    A: DummyLoss, core == 0.0000        -> 复现 bug
    B: 抛出 KeyError: 'indices'          -> 证明还要改模型代码
    C: Sam3LossWrapper, core > 0, 有 loss_mask/loss_dice -> 证明补 indices 就够了
    D: Sam3LossWrapper, core > 0        -> 排除"数据/模型算不出 loss"
    E: batch key = all, 选中 Sam3LossWrapper -> 证明配置改哪里

用法
----
    python scripts/diagnose_val_loss.py --ckpt ../checkpoints/checkpoint.pt

    # 集群（与训练并行，单卡，约 5 分钟）
    sbatch -p gpu -N1 --gres=gpu:1 -c 8 --mem=48G -t 00:30:00 \
        --wrap='H=$HOME/SAM3-I;PY=$HOME/miniconda3/envs/SAM3-I/bin/python;cd $H;mkdir -p reports;$PY scripts/diagnose_val_loss.py --ckpt $H/checkpoints/checkpoint.pt --out $H/reports/val_loss_diag.json'
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import traceback
from typing import Any, Dict, List, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
SAM3_ROOT = os.path.join(PROJECT_ROOT, "sam3")

if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

# 复用 verify_forward 的模型构建（它已处理 dist init、checkpoint 加载、冻结策略自检）
import verify_forward as VF  # noqa: E402


def _h(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def _short(v: Any, digits: int = 6) -> str:
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return str(v)


def parse_args():
    ap = argparse.ArgumentParser(description="诊断 val loss 恒为 0 的根因")
    ap.add_argument("--config", default="configs/sam3i/corrective_s1",
                    help="Hydra config 名（相对 sam3/train/）")
    ap.add_argument("--ckpt", default=None, help="覆盖 SAM3I_CKPT")
    ap.add_argument("--mask-encoder", default=None, help="覆盖 SAM3I_MASK_ENCODER")
    ap.add_argument("--data-root", default=None, help="覆盖 STAGE1_ROOT")
    ap.add_argument("--num", type=int, default=1, help="val batch 大小，默认 1（与训练一致）")
    ap.add_argument("--skip-train-mode", action="store_true", help="跳过 D 组（train 模式对照）")
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, "reports", "val_loss_diag.json"))
    return ap.parse_args()


# ----------------------------------------------------------------------
# forward + loss
# ----------------------------------------------------------------------
def flatten_out_dicts(out: Any) -> Tuple[List[Dict[str, Any]], List[Any]]:
    """把 forward 返回（SAM3Output 或 list of SAM3Output）摊平成每 step 的 dict 列表。"""
    from sam3.model.model_misc import SAM3Output

    dicts: List[Dict[str, Any]] = []
    objs: List[Any] = []

    if isinstance(out, SAM3Output):
        objs.append(out)
        for step_list in out.output:
            dicts.extend(step_list)
        return dicts, objs

    if isinstance(out, list):
        for o in out:
            if isinstance(o, SAM3Output):
                objs.append(o)
                for step_list in o.output:
                    dicts.extend(step_list)
            elif isinstance(o, dict):
                dicts.append(o)
        return dicts, objs

    if isinstance(out, dict):
        return [out], []

    return [], []


def run_once(model, loss_fn, bd, inst_stage, device, amp_dtype, patch_indices=False):
    """一次前向 + loss。返回 (loss_dict, patch_info)。patch_indices=True 时手工补 matcher。"""
    import torch

    from sam3.model.utils.misc import copy_data_to_device

    bd = copy_data_to_device(bd, device, non_blocking=False)

    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
            out = model(bd, inst_stage)
            targets = [model.back_convert(x) for x in bd.find_targets]

            patch_info = {"requested": bool(patch_indices), "patched_steps": 0}
            if patch_indices:
                dicts, _ = flatten_out_dicts(out)
                for d in dicts:
                    if "indices" not in d:
                        model._compute_matching(d, targets[0])
                        patch_info["patched_steps"] += 1
                    # compute_loss 也会对 first_stage 单独算 loss，它同样需要 indices
                    fs = d.get("first_stage")
                    if isinstance(fs, dict) and "indices" not in fs:
                        model._compute_matching(fs, targets[0])
                        patch_info["patched_steps"] += 1

            loss_dict = loss_fn(out, targets, None)

    loss_dict = dict(loss_dict) if loss_dict else {}
    return {k: float(v.detach()) for k, v in loss_dict.items()}, patch_info


def pick_loss(loss_bank: Dict[str, Any], batch_key: str) -> Tuple[str, Any]:
    """复刻 trainer._find_loss 的语义：找不到就退到 default。"""
    if batch_key in loss_bank:
        return batch_key, loss_bank[batch_key]
    return "default", loss_bank["default"]


def main():
    args = parse_args()

    if args.ckpt:
        os.environ["SAM3I_CKPT"] = os.path.abspath(args.ckpt)
    if args.mask_encoder:
        os.environ["SAM3I_MASK_ENCODER"] = os.path.abspath(args.mask_encoder)
    if args.data_root:
        os.environ["STAGE1_ROOT"] = os.path.abspath(args.data_root)

    args.out = os.path.abspath(args.out)
    os.chdir(SAM3_ROOT)

    import torch
    from hydra import compose, initialize_config_module
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from sam3.train.utils.train_utils import register_omegaconf_resolvers

    report: Dict[str, Any] = {"config": args.config, "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}

    register_omegaconf_resolvers()
    with initialize_config_module("sam3.train", version_base="1.2"):
        cfg = compose(config_name=args.config)

    # ---------------------------------------------------------------- 配置核对
    _h("【0】配置层：loss 字典与 collate key")
    loss_bank = instantiate(cfg.trainer.loss, _convert_="all")
    bank_keys = list(loss_bank.keys())
    print(f"trainer.loss keys      : {bank_keys}")
    for k, v in loss_bank.items():
        print(f"  {k:<20} -> {type(v).__name__}")
    train_key_cfg = str(cfg.scratch.collate_fn.dict_key)
    val_key_cfg = str(cfg.scratch.collate_fn_val.dict_key)
    print(f"train collate dict_key : {train_key_cfg}")
    print(f"val   collate dict_key : {val_key_cfg}")

    cfg_report = {
        "loss_bank_keys": bank_keys,
        "loss_bank_types": {k: type(v).__name__ for k, v in loss_bank.items()},
        "train_dict_key": train_key_cfg,
        "val_dict_key": val_key_cfg,
    }

    # ---------------------------------------------------------------- 模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("[0] 需要 GPU：本脚本用于模拟 trainer 的 val 行为，请用 sbatch 提交到计算节点")

    _h("【1】构建模型（约 1 分钟）")
    model, minfo = VF.stage2_model(cfg, args)
    amp_dtype = torch.bfloat16
    inst_stage = str(cfg.trainer.inst_stage)
    print(f"inst_stage = {inst_stage!r}   num_interactive_steps_val = "
          f"{getattr(model, 'num_interactive_steps_val', 'N/A')}")

    # loss 的 global 归一化会 all_reduce，需要 dist group
    import torch.distributed as dist
    if not dist.is_initialized():
        store = os.path.join(tempfile.gettempdir(), f"sam3i_valdiag_{os.getpid()}")
        if os.path.exists(store):
            os.remove(store)
        dist.init_process_group(
            backend="nccl", rank=0, world_size=1, init_method=f"file://{store}"
        )
        print(f"[dist] 单进程 group 已初始化（world_size=1）")

    # ---------------------------------------------------------------- val loader
    _h("【2】按 trainer 的方式构建 val loader")
    val_ds = instantiate(cfg.trainer.data.val)
    print(f"val dataset 类型 : {type(val_ds).__name__}")
    print(f"val batch_size   : {getattr(val_ds, 'batch_size', 'N/A')}  "
          f"num_workers={getattr(val_ds, 'num_workers', 'N/A')}  "
          f"drop_last={getattr(val_ds, 'drop_last', 'N/A')}")

    loader = val_ds.get_loader(epoch=0)
    t0 = time.time()
    batch = next(iter(loader))
    print(f"取 1 个 batch 用时 {time.time() - t0:.1f}s")
    if not isinstance(batch, dict):
        raise SystemExit(f"[2] collate 应返回 dict，实际 {type(batch)}")

    batch_key, bd = next(iter(batch.items()))
    print(f">>> val batch key = {batch_key!r}")
    report["val_batch_key_configured"] = batch_key

    # 检查 collate 是否带 seg mask
    ft0 = bd.find_targets[0]
    print(f"find_targets.segments : {tuple(ft0.segments.shape)}  前景={int(ft0.segments.sum())}")
    print(f"find_inputs.input_masks: {None if getattr(bd.find_inputs[0], 'input_masks', None) is None else tuple(bd.find_inputs[0].input_masks.shape)}")

    # ---------------------------------------------------------------- A 组
    _h("【A】现状：eval + _find_loss(batch_key)")
    model.eval()
    picked_name, picked_fn = pick_loss(loss_bank, batch_key)
    print(f"_find_loss({batch_key!r}) -> {picked_name!r} : {type(picked_fn).__name__}")

    a_status = "OK"
    a_loss: Dict[str, Any] = {}
    try:
        a_loss, _ = run_once(model, picked_fn, bd, inst_stage, device, amp_dtype, patch_indices=False)
        print(f"core_loss = {_short(a_loss.get('core_loss'))}")
        print(f"全部键    = {list(a_loss.keys())}")
    except Exception as e:
        a_status = f"{type(e).__name__}: {e}"
        print(f"[A] 失败 -> {a_status}")
        traceback.print_exc()

    report["A_current"] = {
        "picked": picked_name,
        "picked_type": type(picked_fn).__name__,
        "status": a_status,
        "loss": a_loss,
    }

    # ---------------------------------------------------------------- B 组
    _h("【B】只把 loss 换成真的，eval 模式、不补 indices")
    b_status = "OK"
    b_loss: Dict[str, Any] = {}
    try:
        b_loss, _ = run_once(model, loss_bank["all"], bd, inst_stage, device, amp_dtype, patch_indices=False)
        print(f"core_loss = {_short(b_loss.get('core_loss'))}")
        print(f"全部键    = {list(b_loss.keys())}")
        print(">>> 没报错：说明 eval 下 out 里本来就有 indices，只需改配置")
    except Exception as e:
        b_status = f"{type(e).__name__}: {e}"
        print(f">>> [B] 抛出 {b_status}")
        print(">>> 这证明：只改 collate 的 dict_key 不够，eval 模式下没有 matcher indices，")
        print(">>> 必须先让 val 阶段也算 matching，否则 val 会直接崩。")

    report["B_real_loss_no_patch"] = {"status": b_status, "loss": b_loss}

    # ---------------------------------------------------------------- C 组
    _h("【C】eval + 真 loss + 手工补 matcher indices")
    c_status = "OK"
    c_loss: Dict[str, Any] = {}
    patch_info: Dict[str, Any] = {}
    try:
        c_loss, patch_info = run_once(model, loss_bank["all"], bd, inst_stage, device, amp_dtype, patch_indices=True)
        print(f"补了 {patch_info.get('patched_steps', 0)} 个 step 的 indices")
        print(f"core_loss = {_short(c_loss.get('core_loss'))}")
        for k, v in c_loss.items():
            print(f"  {k:<32} {_short(v)}")
    except Exception as e:
        c_status = f"{type(e).__name__}: {e}"
        print(f"[C] 失败 -> {c_status}")
        traceback.print_exc()

    report["C_real_loss_patched"] = {
        "status": c_status,
        "patched_steps": patch_info.get("patched_steps"),
        "loss": c_loss,
    }

    # ---------------------------------------------------------------- D 组
    d_status = "SKIPPED"
    d_loss: Dict[str, Any] = {}
    if not args.skip_train_mode:
        _h("【D】对照：train 模式 + 真 loss（与探针 S3 一致）")
        model.train()
        try:
            d_loss, _ = run_once(model, loss_bank["all"], bd, inst_stage, device, amp_dtype, patch_indices=False)
            d_status = "OK"
            print(f"core_loss = {_short(d_loss.get('core_loss'))}")
            print(f"全部键    = {list(d_loss.keys())}")
        except Exception as e:
            d_status = f"{type(e).__name__}: {e}"
            print(f"[D] 失败 -> {d_status}")
            traceback.print_exc()
        report["D_train_mode_real_loss"] = {"status": d_status, "loss": d_loss}
    else:
        report["D_train_mode_real_loss"] = {"status": "SKIPPED"}

    # ---------------------------------------------------------------- E 组
    _h("【E】模拟修复：内存里把 collate_fn_val.dict_key 改成 all，重建 loader")
    e_status = "SKIPPED"
    e_key = None
    e_pick = None
    orig_dict_key = str(cfg.scratch.collate_fn_val.dict_key)
    try:
        cfg.scratch.collate_fn_val.dict_key = "all"
        print(f"改后 val collate dict_key = {cfg.scratch.collate_fn_val.dict_key}")
        print(f"（trainer.data.val.collate_fn 跟随解析为 "
              f"{cfg.trainer.data.val.collate_fn.dict_key}）")

        val_ds2 = instantiate(cfg.trainer.data.val)
        loader2 = val_ds2.get_loader(epoch=0)
        batch2 = next(iter(loader2))
        e_key, _ = next(iter(batch2.items()))
        e_pick, e_fn = pick_loss(loss_bank, e_key)
        e_status = "OK"
        print(f">>> 重建后 val batch key = {e_key!r}")
        print(f">>> _find_loss({e_key!r}) -> {e_pick!r} : {type(e_fn).__name__}")
    except Exception as e:
        e_status = f"{type(e).__name__}: {e}"
        print(f"[E] 失败 -> {e_status}")
        print("    （E 只做逻辑验证，失败不影响 A/B/C/D 的结论）")
    finally:
        # 恢复，避免影响后续可能的用法（本脚本之后不再用 cfg 的 data 段）
        cfg.scratch.collate_fn_val.dict_key = orig_dict_key

    report["E_config_fix_simulated"] = {
        "status": e_status,
        "new_batch_key": e_key,
        "picked": e_pick,
    }

    # ---------------------------------------------------------------- 汇总
    _h("【结论】")
    a_ok = abs(float(a_loss.get("core_loss", -1) or 0)) < 1e-12 if a_status == "OK" else False
    b_ok = b_status == "OK"
    c_ok = c_status == "OK" and float(c_loss.get("core_loss", 0) or 0) > 0

    print(f"A 现状        : {a_status:<28} picked={picked_name:<12} core={_short(a_loss.get('core_loss'))}")
    print(f"B 只换 loss   : {b_status[:60]:<28} {'(需不只改配置)' if not b_ok else '(可直接改配置)'}")
    print(f"C 换 loss+补indices: {c_status[:60]:<24} core={_short(c_loss.get('core_loss'))}")
    print(f"D train 对照  : {d_status[:60]:<28} core={_short(d_loss.get('core_loss'))}")
    print(f"E 配置修复后  : {e_status[:60]:<28} batch_key={e_key!r} picked={e_pick!r}")
    print()
    if a_ok and not b_ok and c_ok:
        print(">>> 结论：① val 确实在调 DummyLoss（恒 0）；")
        print(">>>       ② 只改 collate 的 dict_key 会让 val 直接崩（eval 下没有 indices）；")
        print(">>>       ③ 需要在 val 阶段也计算 matcher，之后真 loss 可以正常算出非零值。")
    elif a_ok and b_ok:
        print(">>> 结论：val 在调 DummyLoss；只改 collate 的 dict_key 即可，无需动模型代码。")
    elif c_ok:
        print(">>> 结论：真 loss 能算出非零值，路径本身没问题。")
    else:
        print(">>> 结论：出现意外组合，请把上面的报错一起发回来。")

    report["verdict"] = {
        "A_dummy_loss_confirmed": a_ok,
        "B_needs_model_patch": not b_ok,
        "C_patched_works": c_ok,
    }
    report["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n[report] {args.out}")


if __name__ == "__main__":
    main()
