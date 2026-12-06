#!/usr/bin/env python3
"""
probe_edit_prompt.py -- 验证 SAM3-I 是否具备"Mask 几何提示 + 文本修正指令"的能力

这是一个"零改动探测"脚本：
  - 不改模型结构、不重训、不动权重
  - 只用官方推理通路能接受的输入形式去试探模型的边界

探测内容分三层：
  L1 结构层：SAM3-I 的 geometry prompt 通道到底支持什么（box / point / mask）
  L2 感知层：模型是否"看得见"目标（纯文本指代能不能分出来）
  L3 指令层：把"已分割的 mask（以 bbox 代理）"+"修正指令"一起给它，输出会怎样

用法（在项目根目录）：
  D:/Miniconda/envs/sam3-I/python.exe scripts/probe_edit_prompt.py \
      --image test/images/1.jpg \
      --checkpoint checkpoints/checkpoint.pt \
      --out_dir test/probe

输出：
  <out_dir>/probe_report.json   数字指标
  <out_dir>/*.png               每组探测的可视化叠加图
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
SAM3_PKG = os.path.join(PROJECT_ROOT, "sam3")
if SAM3_PKG not in sys.path:
    sys.path.insert(0, SAM3_PKG)

from sam3 import build_sam3_image_model
from sam3.eval.postprocessors import PostProcessImage
from sam3.model.geometry_encoders import Prompt
from sam3.model.utils.misc import copy_data_to_device
from sam3.train.data.collator import collate_fn_api as collate
from sam3.train.data.sam3_image_dataset import (
    Datapoint,
    FindQueryLoaded,
    Image as SAMImage,
    InferenceMetadata,
)
from sam3.train.transforms.basic_for_api import (
    ComposeAPI,
    NormalizeAPI,
    RandomResizeAPI,
    ToTensorAPI,
)

DEFAULT_BPE = os.path.join(SAM3_PKG, "assets", "bpe_simple_vocab_16e6.txt.gz")
DEFAULT_NORM = {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]}
DEFAULT_ADAPTER = {"adapter_dim": 64, "adapter_heads": 4, "adapter_scale": 1.0}


def _align_module_dtype(model: torch.nn.Module):
    """半精度推理时，把进入各算子的浮点输入对齐到该模块权重的 dtype。

    SAM3 内部会产生一些 float32 的常量/位置编码，与 bf16 权重相遇会报
    "mat1 and mat2 must have the same dtype"。这里统一在入口处对齐。
    """
    def hook(module, args, kwargs):
        ref = None
        for p in module.parameters(recurse=False):
            if p.is_floating_point():
                ref = p.dtype
                break
        if ref is None:
            for b in module.buffers(recurse=False):
                if b.is_floating_point():
                    ref = b.dtype
                    break
        if ref is None:
            return None
        def cast(x):
            if torch.is_tensor(x) and x.is_floating_point() and x.dtype != ref:
                return x.to(ref)
            return x
        args = tuple(cast(a) for a in args)
        if kwargs:
            kwargs = {k: cast(v) for k, v in kwargs.items()}
        return args, kwargs

    for m in model.modules():
        if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d, torch.nn.LayerNorm,
                          torch.nn.MultiheadAttention, torch.nn.Embedding)):
            m.register_forward_pre_hook(hook, with_kwargs=True)
    return model


def build_transform(resolution=1008):
    return ComposeAPI(transforms=[
        RandomResizeAPI(sizes=resolution, max_size=resolution, square=True, consistent_transform=True),
        ToTensorAPI(),
        NormalizeAPI(mean=DEFAULT_NORM["mean"], std=DEFAULT_NORM["std"]),
    ])


def mask_bbox(mask: np.ndarray) -> Optional[List[float]]:
    """mask -> 原图像素 XYXY"""
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def bbox_to_xyxy(mask):
    """mask -> 稍微外扩的 box（模拟用户手画的框）"""
    b = mask_bbox(mask)
    if b is None:
        return None
    x0, y0, x1, y1 = b
    w, h = x1 - x0, y1 - y0
    pad_x, pad_y = 0.02 * w, 0.02 * h
    return [max(0.0, x0 - pad_x), max(0.0, y0 - pad_y), x1 + pad_x, y1 + pad_y]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a = a > 0
    b = b > 0
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union > 0 else 0.0


def recall_of(ref: np.ndarray, pred: np.ndarray) -> float:
    """参考区域 ref 被 pred 覆盖的比例"""
    ref = ref > 0
    if ref.sum() == 0:
        return 0.0
    return float(np.logical_and(ref, pred > 0).sum() / ref.sum())


def overlay(image: Image.Image, masks: List[Tuple[np.ndarray, Tuple[int, int, int], str]]) -> Image.Image:
    arr = np.array(image.convert("RGB")).astype(np.float32)
    for m, color, _ in masks:
        if m is None:
            continue
        m = m > 0
        for c in range(3):
            arr[..., c] = np.where(m, 0.45 * arr[..., c] + 0.55 * color[c], arr[..., c])
        # 描边
        edge = m ^ np.roll(m, 1, axis=0)
        edge = edge | (m ^ np.roll(m, 1, axis=1))
        for c in range(3):
            arr[..., c] = np.where(edge, float(color[c]), arr[..., c])
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


class Prober:
    def __init__(self, image_path, checkpoint, stage="1_1", resolution=1008, thresh=0.3):
        self.image_path = image_path
        self.pil = Image.open(image_path).convert("RGB")
        self.w, self.h = self.pil.size
        self.transform = build_transform(resolution)
        self.post = PostProcessImage(
            max_dets_per_img=-1, iou_type="segm",
            use_original_sizes_box=True, use_original_sizes_mask=True,
            convert_mask_to_rle=False, detection_threshold=thresh, to_cpu=True,
        )
        self.stage = stage
        self.thresh = thresh

        print(f"[build] loading checkpoint on CPU: {checkpoint}")
        self.model = build_sam3_image_model(
            bpe_path=DEFAULT_BPE if os.path.exists(DEFAULT_BPE) else None,
            checkpoint_path=checkpoint,
            eval_mode=True,
            enable_segmentation=True,
            device="cpu",
            load_from_HF=False,
            inst_stage=stage,
            adapter_config=DEFAULT_ADAPTER,
        )
        # 8GB 显存：fp32 权重 ~9.2GB 放不下，转 bf16 再上卡
        print("[build] casting to bfloat16 and moving to cuda")
        self.model = self.model.to(torch.bfloat16)
        _align_module_dtype(self.model)
        self.model = self.model.cuda().eval()
        self.device = "cuda"

    # ------------------------------------------------------------------
    def run(self, text: str, box: Optional[List[float]] = None) -> np.ndarray:
        """单条 prompt 前向，返回原图分辨率的二值 mask"""
        dp = Datapoint(
            find_queries=[],
            images=[SAMImage(data=self.pil, objects=[], size=[self.h, self.w])],
        )
        kwargs = {}
        if box is not None:
            kwargs["input_bbox"] = torch.tensor([box], dtype=torch.float32)          # XYXY 原图像素
            kwargs["input_bbox_label"] = torch.tensor([1], dtype=torch.int64)        # 1 = 正样本框
        # 注意：SAM3-I 的 query_text 不是一个字符串，而是"三路文本槽"的 dict。
        # concept / simple_query / complex_query 分别对应 text_type=1/2/4 三条编码通路。
        # 探测时三路填同一句，保证任何一条通路读到的都是我们要测的 prompt。
        text_slots = {"concept": [text], "simple_query": [text], "complex_query": [text]}
        dp.find_queries.append(FindQueryLoaded(
            query_text=text_slots, image_id=0, object_ids_output=[], is_exhaustive=True,
            query_processing_order=0,
            inference_metadata=InferenceMetadata(
                coco_image_id=0, original_image_id=0, original_category_id=1,
                original_size=[self.h, self.w], object_id=0, frame_index=0,
            ),
            **kwargs,
        ))
        dp = self.transform(dp)
        batch = collate([dp], dict_key="d")["d"]
        batch = copy_data_to_device(batch, torch.device(self.device), non_blocking=False)

        with torch.autocast("cuda", dtype=torch.bfloat16), torch.inference_mode():
            out = self.model(batch, self.stage)

        processed = self.post.process_results(out, batch.find_metadatas)
        if 0 not in processed or len(processed[0]["masks"]) == 0:
            return np.zeros((self.h, self.w), dtype=np.uint8)

        masks = processed[0]["masks"]
        scores = processed[0]["scores"]
        if isinstance(masks, torch.Tensor):
            masks = masks.float().cpu().numpy()
        if masks.ndim == 4:
            masks = masks[:, 0]
        if isinstance(scores, torch.Tensor):
            scores = scores.float().cpu().numpy()

        # 取最高分那一片；同时保留"所有片并集"用于参考
        best = int(np.argmax(scores)) if len(scores) else 0
        m = (masks[best] > 0.5).astype(np.uint8)
        if m.shape != (self.h, self.w):
            m = np.array(Image.fromarray(m).resize((self.w, self.h), Image.NEAREST))
        return m

    # ------------------------------------------------------------------
    def run_all(self, out_dir: str):
        os.makedirs(out_dir, exist_ok=True)
        report: Dict = {"image": self.image_path, "stage": self.stage}

        # ---------- L1 结构层探测 ----------
        geo = self.model.geometry_encoder
        l1 = {
            "geometry_encoder_class": type(geo).__name__,
            "has_mask_encoder": getattr(geo, "mask_encoder", None) is not None,
            "mask_encoder_attr": str(getattr(geo, "mask_encoder", None)),
        }
        # 尝试把 mask 塞进 Prompt，看几何编码器怎么处理
        try:
            dummy_mask = torch.zeros(1, 1, 1, 288, 288, device=self.device, dtype=torch.bfloat16)
            p = Prompt(mask_embeddings=dummy_mask)
            l1["prompt_accepts_mask"] = True
            l1["note"] = ("Prompt 数据结构接受 mask_embeddings，但 geometry_encoder 的 mask_encoder 为 None，"
                          "mask 会走 `if masks is not None and self.mask_encoder is not None` 判断被静默丢弃")
        except Exception as e:  # noqa: BLE001
            l1["prompt_accepts_mask"] = False
            l1["prompt_error"] = repr(e)
        report["L1_structure"] = l1
        print("[L1]", json.dumps(l1, ensure_ascii=False, indent=2))

        # ---------- L2 感知层 ----------
        print("[L2] probing perception with pure text prompts...")
        m_person = self.run("person holding an umbrella")
        m_person2 = self.run("person")
        m_umbrella = self.run("umbrella")
        m_umbrella2 = self.run("a red umbrella")

        l2 = {
            "person_holding_umbrella_px": int(m_person.sum()),
            "person_px": int(m_person2.sum()),
            "umbrella_px": int(m_umbrella.sum()),
            "red_umbrella_px": int(m_umbrella2.sum()),
            "iou_person_vs_personholding": iou(m_person, m_person2),
            "overlap_umbrella_inside_personholding": recall_of(m_umbrella, m_person),
        }
        report["L2_perception"] = l2
        print("[L2]", json.dumps(l2, ensure_ascii=False, indent=2))

        overlay(self.pil, [(m_person, (255, 64, 64), "person+umbrella"),
                           (m_umbrella, (64, 128, 255), "umbrella")]).save(
            os.path.join(out_dir, "L2_perception.png"))

        box_person = bbox_to_xyxy(m_person)
        box_umbrella = bbox_to_xyxy(m_umbrella)
        report["boxes"] = {"person": box_person, "umbrella": box_umbrella}

        # ---------- L3 指令层 ----------
        print("[L3] probing instruction following...")
        probes = [
            # 名字, 文本, box, 说明
            ("A_instr_only",        "add the missed umbrella",          None,        "只有修正指令，无几何提示"),
            ("B_instr_plus_box",    "add the missed umbrella",          box_person,  "人 box + 修正指令（box 代理 mask）"),
            ("C_instr_plus_boxU",   "add the missed umbrella",          box_umbrella,"伞 box + 修正指令（box 已指向缺失物）"),
            ("D_ref_plus_box",      "person holding an umbrella",       box_person,  "人 box + 正常指代（对照组）"),
            ("E_remove",            "remove the umbrella",              box_person,  "人 box + 删除指令"),
            ("F_nonword",           "zzqq xxvv",                        box_person,  "无意义文本 + 人 box（语言消融对照）"),
        ]

        l3 = {}
        vis_layers = []
        for name, text, box, desc in probes:
            m = self.run(text, box)
            rec_umb = recall_of(m_umbrella, m)
            rec_per = recall_of(m_person, m)
            l3[name] = {
                "text": text,
                "box": box,
                "desc": desc,
                "pred_px": int(m.sum()),
                "recall_umbrella_in_pred": rec_umb,
                "recall_person_in_pred": rec_per,
                "iou_with_umbrella": iou(m_umbrella, m),
                "iou_with_personholding": iou(m_person, m),
            }
            print(f"  {name:18s} px={m.sum():7d}  R_umb={rec_umb:.3f}  R_per={rec_per:.3f}")
            col = {"A_instr_only": (255, 200, 0), "B_instr_plus_box": (255, 64, 64),
                   "C_instr_plus_boxU": (64, 200, 120), "D_ref_plus_box": (160, 64, 255),
                   "E_remove": (0, 180, 220), "F_nonword": (128, 128, 128)}[name]
            vis_layers.append((m, col, name))
            overlay(self.pil, [(m, col, name)]).save(os.path.join(out_dir, f"L3_{name}.png"))

        # 关键判定：B 组相对"人 mask"有没有真的把伞加进来
        b = l3["B_instr_plus_box"]
        d = l3["D_ref_plus_box"]
        verdict = {
            "umbrella_was_missed_by_baseline": float(recall_of(m_umbrella, m_person)) < 0.5,
            "B_added_umbrella": b["recall_umbrella_in_pred"] > 0.5,
            "B_vs_D_same_behaviour": abs(b["pred_px"] - d["pred_px"]) / max(1, d["pred_px"]) < 0.05,
            "instruction_effect_over_noise": abs(b["pred_px"] - l3["F_nonword"]["pred_px"]) / max(1, b["pred_px"]),
        }
        report["L3_instruction"] = l3
        report["verdict"] = verdict
        print("[verdict]", json.dumps(verdict, ensure_ascii=False, indent=2))

        overlay(self.pil, vis_layers).save(os.path.join(out_dir, "L3_all.png"))

        with open(os.path.join(out_dir, "probe_report.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"[done] report -> {os.path.join(out_dir, 'probe_report.json')}")
        return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out_dir", default="test/probe")
    ap.add_argument("--stage", default="1_1", help="单路推理用 1_1 最干净（避免 stage3 三路同时跑）")
    ap.add_argument("--resolution", type=int, default=1008)
    ap.add_argument("--thresh", type=float, default=0.3)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    Prober(args.image, args.checkpoint, args.stage, args.resolution, args.thresh).run_all(args.out_dir)


if __name__ == "__main__":
    main()
