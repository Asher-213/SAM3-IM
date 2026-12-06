#!/usr/bin/env python3
"""
probe_mask_prompt.py -- 用 **mask** 作为几何提示（而不是 box）探测 SAM3-I

背景
----
SAM3 本体把 mask 当几何提示用的通路是现成的：

    Prompt.mask_embeddings  (N_mask x B x 1 x H x W)
        -> SequenceGeometryEncoder._encode_masks
        -> MaskEncoder(mask_downsampler + sine pos enc)
        -> H*W 个 prompt token，与 text token / box token 拼在一起进 encoder

但发布的 SAM3-I 把它整条剪掉了，三处同时缺失：

    1. model_builder._create_geometry_encoder() 构造时没传 mask_encoder -> None
    2. SequenceGeometryEncoder.forward 里 `masks is not None and self.mask_encoder is not None` 静默丢弃
    3. checkpoint 里 mask_encoder.* / mask_label_embed 的键数为 0

本脚本把 1/2 补回去（--enable_mask_prompt，模型代码里是 enable_mask_prompt=True），
用真实的 dense mask 重新做对比，并显式面对"3 权重缺失"这件事：
mask 分支的权重只能新初始化，所以脚本用三种初始化给出三个层次的判读：

    analytic  mask -> 面积池化 -> 广播到 256 通道。不含任何随机性，
              是"如果 mask 编码做到最好会怎样"的上界
    random    PyTorch 默认初始化，即"真实补通道"的现状
    zero      downsampler 全零，输出只剩位置编码 -> mask 的像素内容被彻底抹掉，
              这是"内容无关"的 null baseline

三档之间的差异 = mask 像素内容到底有没有进入模型。

用法
----
  D:/Miniconda/envs/sam3-I/python.exe scripts/probe_mask_prompt.py \
      --image "test/images_probe/xxx.png" \
      --checkpoint checkpoints/checkpoint.pt \
      --out_dir test/probe_mask

输出
----
  <out_dir>/probe_mask_report.json
  <out_dir>/MASK_<init>.png          每一档的 6 组叠加图
  <out_dir>/MASK_SUMMARY.png         跨档位关键组对比
"""

import argparse
import json
import os
import random
import sys
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
SAM3_PKG = os.path.join(PROJECT_ROOT, "sam3")
if SAM3_PKG not in sys.path:
    sys.path.insert(0, SAM3_PKG)

from sam3 import build_sam3_image_model
from sam3.eval.postprocessors import PostProcessImage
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


# ----------------------------------------------------------------------
# mask 分支的三种初始化
# ----------------------------------------------------------------------
class AnalyticMaskDownsampler(nn.Module):
    """不学习的 mask 编码器：面积池化到 18x18，再广播到 256 通道。

    这是"理想 mask 编码"的上界：token 里带的就是"哪里被选中"的低频形状，
    没有任何随机权重，也没有任何训练痕迹。
    """

    def __init__(self, out_dim: int = 256, out_size=(18, 18), scale: float = 8.0):
        super().__init__()
        self.out_dim = out_dim
        self.out_size = out_size
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.adaptive_avg_pool2d(x.float(), self.out_size)
        return (y * self.scale).expand(-1, self.out_dim, -1, -1)


def configure_mask_init(model, mode: str, patch_path: Optional[str] = None):
    """按 mode 设置 geometry_encoder.mask_encoder 的权重。

    四个档位，严格程度递增：

      analytic    手工实现的池化+放大，只用来看"理想形状编码"能不能被消费
      random      PyTorch 默认随机初始化
      zero        全零（mask 变成常量 -> 等价于没给）
      pretrained  从 SAM3 官方权重移植的 18 个**训练过的**张量
                  （tracker.maskmem_backbone.mask_downsampler）
                  —— 这是唯一能干净归因的档位：mask 通道处于"可用"状态，
                     若此时仍然无法执行修正指令，缺陷只能出在编辑能力上。
    """
    geo = model.geometry_encoder
    if geo.mask_encoder is None:
        raise RuntimeError("mask encoder 没有被构造，检查 enable_mask_prompt")

    if mode == "analytic":
        geo.mask_encoder.mask_downsampler = AnalyticMaskDownsampler()
    elif mode == "zero":
        for p in geo.mask_encoder.mask_downsampler.parameters():
            nn.init.zeros_(p)
    elif mode == "random":
        pass  # 保留 PyTorch 默认初始化
    elif mode == "pretrained":
        path = patch_path or os.path.join(
            PROJECT_ROOT, "checkpoints", "sam3_mask_encoder.pt")
        if not os.path.isfile(path):
            raise SystemExit(
                f"[error] 找不到 mask encoder 补丁 {path}\n"
                f"        先跑: python scripts/extract_sam3_mask_encoder.py "
                f"--sam3_pt sam3.pt --out {path}")
        blob = torch.load(path, map_location="cpu", weights_only=True)
        patch = blob.get("mask_encoder", blob)
        # 补丁里是完整键名（geometry_encoder.mask_encoder.mask_downsampler.*），
        # 而 load_state_dict 要的是模块内相对键（encoder.0.weight ...），先剥前缀
        pre = "geometry_encoder.mask_encoder.mask_downsampler."
        patch = {(k[len(pre):] if k.startswith(pre) else k): v
                 for k, v in patch.items()}
        sd = geo.mask_encoder.mask_downsampler.state_dict()
        missing = [k for k in sd if k not in patch]
        shape_bad = [k for k in sd
                     if k in patch and tuple(patch[k].shape) != tuple(sd[k].shape)]
        if missing or shape_bad:
            raise SystemExit(
                f"[error] 补丁与模型不匹配\n  missing={missing}\n  shape_bad={shape_bad}")
        geo.mask_encoder.mask_downsampler.load_state_dict(patch, strict=True)
        print(f"[mask_init] pretrained: loaded {len(patch)} tensors "
              f"({sum(v.numel() for v in patch.values())/1e3:.1f}k params) "
              f"from {os.path.basename(path)}")
    else:
        raise ValueError(f"unknown mask_init: {mode}")

    # mask_label_embed 在 SAM3 权重里不存在（detector 从未接过 mask 分支），
    # 除了 pretrained 之外一律置零，消除额外的随机性。
    # pretrained 档也置零：SAM3 的原生 mask 通道没有 label embedding，
    # 零向量最接近它的实际行为。
    if hasattr(geo, "mask_label_embed"):
        nn.init.zeros_(geo.mask_label_embed.weight)
    return geo.mask_encoder


def _align_module_dtype(model: nn.Module):
    """半精度推理时把算子输入对齐到权重 dtype（同 probe_edit_prompt.py）。"""

    def hook(module, args, kwargs):
        ref = None
        for p in module.parameters(recurse=False):
            if p.is_floating_point():
                ref = p.dtype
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
        if isinstance(m, (nn.Linear, nn.Conv2d, nn.LayerNorm,
                          nn.MultiheadAttention, nn.Embedding)):
            m.register_forward_pre_hook(hook, with_kwargs=True)
    return model


def build_transform(resolution=1008):
    return ComposeAPI(transforms=[
        RandomResizeAPI(sizes=resolution, max_size=resolution, square=True,
                        consistent_transform=True),
        ToTensorAPI(),
        NormalizeAPI(mean=DEFAULT_NORM["mean"], std=DEFAULT_NORM["std"]),
    ])


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union > 0 else 0.0


def recall_of(ref: np.ndarray, pred: np.ndarray) -> float:
    ref = ref > 0
    if ref.sum() == 0:
        return 0.0
    return float(np.logical_and(ref, pred > 0).sum() / ref.sum())


def px_delta_ratio(a: np.ndarray, b: np.ndarray) -> float:
    """两个 mask 的像素差异，用较大者归一化。0 = 完全相同。"""
    denom = max(1, max(a.sum(), b.sum()))
    return float(np.logical_xor(a > 0, b > 0).sum() / denom)


def overlay(image: Image.Image, masks) -> Image.Image:
    arr = np.array(image.convert("RGB")).astype(np.float32)
    for m, color, _ in masks:
        if m is None:
            continue
        m = m > 0
        for c in range(3):
            arr[..., c] = np.where(m, 0.45 * arr[..., c] + 0.55 * color[c], arr[..., c])
        edge = m ^ np.roll(m, 1, axis=0)
        edge = edge | (m ^ np.roll(m, 1, axis=1))
        for c in range(3):
            arr[..., c] = np.where(edge, float(color[c]), arr[..., c])
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


class MaskProber:
    def __init__(self, image_path, checkpoint, mask_init="random",
                 stage="1_1", resolution=1008, thresh=0.3, seed=1234,
                 mask_patch=None):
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
        self.mask_init = mask_init

        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)

        print(f"[build] checkpoint on CPU: {checkpoint}")
        self.model = build_sam3_image_model(
            bpe_path=DEFAULT_BPE if os.path.exists(DEFAULT_BPE) else None,
            checkpoint_path=checkpoint,
            eval_mode=True,
            enable_segmentation=True,
            device="cpu",
            load_from_HF=False,
            inst_stage=stage,
            adapter_config=DEFAULT_ADAPTER,
            enable_mask_prompt=True,
        )
        configure_mask_init(self.model, mask_init, patch_path=mask_patch)
        print(f"[build] mask_init = {mask_init}")

        self.model = self.model.to(torch.bfloat16)
        _align_module_dtype(self.model)
        self.model = self.model.cuda().eval()
        self.device = "cuda"
        self._grabbed = {}

    # ------------------------------------------------------------------
    def _capture_prompt(self):
        """抓一次 geometry encoder 输出的 mask token 数，证明通道真的被消费。"""
        def hook(module, args, kwargs, output):
            feats, mask = output
            self._grabbed["geo_tokens"] = int(feats.shape[0])
            self._grabbed["geo_token_dim"] = int(feats.shape[-1])

        self.model.geometry_encoder.register_forward_hook(hook, with_kwargs=True)

    def run(self, text: str, mask: Optional[np.ndarray] = None,
            box: Optional[List[float]] = None) -> np.ndarray:
        """单条 prompt 前向，返回原图分辨率的二值 mask。"""
        dp = Datapoint(
            find_queries=[],
            images=[SAMImage(data=self.pil, objects=[], size=[self.h, self.w])],
        )
        kwargs = {}
        if mask is not None:
            kwargs["input_mask"] = torch.from_numpy(mask.astype(np.float32))
        if box is not None:
            kwargs["input_bbox"] = torch.tensor([box], dtype=torch.float32)
            kwargs["input_bbox_label"] = torch.tensor([1], dtype=torch.int64)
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
        from sam3.model.utils.misc import copy_data_to_device
        batch = copy_data_to_device(batch, torch.device(self.device), non_blocking=False)

        with torch.autocast("cuda", dtype=torch.bfloat16), torch.inference_mode():
            out = self.model(batch, self.stage)

        processed = self.post.process_results(out, batch.find_metadatas)
        empty = np.zeros((self.h, self.w), dtype=np.uint8)
        if 0 not in processed or len(processed[0]["masks"]) == 0:
            return empty

        masks = processed[0]["masks"]
        scores = processed[0]["scores"]
        if isinstance(masks, torch.Tensor):
            masks = masks.float().cpu().numpy()
        if masks.ndim == 4:
            masks = masks[:, 0]
        if isinstance(scores, torch.Tensor):
            scores = scores.float().cpu().numpy()
        if not len(scores):
            return empty

        best = int(np.argmax(scores))
        m = (masks[best] > 0.5).astype(np.uint8)
        if m.shape != (self.h, self.w):
            m = np.array(Image.fromarray(m).resize((self.w, self.h), Image.NEAREST))
        return m

    # ------------------------------------------------------------------
    def run_all(self, out_dir: str, report_extra: Optional[Dict] = None):
        os.makedirs(out_dir, exist_ok=True)
        tag = self.mask_init
        report: Dict = {"image": self.image_path, "mask_init": tag,
                        "stage": self.stage, **(report_extra or {})}

        # ---------- L0 通道 ----------
        self._capture_prompt()
        print("[L0] reference masks from pure text ...")
        m_person = self.run("person")
        m_umbrella = self.run("umbrella")
        geo = self.model.geometry_encoder
        l0 = {
            "geometry_encoder_class": type(geo).__name__,
            "mask_encoder_attached": geo.mask_encoder is not None,
            "mask_encoder_class": type(geo.mask_encoder).__name__ if geo.mask_encoder else None,
            "add_mask_label": bool(getattr(geo, "add_mask_label", False)),
            "mask_downsampler_class": (
                type(geo.mask_encoder.mask_downsampler).__name__ if geo.mask_encoder else None
            ),
            "reference_person_px": int(m_person.sum()),
            "reference_umbrella_px": int(m_umbrella.sum()),
            "umbrella_inside_person_ratio": recall_of(m_umbrella, m_person),
        }
        report["L0_channel"] = l0
        print("[L0]", json.dumps(l0, ensure_ascii=False, indent=2))

        # 对照用 mask
        blank = np.zeros((self.h, self.w), dtype=np.uint8)
        blob = np.zeros((self.h, self.w), dtype=np.uint8)
        yy, xx = np.mgrid[0:self.h, 0:self.w]
        cy, cx = int(self.h * 0.30), int(self.w * 0.22)
        r = int(min(self.h, self.w) * 0.11)
        blob[((yy - cy) ** 2 + (xx - cx) ** 2) <= r * r] = 1

        # ---------- L1 mask 作为指代提示 ----------
        print("[L1] mask-as-prompt, referential ...")
        m_ref_mask_only = self.run("person", mask=m_person)
        m_ref_mask_plus_box = self.run("person", mask=m_person, box=_bbox(m_person))
        l1 = {
            "mask_only_iou_with_ref": iou(m_person, m_ref_mask_only),
            "mask_only_recall": recall_of(m_person, m_ref_mask_only),
            "mask_plus_box_iou_with_ref": iou(m_person, m_ref_mask_plus_box),
            "pred_px": int(m_ref_mask_only.sum()),
            "ref_px": int(m_person.sum()),
        }
        report["L1_mask_reference"] = l1
        print("[L1]", json.dumps(l1, ensure_ascii=False, indent=2))

        # ---------- L2 修正指令 ----------
        print("[L2] mask + edit instruction ...")
        probes = [
            ("A_mask_add",      "add the missed umbrella",    m_person, "人 mask + 加伞指令 ★核心"),
            ("B_mask_remove",   "remove the umbrella",        m_person, "人 mask + 删伞指令"),
            ("C_mask_noise",    "zzqq xxvv",                  m_person, "人 mask + 乱码"),
            ("D_mask_umbrella", "add the missed umbrella",    m_umbrella, "伞 mask + 加伞指令（已给出缺失物）"),
            ("E_mask_blank",    "add the missed umbrella",    blank,     "空 mask + 加伞指令（内容无关基线）"),
            ("F_mask_blob",     "add the missed umbrella",    blob,      "无关 blob mask + 加伞指令"),
            ("G_text_only",     "add the missed umbrella",    None,      "纯文本对照（无几何提示）"),
        ]
        l2 = {}
        layers = []
        saved = {}
        colors = {
            "A_mask_add": (255, 64, 64), "B_mask_remove": (0, 180, 220),
            "C_mask_noise": (128, 128, 128), "D_mask_umbrella": (64, 200, 120),
            "E_mask_blank": (255, 200, 0), "F_mask_blob": (160, 64, 255),
            "G_text_only": (255, 255, 255),
        }
        for name, text, m_in, desc in probes:
            m = self.run(text, mask=m_in)
            l2[name] = {
                "text": text,
                "mask": "person" if m_in is m_person else
                        "umbrella" if m_in is m_umbrella else
                        "blank" if m_in is blank else
                        "blob" if m_in is blob else None,
                "desc": desc,
                "pred_px": int(m.sum()),
                "recall_umbrella_in_pred": recall_of(m_umbrella, m),
                "recall_person_in_pred": recall_of(m_person, m),
                "iou_with_umbrella": iou(m_umbrella, m),
                "iou_with_person": iou(m_person, m),
            }
            print(f"  {name:16s} px={m.sum():7d}  R_umb={l2[name]['recall_umbrella_in_pred']:.3f}"
                  f"  R_per={l2[name]['recall_person_in_pred']:.3f}  IoU_umb={l2[name]['iou_with_umbrella']:.3f}")
            layers.append((m, colors[name], name))
            saved[name[0]] = m
            overlay(self.pil, [(m, colors[name], name)]).save(
                os.path.join(out_dir, f"MASK_{tag}_{name}.png"))

        report["L2_edit_instruction"] = l2

        # 注入提示里真正含有的 token 数（证明通道被消费）
        report["L0_channel"]["geo_prompt_tokens"] = self._grabbed.get("geo_tokens")

        # ---------- 判定 ----------
        a = l2["A_mask_add"]
        verdict = {
            "mask_channel_consumed": self._grabbed.get("geo_tokens") is not None
                                     and self._grabbed.get("geo_tokens", 0) > 10,
            "mask_preserves_reference": l1["mask_only_recall"] > 0.5,
            "A_added_umbrella": a["recall_umbrella_in_pred"] > 0.5,
            "A_vs_C_instruction_effect": abs(a["pred_px"] - l2["C_mask_noise"]["pred_px"])
                                         / max(1, a["pred_px"]),
            "A_vs_E_mask_content_effect": abs(a["pred_px"] - l2["E_mask_blank"]["pred_px"])
                                          / max(1, a["pred_px"]),
            "A_vs_G_geometry_effect": abs(a["pred_px"] - l2["G_text_only"]["pred_px"])
                                      / max(1, a["pred_px"]),
            "A_vs_D_same_behaviour": abs(a["recall_umbrella_in_pred"]
                                         - l2["D_mask_umbrella"]["recall_umbrella_in_pred"]),
        }
        report["verdict"] = verdict
        print("[verdict]", json.dumps(verdict, ensure_ascii=False, indent=2))

        overlay(self.pil, layers).save(os.path.join(out_dir, f"MASK_{tag}.png"))
        with open(os.path.join(out_dir, f"probe_mask_report_{tag}.json"), "w",
                  encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"[done] {tag} -> probe_mask_report_{tag}.json")

        # 返回可序列化的精简结果，供跨档位汇总
        return {
            "mask_init": tag,
            "verdict": verdict,
            "l1": l1,
            "l2": {k: {"pred_px": v["pred_px"],
                       "recall_umbrella_in_pred": v["recall_umbrella_in_pred"],
                       "recall_person_in_pred": v["recall_person_in_pred"]}
                   for k, v in l2.items()},
            "masks": {k: saved.get(k) for k in ("A", "E", "G")},
        }


def _bbox(mask: np.ndarray) -> Optional[List[float]]:
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def make_comparison(rows: List[Dict], image_path: str, out_path: str):
    """跨 mask_init 档位的关键组对比图。"""
    keys = [("A", "mask=person + add umbrella"),
            ("E", "mask=blank  + add umbrella"),
            ("G", "no mask     + add umbrella")]
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 20)
    except Exception:  # noqa: BLE001
        font = ImageFont.load_default()

    tw, th = 420, 280
    ncol = len(keys)
    nrow = len(rows)
    canvas = Image.new("RGB", (tw * ncol, (th + 30) * nrow + 60), "white")
    dr = ImageDraw.Draw(canvas)
    dr.text((8, 8), "mask prompt 跨初始化对比（同一张图、同一句指令）", fill="black", font=font)

    ref_img = Image.open(image_path).convert("RGB")
    for r, row in enumerate(rows):
        for c, (k, label) in enumerate(keys):
            x, y = c * tw, 60 + r * (th + 30)
            m = row["masks"].get(k)
            vis = overlay(ref_img, [(m, (255, 64, 64), k)]) if m is not None else ref_img
            canvas.paste(vis.resize((tw, th)), (x, y))
            txt = f"{row['mask_init']:8s} | {label}"
            dr.rectangle([x, y + th, x + tw, y + th + 30], fill="black")
            dr.text((x + 5, y + th + 4), txt, fill="white", font=font)
    canvas.save(out_path)
    print(f"[vis] {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out_dir", default="test/probe_mask")
    ap.add_argument("--mask_init", default="all",
                    help="random|zero|analytic|pretrained|all "
                         "(all = 前三档；加 pretrained 需显式指定)")
    ap.add_argument("--mask_patch", default=None,
                    help="pretrained 档的补丁路径，默认 checkpoints/sam3_mask_encoder.pt")
    ap.add_argument("--stage", default="1_1")
    ap.add_argument("--resolution", type=int, default=1008)
    ap.add_argument("--thresh", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 先扫一遍 checkpoint，把"mask 分支权重为 0"这件事记成硬证据
    sd = torch.load(args.checkpoint, map_location="meta", mmap=True, weights_only=True)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    ckpt_keys = list(sd.keys())
    mask_branch_keys = [k for k in ckpt_keys if "mask_encoder" in k or "mask_label_embed" in k]
    del sd
    extra = {
        "checkpoint": args.checkpoint,
        "checkpoint_total_keys": len(ckpt_keys),
        "checkpoint_mask_branch_keys": len(mask_branch_keys),
        "checkpoint_mask_branch_examples": mask_branch_keys[:8],
    }
    print(f"[ckpt] {len(ckpt_keys)} keys, mask-branch keys = {len(mask_branch_keys)}")

    modes = ["analytic", "random", "zero"] if args.mask_init == "all" else [args.mask_init]
    rows = []
    for mode in modes:
        prober = MaskProber(args.image, args.checkpoint, mask_init=mode,
                            stage=args.stage, resolution=args.resolution,
                            thresh=args.thresh, seed=args.seed,
                            mask_patch=args.mask_patch)
        rows.append(prober.run_all(args.out_dir, report_extra=extra))
        del prober
        torch.cuda.empty_cache()

    make_comparison(rows, args.image, os.path.join(args.out_dir, "MASK_SUMMARY.png"))

    with open(os.path.join(args.out_dir, "probe_mask_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump([{k: v for k, v in r.items() if k != "masks"} for r in rows], f,
                  ensure_ascii=False, indent=2)
    print(f"[done] summary -> {os.path.join(args.out_dir, 'probe_mask_summary.json')}")


if __name__ == "__main__":
    main()
