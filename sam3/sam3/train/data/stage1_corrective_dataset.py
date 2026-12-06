# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
"""Stage1 修正分割数据集：jsonl -> Datapoint，不落 COCO JSON。

为什么要有这个类
----------------
Stage1 的数据是 ``data_r3_v2/*.jsonl``：一行 = 一条记录，内含 1~3 个 ``rounds``。
每个 round 是一条独立训练样本::

    (image, instruction, prev_mask=mask_in) -> gt_mask=mask_gt

若先转成 COCO instances JSON 再走原生 loader，会多出一个与原数据同量级的
中间文件，而且转换脚本一旦字段错位极难定位。这里改为**在内存里就地构造**
``load_queries()`` 需要的四个 dict，从而：

* 不产生中间文件；
* 父类以下的全部管线原样复用 —— ``DecodeRle`` / ``RandomResizeAPI`` /
  ``PadToSizeAPI`` / ``NormalizeAPI``（含 mask 同步变换）、``FindQueryLoaded``、
  ``Datapoint``、``collate_fn_api``、trainer、匈牙利匹配与 loss；
* 只覆写 ``_load_datapoint``。父类在该方法上写着
  "A separate method for easy overriding in subclasses."，这是官方留的口子。

契约（与 ref.py 对齐的部分）
----------------------------
* ``rounds`` 展开成独立样本。各轮之间没有因果链（实测 ``mask_in(t)`` 与
  ``mask_gt(t-1)`` 相等的次数为 0/470），拆开不丢信息，也避免了多轮共享同一个
  prompt memory 造成的指代歧义。
* ``skip_rollback=True`` 默认剔除 ROLLBACK。这类指令引用不存在的历史轮次
  （"undo that"），Stage1 没有记忆，留下只会教出"看到 undo 就不动"的错误反应。
* IDENT 保留，是有效的"不许动"负样本。
* mask 保持 0/1，**不做 ±32 pseudo-logits**。SAM3 的几何通道
  （``geometry_encoders.MaskEncoder``）直接进卷积、没有 sigmoid，喂极端值会把
  特征打飞。

反事实样本（counterfactual）
----------------------------
``counterfactual_ratio > 0`` 时，按比例把样本改写成"同一张图、同一个
``mask_in``，但指令换成 'keep it as it is'、GT 换成 ``mask_in`` 本身"。

它的用途是**探针**，不是主力训练数据：

* 原始样本 ``(IN, 'the car came out thinner', GT)`` 教模型"该动哪里";
* 反事实样本 ``(IN, 'keep it as it is', IN)`` 教模型"不该动时别动"。

两者共用同一个 ``mask_in``，所以配对起来就能测出"输出是否真的随指令变化"。
若模型在反事实指令下仍然输出原 GT，说明它只是在补全/纠错，没有读指令。
训练默认关闭（0.0）；验证时把两个 split 一个设 0、一个设 1.0，按 index 天然配对。

内存
----
train.jsonl 约 65MB。若整份 ``json.loads`` 进内存，Python 对象会膨胀 3~5 倍，
再乘 ``num_workers`` 会吃掉数 GB。因此这里只预扫描出**每行的字节偏移**和
``(line_idx, round_idx)``，真正取样本时 seek 到那行再解析，并用一个小 LRU
挡住同一条记录的连续访问。
"""

from __future__ import annotations

import json
import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image as PILImage
from pycocotools import mask as mask_util

from sam3.train.data.sam3_image_dataset import Sam3ImageDataset


def _rle_to_bytes(rle: Dict[str, Any]) -> Dict[str, Any]:
    """COCO 压缩 RLE 的 ``counts`` 在 jsonl 里是 ASCII 字符串，pycocotools 要 bytes。"""
    out = dict(rle)
    if isinstance(out.get("counts"), str):
        out["counts"] = out["counts"].encode("utf-8")
    return out


def _mask_bbox_norm(rle: Dict[str, Any], h: int, w: int) -> List[float]:
    """RLE -> 归一化 [x, y, w, h]（0~1）。

    ``load_queries`` 会对这个框做 ``bbox[:, 0::2].mul_(w)``，所以**必须**是归一化
    的 xywh；直接给 COCO 的像素值会让框跑到图外，匈牙利匹配全乱。
    """
    xywh = mask_util.toBbox(_rle_to_bytes(rle))
    x, y, bw, bh = (float(v) for v in xywh)
    return [
        min(max(x / w, 0.0), 1.0),
        min(max(y / h, 0.0), 1.0),
        min(max(bw / w, 0.0), 1.0 - min(max(x / w, 0.0), 1.0)),
        min(max(bh / h, 0.0), 1.0 - min(max(y / h, 0.0), 1.0)),
    ]


class Stage1CorrectiveDataset(Sam3ImageDataset):
    """jsonl 直读的修正分割数据集，产出 ``Datapoint``。

    参数中除 ``max_rounds`` / ``skip_rollback`` / ``text_template`` / ``cache_size``
    外，其余与 ``Sam3ImageDataset`` 同名同义，便于在 Hydra 配置里直接替换
    ``_target_``。

    Args:
        img_folder: 图片根目录。jsonl 里 ``image`` 形如 ``train2017/xxx.jpg``，
            与本目录 ``os.path.join`` 后构成完整路径。
        ann_file: ``*.jsonl`` 路径。
        max_rounds: 每条记录最多取前几个 round。
        skip_rollback: 是否剔除 ROLLBACK 轮次（默认 True）。
        text_template: 文本 prompt 模板，可用 ``{concept}`` / ``{instruction}``。
        cache_size: 行缓存上限（条）。
    """

    def __init__(
        self,
        img_folder: str,
        ann_file: str,
        transforms=None,
        load_segmentation: bool = True,
        max_ann_per_img: int = 500000,
        multiplier: int = 1,
        training: bool = True,
        max_train_queries: int = 50000,
        max_val_queries: int = 50000,
        use_caching: bool = False,
        limit_ids: Optional[int] = None,
        fix_fname: bool = False,
        max_rounds: int = 3,
        skip_rollback: bool = True,
        text_template: str = "{concept}. {instruction}",
        counterfactual_ratio: float = 0.0,
        counterfactual_template: str = "{concept}. keep it exactly as it is",
        cache_size: int = 64,
        **kwargs,
    ) -> None:
        if not os.path.isfile(ann_file):
            raise FileNotFoundError(f"Stage1 jsonl 不存在: {ann_file}")

        self.ann_file_jsonl = ann_file
        self._max_rounds = max_rounds
        self._skip_rollback = skip_rollback
        self._text_template = text_template
        self._cf_ratio = float(counterfactual_ratio)
        self._cf_template = counterfactual_template
        self._cache_size = max(1, cache_size)
        self._cache: Dict[int, Dict[str, Any]] = {}

        # 预扫描：只留偏移，不把记录留在内存里。必须在 super().__init__ 之前完成，
        # 因为父类会调用 set_sharded_annotation_file() 来建立 self.ids。
        self._offsets, self._samples, self._n_skipped = self._scan(
            ann_file, max_rounds, skip_rollback, limit_ids
        )

        super().__init__(
            img_folder=img_folder,
            ann_file=ann_file,  # 仅用于日志/报错，不会被当作 COCO 读
            transforms=transforms,
            max_ann_per_img=max_ann_per_img,
            multiplier=multiplier,
            training=training,
            load_segmentation=load_segmentation,
            max_train_queries=max_train_queries,
            max_val_queries=max_val_queries,
            use_caching=use_caching,
            fix_fname=fix_fname,
            **kwargs,
        )

        print(
            f"[stage1] {os.path.basename(ann_file)}: "
            f"{len(self._offsets)} 条记录 -> {len(self._samples)} 个训练样本"
            f"（剔除 ROLLBACK {self._n_skipped} 轮，max_rounds={max_rounds}）"
        )

    # ------------------------------------------------------------------
    # 建立索引：绕过 COCO 文件
    # ------------------------------------------------------------------
    @staticmethod
    def _scan(
        ann_file: str,
        max_rounds: int,
        skip_rollback: bool,
        limit_ids: Optional[int],
    ) -> Tuple[List[int], List[Tuple[int, int]], int]:
        offsets: List[int] = []
        samples: List[Tuple[int, int]] = []
        n_skipped = 0
        n_records = 0
        pos = 0
        with open(ann_file, "rb") as f:
            for raw in f:
                start = pos
                pos += len(raw)
                if not raw.strip():
                    continue
                if limit_ids is not None and n_records >= limit_ids:
                    break
                rec = json.loads(raw.decode("utf-8"))
                rounds = (rec.get("rounds") or [])[:max_rounds]
                line_idx = len(offsets)
                offsets.append(start)
                for qi, r in enumerate(rounds):
                    if skip_rollback and r.get("instr_op") == "ROLLBACK":
                        n_skipped += 1
                        continue
                    samples.append((line_idx, qi))
                n_records += 1
        return offsets, samples, n_skipped

    def set_sharded_annotation_file(self, data_epoch: int):
        """覆写父类：不读 COCO 文件，直接用展开后的样本数建索引。

        父类实现会 ``assert g_pathmgr.isfile(self.annFile)`` 并把 ``self.coco``
        加载起来；本数据集两份都不需要，``self.coco`` 保持 None。
        """
        self.ids = torch.arange(len(self._samples), dtype=torch.long)

    def __len__(self) -> int:
        return len(self._samples)

    # ------------------------------------------------------------------
    # 取一条记录（带小缓存）
    # ------------------------------------------------------------------
    def _get_record(self, line_idx: int) -> Dict[str, Any]:
        rec = self._cache.get(line_idx)
        if rec is not None:
            return rec
        with open(self.ann_file_jsonl, "rb") as f:
            f.seek(self._offsets[line_idx])
            rec = json.loads(f.readline().decode("utf-8"))
        if len(self._cache) >= self._cache_size:
            self._cache.clear()
        self._cache[line_idx] = rec
        return rec

    # ------------------------------------------------------------------
    # 核心：就地构造 load_queries 需要的四个 dict
    # ------------------------------------------------------------------
    def _load_datapoint(self, index: int):
        line_idx, round_idx = self._samples[index]
        rec = self._get_record(line_idx)
        rnd = rec["rounds"][round_idx]

        rel_path = rec["image"]
        path = os.path.join(self.root, rel_path)
        with open(path, "rb") as f:
            pil = PILImage.open(f).convert("RGB")
        w, h = pil.size

        pil_images = [(0, pil)]
        # original_img_id 是必需的：load_queries 读它时只 catch ValueError，
        # 缺 key 会直接抛 KeyError。训练态下该值会被置 -1，填 0 即可。
        img_metadata = [{"id": 0, "file_name": rel_path, "original_img_id": 0}]

        concept = rec.get("concept_display") or rec.get("concept") or ""
        instruction = rnd.get("instruction", "")

        # 反事实：同一 mask_in，指令换成"保持原样"，GT 也换成 mask_in。
        # 只在 counterfactual_ratio > 0 时启用（训练默认 0，验证探针设 1.0）。
        is_cf = self._cf_ratio > 0.0 and random.random() < self._cf_ratio
        if is_cf:
            gt_rle = rnd["mask_in"]
            text = self._cf_template.format(concept=concept, instruction=instruction)
        else:
            gt_rle = rnd["mask_gt"]
            text = self._text_template.format(concept=concept, instruction=instruction)

        # ---- 文本必须是字典，不能是字符串 ----
        # find_text_batch 的元素在前向里按 inst_stage 取键：
        #   1_1 → x['simple_query']（sam3_image.py:636）
        #   1_2 → x['complex_query']（:639）
        #   3   → 三者都用（:656-712）
        # 而 load_queries 会把 inst_query_text 原样当作 query_text 存进
        # FindQueryLoaded（sam3_image_dataset.py:440-442），collator 再原样收进
        # find_text_batch（collator.py:217-218）。所以这里传字符串会在
        # random.choice(x['simple_query']) 处 TypeError: string indices must be integers。
        # Stage1 的指令挂在 simple_query 上；complex_query 给同一句，方便以后接 1_2。
        text_dict = {
            "concept": [concept],
            "simple_query": [text],
            "complex_query": [text],
        }

        bbox = _mask_bbox_norm(gt_rle, h, w)
        annotations = [
            {
                "id": 0,
                "image_id": 0,
                "bbox": bbox,
                "area": bbox[2] * bbox[3],
                "segmentation": gt_rle,  # 交由 DecodeRle 懒解码
                "object_id": -1,
                "frame_index": -1,
                "is_crowd": False,
                "source": "",
            }
        ]

        queries = [
            {
                "id": 0,
                "image_id": 0,
                "inst_query_text": text_dict,
                "query_text": text,
                # 几何提示：残缺 mask。父类 materialize_mask_prompt 支持 RLE dict。
                "input_mask": rnd["mask_in"],
                "object_ids_output": [0],
                "is_exhaustive": True,
                "is_pixel_exhaustive": True,
                "query_processing_order": 0,
            }
        ]

        return self.load_queries(pil_images, annotations, queries, img_metadata)
