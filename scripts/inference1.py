
#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""
SAM3-I Inference Script
=======================

Performs batched inference on multiple GPUs using COCO-style JSON annotations.

Supports:
    - concept
    - simple
    - complex
    - stage3

Outputs:
    1. COCO-style RLE predictions JSON
    2. Optional visualization images

Example:
    python scripts/inference.py \
        --json_path /path/to/sam3i_val.json \
        --image_root /path/to/images/ \
        --output_path ./predictions.json \
        --checkpoint_path /path/to/checkpoint.pt \
        --categories simple \
        --batch_size 32 \
        --gpus 0,1,2,3 \
        --vis_dir ./visualizations \
        --vis_alpha 0.45 \
        --save_individual_masks

Visualization output:
    visualizations/
        xxx_xxx_simple_query_0_overlay.png
        xxx_xxx_simple_query_0_mask_0.png
        xxx_xxx_simple_query_0_mask_1.png
        ...

The JSON output format remains compatible with the original script:

{
    "annotation_id": ...,
    "image_id": ...,
    "file_name": ...,
    "prompt": ...,
    "prompt_type": ...,
    "predictions": [
        {
            "rle": {...},
            "score": ...
        }
    ]
}
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import torch
import torch.multiprocessing as mp
from PIL import Image, ImageDraw
from pycocotools import mask as mask_utils
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


# ============================================================================
# Project path initialization
# ============================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
SAM3_PKG = os.path.join(PROJECT_ROOT, "sam3")

if SAM3_PKG not in sys.path:
    sys.path.insert(0, SAM3_PKG)


import sam3
from sam3 import build_sam3_image_model
from sam3.eval.postprocessors import PostProcessImage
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


# ============================================================================
# Paths and constants
# ============================================================================

DEFAULT_BPE = os.path.join(
    SAM3_PKG,
    "assets",
    "bpe_simple_vocab_16e6.txt.gz",
)

DEFAULT_CHECKPOINT = os.environ.get("CHECKPOINT", None)


CATEGORY_TO_STAGE = {
    "concept": "0_0",
    "simple": "1_1",
    "complex": "1_2",
    "stage3": "3",
}


DEFAULT_RESOLUTION = 1008

DEFAULT_NORM = {
    "mean": [0.5, 0.5, 0.5],
    "std": [0.5, 0.5, 0.5],
}

DEFAULT_ADAPTER = {
    "adapter_dim": 64,
    "adapter_heads": 4,
    "adapter_scale": 1.0,
}


# ============================================================================
# Utility functions
# ============================================================================

def setup_torch():
    """
    Enable TF32 acceleration on supported NVIDIA GPUs.
    """
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def mask_to_rle(mask: np.ndarray) -> Dict[str, Any]:
    """
    Convert a binary mask to COCO RLE format.

    Args:
        mask: [H, W] binary mask.

    Returns:
        COCO RLE dictionary.
    """
    if mask.ndim == 3:
        mask = mask.squeeze(0)

    assert mask.ndim == 2

    rle = mask_utils.encode(
        np.asfortranarray(mask.astype(np.uint8))
    )

    if isinstance(rle, list):
        rle = rle[0]

    if isinstance(rle["counts"], bytes):
        rle["counts"] = rle["counts"].decode("utf-8")

    return {
        "size": list(rle["size"]),
        "counts": rle["counts"],
    }


def build_transform(
    resolution=DEFAULT_RESOLUTION,
    norm=None,
):
    """
    Build image transformation pipeline for inference.
    """
    norm = norm or DEFAULT_NORM

    return ComposeAPI(
        transforms=[
            RandomResizeAPI(
                sizes=resolution,
                max_size=resolution,
                square=True,
                consistent_transform=False,
            ),
            ToTensorAPI(),
            NormalizeAPI(
                mean=norm["mean"],
                std=norm["std"],
            ),
        ]
    )


# ============================================================================
# Visualization
# ============================================================================

def resize_masks_to_original_size(
    masks: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """
    Resize predicted masks to original image size if necessary.

    Args:
        masks: [N, H, W]
        width: Original image width.
        height: Original image height.

    Returns:
        Masks with shape [N, height, width].
    """

    if masks.ndim == 2:
        masks = masks[None]

    if masks.shape[1] == height and masks.shape[2] == width:
        return masks.astype(bool)

    resized_masks = []

    for mask in masks:
        mask_img = Image.fromarray(
            (mask.astype(np.uint8) * 255)
        )

        mask_img = mask_img.resize(
            (width, height),
            Image.Resampling.NEAREST,
        )

        resized_masks.append(
            np.asarray(mask_img) > 127
        )

    if len(resized_masks) == 0:
        return np.empty(
            (0, height, width),
            dtype=bool,
        )

    return np.stack(
        resized_masks,
        axis=0,
    )


def get_mask_boundary(mask: np.ndarray) -> np.ndarray:
    """
    Get a one-pixel-ish boundary of a binary mask.

    Args:
        mask: [H, W] bool array.

    Returns:
        [H, W] bool boundary.
    """

    mask = mask.astype(bool)

    boundary = np.zeros_like(mask, dtype=bool)

    # Vertical boundaries
    boundary[:-1, :] |= (
        mask[:-1, :] != mask[1:, :]
    )

    boundary[1:, :] |= (
        mask[:-1, :] != mask[1:, :]
    )

    # Horizontal boundaries
    boundary[:, :-1] |= (
        mask[:, :-1] != mask[:, 1:]
    )

    boundary[:, 1:] |= (
        mask[:, :-1] != mask[:, 1:]
    )

    # Only keep boundaries that are adjacent to foreground.
    boundary &= (
        mask
        | np.roll(mask, 1, axis=0)
        | np.roll(mask, -1, axis=0)
        | np.roll(mask, 1, axis=1)
        | np.roll(mask, -1, axis=1)
    )

    return boundary


def visualize_predictions(
    image_path: str,
    masks: np.ndarray,
    scores: np.ndarray,
    output_dir: str,
    annotation_id: int,
    image_id: int,
    prompt_type: str,
    alpha: float = 0.45,
    save_individual_masks: bool = False,
):
    """
    Save visualization of segmentation predictions.

    Visualization contains:
        - Original image
        - Semi-transparent colored masks
        - Mask boundaries
        - Prediction index
        - Confidence score

    Args:
        image_path:
            Path to original image.

        masks:
            Binary masks, shape [N, H, W].

        scores:
            Confidence scores, shape [N].

        output_dir:
            Directory where visualizations are saved.

        annotation_id:
            Annotation ID.

        image_id:
            Image ID.

        prompt_type:
            Prompt type.

        alpha:
            Mask transparency.

        save_individual_masks:
            Save individual binary masks.
    """

    os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------------
    # Load original image
    # ------------------------------------------------------------------------

    image = Image.open(image_path).convert("RGB")

    original_width, original_height = image.size

    # ------------------------------------------------------------------------
    # Convert input arrays
    # ------------------------------------------------------------------------

    if isinstance(masks, torch.Tensor):
        masks = masks.detach().cpu().numpy()

    if isinstance(scores, torch.Tensor):
        scores = scores.detach().cpu().numpy()

    masks = np.asarray(masks)
    scores = np.asarray(scores)

    if masks.ndim == 2:
        masks = masks[None]

    if masks.ndim == 4:
        masks = masks.squeeze(1)

    if masks.size == 0:
        masks = np.empty(
            (0, original_height, original_width),
            dtype=bool,
        )

    # ------------------------------------------------------------------------
    # Convert probability masks to binary masks
    # ------------------------------------------------------------------------

    if masks.dtype != np.bool_:
        masks = masks > 0.5

    # ------------------------------------------------------------------------
    # Resize to original image resolution
    # ------------------------------------------------------------------------

    masks = resize_masks_to_original_size(
        masks,
        original_width,
        original_height,
    )

    # ------------------------------------------------------------------------
    # Ensure alpha is valid
    # ------------------------------------------------------------------------

    alpha = float(alpha)
    alpha = max(0.0, min(1.0, alpha))

    # ------------------------------------------------------------------------
    # Colors
    #
    # We deliberately use a fixed color palette so the same prediction
    # ordering gets visually consistent colors.
    # ------------------------------------------------------------------------

    colors = [
        (255, 0, 0),        # red
        (0, 255, 0),        # green
        (0, 128, 255),      # blue
        (255, 165, 0),      # orange
        (255, 0, 255),      # magenta
        (0, 255, 255),      # cyan
        (255, 255, 0),      # yellow
        (128, 0, 255),      # purple
        (255, 128, 128),
        (128, 255, 128),
        (128, 128, 255),
        (255, 128, 0),
    ]

    # ------------------------------------------------------------------------
    # Create overlay
    # ------------------------------------------------------------------------

    original_array = np.asarray(image).astype(np.float32)

    overlay = original_array.copy()

    # ------------------------------------------------------------------------
    # Draw masks
    # ------------------------------------------------------------------------

    for i, mask in enumerate(masks):

        color = colors[i % len(colors)]

        color_array = np.asarray(
            color,
            dtype=np.float32,
        )

        mask_bool = mask.astype(bool)

        if not np.any(mask_bool):
            continue

        overlay[mask_bool] = (
            overlay[mask_bool] * (1.0 - alpha)
            + color_array * alpha
        )

    overlay = np.clip(
        overlay,
        0,
        255,
    ).astype(np.uint8)

    overlay_image = Image.fromarray(
        overlay,
        mode="RGB",
    )

    # ------------------------------------------------------------------------
    # Draw boundaries and labels
    # ------------------------------------------------------------------------

    draw = ImageDraw.Draw(
        overlay_image
    )

    for i, mask in enumerate(masks):

        color = colors[i % len(colors)]

        mask_bool = mask.astype(bool)

        if not np.any(mask_bool):
            continue

        # ------------------------------------------------------------
        # Boundary
        # ------------------------------------------------------------

        boundary = get_mask_boundary(mask_bool)

        ys, xs = np.where(boundary)

        if len(xs) > 0:

            # Draw every second point to reduce overhead.
            step = 2

            for x, y in zip(
                xs[::step],
                ys[::step],
            ):
                draw.point(
                    (int(x), int(y)),
                    fill=color,
                )

        # ------------------------------------------------------------
        # Find label position
        # ------------------------------------------------------------

        ys_mask, xs_mask = np.where(mask_bool)

        if len(xs_mask) == 0:
            continue

        # Use top-left area of mask.
        x = int(xs_mask.min())
        y = int(ys_mask.min())

        score = (
            float(scores[i])
            if i < len(scores)
            else 0.0
        )

        text = f"{i}: {score:.3f}"

        # Make sure text does not start outside image.
        x = max(0, x)
        y = max(0, y)

        try:
            bbox = draw.textbbox(
                (x, y),
                text,
            )

            draw.rectangle(
                bbox,
                fill=color,
            )

            draw.text(
                (x, y),
                text,
                fill=(255, 255, 255),
            )

        except Exception:
            # Fallback for older Pillow versions.
            draw.text(
                (x, y),
                text,
                fill=color,
            )

    # ------------------------------------------------------------------------
    # File name
    # ------------------------------------------------------------------------

    base_name = (
        f"{annotation_id}_{image_id}_{prompt_type}"
    )

    # ------------------------------------------------------------------------
    # Save overlay
    # ------------------------------------------------------------------------

    overlay_path = os.path.join(
        output_dir,
        f"{base_name}_overlay.png",
    )

    overlay_image.save(
        overlay_path
    )

    # ------------------------------------------------------------------------
    # Save individual masks
    # ------------------------------------------------------------------------

    if save_individual_masks:

        for i, mask in enumerate(masks):

            mask_path = os.path.join(
                output_dir,
                f"{base_name}_mask_{i}.png",
            )

            mask_image = Image.fromarray(
                (
                    mask.astype(np.uint8)
                    * 255
                ),
                mode="L",
            )

            mask_image.save(
                mask_path
            )

    return overlay_path


# ============================================================================
# Dataset
# ============================================================================

@dataclass
class QueryItem:
    """
    A single query item:
        one image + one prompt.
    """

    annotation_id: int
    image_id: int
    file_name: str
    prompt: Any
    prompt_type: str
    width: int
    height: int


class SAM3Dataset(Dataset):
    """
    Load images and queries from a COCO-style JSON file.
    """

    def __init__(
        self,
        json_path: str,
        image_root: str,
        transform=None,
        categories=None,
    ):

        self.image_root = image_root
        self.transform = transform

        self.categories = (
            categories
            or [
                "concept",
                "simple",
                "complex",
            ]
        )

        with open(
            json_path,
            "r",
        ) as f:
            data = json.load(f)

        self.images = {
            img["id"]: img
            for img in data["images"]
        }

        self.query_items: List[QueryItem] = []

        for ann in data["annotations"]:

            img = self.images[
                ann["image_id"]
            ]

            text_input = img[
                "text_inst_input"
            ]

            # ---------------------------------------------------------------
            # Stage 3
            # ---------------------------------------------------------------

            if "stage3" in self.categories:

                ti = {
                    "concept": text_input.get(
                        "concept",
                        [],
                    ),
                    "simple_query": text_input.get(
                        "simple_query",
                        [],
                    ),
                    "complex_query": text_input.get(
                        "complex_query",
                        [],
                    ),
                }

                self.query_items.append(
                    QueryItem(
                        ann["id"],
                        ann["image_id"],
                        img["file_name"],
                        ti,
                        "stage3",
                        img["width"],
                        img["height"],
                    )
                )


            # ---------------------------------------------------------------
            # Concept query
            # ---------------------------------------------------------------

            if "concept" in self.categories:

                cq = text_input.get(
                    "concept",
                    [],
                )

                if cq:

                    ti = {
                        "concept": [
                            cq[0],
                            cq[0],
                        ],
                        "simple_query": text_input.get(
                            "simple_query",
                            [],
                        ).copy(),
                        "complex_query": text_input.get(
                            "complex_query",
                            [],
                        ).copy(),
                    }

                    self.query_items.append(
                        QueryItem(
                            ann["id"],
                            ann["image_id"],
                            img["file_name"],
                            ti,
                            "concept_0",
                            img["width"],
                            img["height"],
                        )
                    )
            # ---------------------------------------------------------------
            # Simple query
            # ---------------------------------------------------------------

            if "simple" in self.categories:

                sq = text_input.get(
                    "simple_query",
                    [],
                )

                if sq:

                    ti = {
                        "concept": text_input.get(
                            "concept",
                            [],
                        ),
                        "simple_query": [
                            sq[0],
                            sq[0],
                        ],
                        "complex_query": text_input.get(
                            "complex_query",
                            [],
                        ).copy(),
                    }

                    self.query_items.append(
                        QueryItem(
                            ann["id"],
                            ann["image_id"],
                            img["file_name"],
                            ti,
                            "simple_query_0",
                            img["width"],
                            img["height"],
                        )
                    )

            # ---------------------------------------------------------------
            # Complex query
            # ---------------------------------------------------------------

            if "complex" in self.categories:

                cq = text_input.get(
                    "complex_query",
                    [],
                )

                if cq:

                    ti = {
                        "concept": text_input.get(
                            "concept",
                            [],
                        ),
                        "simple_query": text_input.get(
                            "simple_query",
                            [],
                        ).copy(),
                        "complex_query": [
                            cq[0],
                            cq[0],
                        ],
                    }

                    self.query_items.append(
                        QueryItem(
                            ann["id"],
                            ann["image_id"],
                            img["file_name"],
                            ti,
                            "complex_query_0",
                            img["width"],
                            img["height"],
                        )
                    )

        print(
            f"Loaded {len(self.query_items)} "
            f"query items "
            f"(categories: {self.categories})"
        )

    def __len__(self):
        return len(self.query_items)

    def __getitem__(self, idx):

        qi = self.query_items[idx]

        image_path = os.path.join(
            self.image_root,
            qi.file_name,
        )

        pil = Image.open(
            image_path
        ).convert("RGB")

        w, h = pil.size

        dp = Datapoint(
            find_queries=[],
            images=[
                SAMImage(
                    data=pil,
                    objects=[],
                    size=[h, w],
                )
            ],
        )

        dp.find_queries.append(
            FindQueryLoaded(
                query_text=qi.prompt,
                image_id=0,
                object_ids_output=[],
                is_exhaustive=True,
                query_processing_order=0,
                inference_metadata=InferenceMetadata(
                    coco_image_id=idx,
                    original_image_id=qi.image_id,
                    original_category_id=1,
                    original_size=[h, w],
                    object_id=0,
                    frame_index=0,
                ),
            )
        )

        if self.transform:
            dp = self.transform(dp)

        return dp, qi


def collate_fn(batch):
    """
    Custom collate function.
    """

    dps = [
        b[0]
        for b in batch
    ]

    qis = [
        b[1]
        for b in batch
    ]

    return (
        collate(
            dps,
            dict_key="dummy",
        )["dummy"],
        qis,
    )


# ============================================================================
# Result post-processing
# ============================================================================

def process_batch(
    output,
    batch,
    query_items,
    postprocessor,
    image_root=None,
    vis_dir=None,
    vis_alpha=0.45,
    save_individual_masks=False,
    keep_top1=False,
):
    """
    Post-process model outputs and generate prediction results.

    The JSON output format is:

        predictions = [
            {
                "rle": ...,
                "score": ...
            },
            ...
        ]

    Visualization is generated directly from model masks before RLE
    conversion, avoiding an unnecessary RLE decode step.
    """

    results = []

    # ------------------------------------------------------------------------
    # Post-process model output
    # ------------------------------------------------------------------------

    if isinstance(output, list):

        processed = {}

        for stage_output in output:

            processed.update(
                postprocessor.process_results(
                    stage_output,
                    batch.find_metadatas,
                )
            )

    else:

        processed = (
            postprocessor.process_results(
                output,
                batch.find_metadatas,
            )
        )

    # ------------------------------------------------------------------------
    # Process each query
    # ------------------------------------------------------------------------

    for idx, qi in enumerate(query_items):

        metadata = batch.find_metadatas[0]

        coco_id = metadata.coco_image_id

        if isinstance(
            coco_id,
            torch.Tensor,
        ):

            if (
                coco_id.dim() > 0
                and len(coco_id) > idx
            ):
                key = int(
                    coco_id[idx]
                )
            else:
                key = int(
                    coco_id.item()
                )

        else:

            key = int(coco_id)

        # --------------------------------------------------------------------
        # Predictions
        # --------------------------------------------------------------------

        predictions = []

        vis_masks = None
        vis_scores = None

        if key in processed:

            det = processed[key]

            if len(det["masks"]) > 0:

                masks = (
                    det["masks"]
                    .cpu()
                    .numpy()
                    if isinstance(
                        det["masks"],
                        torch.Tensor,
                    )
                    else det["masks"]
                )

                scores = (
                    det["scores"]
                    .float()
                    .cpu()
                    .numpy()
                    if isinstance(
                        det["scores"],
                        torch.Tensor,
                    )
                    else det["scores"]
                )

                # ------------------------------------------------------------
                # Normalize mask dimensions
                # ------------------------------------------------------------

                if masks.ndim == 4:
                    masks = masks.squeeze(1)

                if masks.ndim == 2:
                    masks = masks[None]

                # ------------------------------------------------------------
                # Convert mask probabilities to binary
                # ------------------------------------------------------------

                if masks.dtype != np.bool_:
                    masks = masks > 0.5

                # ------------------------------------------------------------
                # JSON predictions
                # ------------------------------------------------------------

                for i in range(
                    len(masks)
                ):

                    mask = masks[i]
                    score = scores[i]

                    rle = mask_to_rle(
                        mask.astype(
                            np.uint8
                        )
                    )

                    predictions.append(
                        {
                            "rle": rle,
                            "score": float(
                                score
                            ),
                        }
                    )

                # ------------------------------------------------------------
                # Visualization masks
                # ------------------------------------------------------------

                vis_masks = masks
                vis_scores = scores

                # ------------------------------------------------------------
                # If keep_top1 is enabled, visualization also uses top1.
                # ------------------------------------------------------------

                if (
                    keep_top1
                    and len(vis_scores) > 1
                ):

                    best_idx = int(
                        np.argmax(
                            vis_scores
                        )
                    )

                    vis_masks = vis_masks[
                        best_idx:best_idx + 1
                    ]

                    vis_scores = vis_scores[
                        best_idx:best_idx + 1
                    ]

                    # Keep JSON consistent with visualization.
                    predictions = [
                        predictions[
                            best_idx
                        ]
                    ]

        # --------------------------------------------------------------------
        # Visualization
        # --------------------------------------------------------------------

        if (
            vis_dir is not None
            and vis_masks is not None
            and len(vis_masks) > 0
        ):

            image_path = os.path.join(
                image_root,
                qi.file_name,
            )

            visualize_predictions(
                image_path=image_path,
                masks=vis_masks,
                scores=vis_scores,
                output_dir=vis_dir,
                annotation_id=qi.annotation_id,
                image_id=qi.image_id,
                prompt_type=qi.prompt_type,
                alpha=vis_alpha,
                save_individual_masks=save_individual_masks,
            )

        # --------------------------------------------------------------------
        # Append result
        # --------------------------------------------------------------------

        results.append(
            {
                "annotation_id": qi.annotation_id,
                "image_id": qi.image_id,
                "file_name": qi.file_name,
                "prompt": qi.prompt,
                "prompt_type": qi.prompt_type,
                "predictions": predictions,
            }
        )

    return results


# ============================================================================
# Single-GPU inference
# ============================================================================

def run_single_gpu(
    gpu_id,
    json_path,
    image_root,
    output_path,
    checkpoint_path,
    batch_size,
    num_workers,
    start_idx,
    end_idx,
    detection_threshold,
    categories,
    vis_dir=None,
    vis_alpha=0.45,
    save_individual_masks=False,
    keep_top1=False,
):
    """
    Run inference on a single GPU.
    """

    setup_torch()

    device = f"cuda:{gpu_id}"

    torch.cuda.set_device(
        gpu_id
    )

    # ------------------------------------------------------------------------
    # Determine model stage
    # ------------------------------------------------------------------------

    if len(categories) != 1:

        raise ValueError(
            "The current model construction expects exactly one "
            "category/stage per inference process. "
            f"Received categories={categories}"
        )

    category = categories[0]

    if category not in CATEGORY_TO_STAGE:

        raise ValueError(
            f"Unknown category: {category}"
        )

    stage = CATEGORY_TO_STAGE[
        category
    ]

    # ------------------------------------------------------------------------
    # Build model
    # ------------------------------------------------------------------------

    print(
        f"[GPU {gpu_id}] "
        f"Loading model, stage={stage}"
    )

    model = build_sam3_image_model(
        bpe_path=(
            DEFAULT_BPE
            if os.path.exists(
                DEFAULT_BPE
            )
            else None
        ),
        checkpoint_path=checkpoint_path,
        eval_mode=True,
        enable_segmentation=True,
        device="cuda",
        load_from_HF=(
            checkpoint_path is None
        ),
        inst_stage=stage,
        adapter_config=DEFAULT_ADAPTER,
    )

    model = model.to(device)

    model.eval()

    # ------------------------------------------------------------------------
    # Build dataset
    # ------------------------------------------------------------------------

    transform = build_transform()

    postprocessor = PostProcessImage(
        max_dets_per_img=-1,
        iou_type="segm",
        use_original_sizes_box=True,
        use_original_sizes_mask=True,
        convert_mask_to_rle=False,
        detection_threshold=detection_threshold,
        to_cpu=False,
    )

    dataset = SAM3Dataset(
        json_path,
        image_root,
        transform,
        categories,
    )

    indices = list(
        range(
            start_idx,
            min(
                end_idx,
                len(dataset),
            ),
        )
    )

    subset = torch.utils.data.Subset(
        dataset,
        indices,
    )

    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    print(
        f"[GPU {gpu_id}] "
        f"Processing {len(indices)} items..."
    )

    all_results = []

    # ------------------------------------------------------------------------
    # GPU-specific visualization directory
    #
    # This prevents multiple GPUs from writing exactly the same directory
    # at the same time.
    # ------------------------------------------------------------------------

    gpu_vis_dir = None

    if vis_dir is not None:

        gpu_vis_dir = os.path.join(
            vis_dir,
            f"gpu_{gpu_id}",
        )

        os.makedirs(
            gpu_vis_dir,
            exist_ok=True,
        )

    # ------------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------------

    with torch.autocast(
        "cuda",
        dtype=torch.bfloat16,
    ), torch.inference_mode():

        for batch, qis in tqdm(
            loader,
            desc=f"[GPU {gpu_id}]",
            position=gpu_id,
        ):

            batch = copy_data_to_device(
                batch,
                torch.device(device),
                non_blocking=True,
            )

            output = model(
                batch,
                stage,
            )

            batch_results = process_batch(
                output,
                batch,
                qis,
                postprocessor,
                image_root=image_root,
                vis_dir=gpu_vis_dir,
                vis_alpha=vis_alpha,
                save_individual_masks=(
                    save_individual_masks
                ),
                keep_top1=keep_top1,
            )

            all_results.extend(
                batch_results
            )

    # ------------------------------------------------------------------------
    # Save GPU JSON
    # ------------------------------------------------------------------------

    gpu_file = output_path.replace(
        ".json",
        f"_gpu{gpu_id}.json",
    )

    with open(
        gpu_file,
        "w",
    ) as f:

        json.dump(
            all_results,
            f,
            indent=2,
        )

    print(
        f"[GPU {gpu_id}] "
        f"Saved {len(all_results)} results "
        f"-> {gpu_file}"
    )


# ============================================================================
# Multi-GPU inference
# ============================================================================

def run_multi_gpu(args):
    """
    Run parallel inference across multiple GPUs
    with automatic sharding and merging.
    """

    if args.gpus:

        gpu_ids = [
            int(x.strip())
            for x in args.gpus.split(",")
            if x.strip()
        ]

    else:

        gpu_ids = list(
            range(
                torch.cuda.device_count()
            )
        )

    if len(gpu_ids) == 0:

        raise RuntimeError(
            "No GPUs available."
        )

    n = len(gpu_ids)

    # ------------------------------------------------------------------------
    # Calculate total data size
    # ------------------------------------------------------------------------

    transform = build_transform()

    dataset = SAM3Dataset(
        args.json_path,
        args.image_root,
        transform,
        args.categories,
    )

    total = len(dataset)

    if total == 0:

        print(
            "No query items found."
        )

        return

    per_gpu = (
        total + n - 1
    ) // n

    print(
        f"Total: {total} items, "
        f"{n} GPUs, "
        f"~{per_gpu} items per GPU"
    )

    # ------------------------------------------------------------------------
    # Multiprocessing
    # ------------------------------------------------------------------------

    mp.set_start_method(
        "spawn",
        force=True,
    )

    procs = []
    files = []

    for i, gid in enumerate(
        gpu_ids
    ):

        start = i * per_gpu

        end = min(
            (i + 1) * per_gpu,
            total,
        )

        if start >= total:
            break

        gpu_file = args.output_path.replace(
            ".json",
            f"_gpu{gid}.json",
        )

        files.append(
            gpu_file
        )

        p = mp.Process(
            target=run_single_gpu,
            args=(
                gid,
                args.json_path,
                args.image_root,
                args.output_path,
                args.checkpoint_path,
                args.batch_size,
                args.num_workers,
                start,
                end,
                args.detection_threshold,
                args.categories,
                args.vis_dir,
                args.vis_alpha,
                args.save_individual_masks,
                args.keep_top1,
            ),
        )

        p.start()

        procs.append(p)

    # ------------------------------------------------------------------------
    # Wait for all processes
    # ------------------------------------------------------------------------

    for p in procs:

        p.join()

        if p.exitcode != 0:

            raise RuntimeError(
                f"Process exited with "
                f"code {p.exitcode}"
            )

    # ------------------------------------------------------------------------
    # Merge GPU results
    # ------------------------------------------------------------------------

    all_results = []

    for f_path in files:

        if not os.path.exists(
            f_path
        ):

            raise FileNotFoundError(
                f"Expected GPU result file "
                f"not found: {f_path}"
            )

        with open(
            f_path,
            "r",
        ) as f:

            gpu_results = json.load(f)

        all_results.extend(
            gpu_results
        )

        os.remove(
            f_path
        )

    # ------------------------------------------------------------------------
    # Sort results
    # ------------------------------------------------------------------------

    order = {
        "concept": 0,
        "simple_query_0": 1,
        "complex_query_0": 3,
        "stage3": 4,
    }

    all_results.sort(
        key=lambda x: (
            x["annotation_id"],
            order.get(
                x["prompt_type"],
                99,
            ),
        )
    )

    # ------------------------------------------------------------------------
    # NOTE:
    #
    # keep_top1 has already been applied inside process_batch().
    #
    # We intentionally do NOT apply it again here.
    # This keeps JSON and visualization consistent.
    # ------------------------------------------------------------------------

    # ------------------------------------------------------------------------
    # Save final JSON
    # ------------------------------------------------------------------------

    with open(
        args.output_path,
        "w",
    ) as f:

        json.dump(
            all_results,
            f,
            indent=2,
        )

    print(
        f"Merge complete: "
        f"{len(all_results)} results "
        f"-> {args.output_path}"
    )

    if args.vis_dir is not None:

        print(
            f"Visualization directory: "
            f"{args.vis_dir}"
        )


# ============================================================================
# CLI
# ============================================================================

def main():

    parser = argparse.ArgumentParser(
        description="SAM3-I Batch Inference"
    )

    # ------------------------------------------------------------------------
    # Required paths
    # ------------------------------------------------------------------------

    parser.add_argument(
        "--json_path",
        required=True,
        help="Path to COCO-style JSON annotation",
    )

    parser.add_argument(
        "--image_root",
        required=True,
        help="Root directory of images",
    )

    parser.add_argument(
        "--output_path",
        required=True,
        help="Output JSON path",
    )

    parser.add_argument(
        "--checkpoint_path",
        default=DEFAULT_CHECKPOINT,
        help=(
            "Model checkpoint path. "
            "Downloads from HuggingFace if not specified."
        ),
    )

    # ------------------------------------------------------------------------
    # Inference parameters
    # ------------------------------------------------------------------------

    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size per GPU (default: 32)",
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=2,
        help=(
            "Number of DataLoader workers "
            "per GPU (default: 2)"
        ),
    )

    parser.add_argument(
        "--gpus",
        default=None,
        help=(
            "GPU list, e.g. '0,1,2,3'. "
            "Default: all GPUs."
        ),
    )

    parser.add_argument(
        "--detection_threshold",
        type=float,
        default=0.5,
        help=(
            "Detection threshold "
            "(default: 0.5)"
        ),
    )

    parser.add_argument(
        "--categories",
        nargs="+",
        choices=[
            "concept",
            "simple",
            "complex",
            "stage3",
        ],
        default=["simple"],
        help=(
            "Inference category. "
            "Usually specify one category per run. "
            "Default: simple"
        ),
    )

    parser.add_argument(
        "--keep_top1",
        action="store_true",
        default=False,
        help=(
            "Keep only the highest-score prediction "
            "per query. Visualization also shows only top1."
        ),
    )

    # ------------------------------------------------------------------------
    # Visualization parameters
    # ------------------------------------------------------------------------

    parser.add_argument(
        "--vis_dir",
        default=None,
        help=(
            "Directory to save visualization images. "
            "If omitted, visualization is disabled."
        ),
    )

    parser.add_argument(
        "--vis_alpha",
        type=float,
        default=0.45,
        help=(
            "Mask transparency for visualization. "
            "Range: 0.0-1.0. Default: 0.45"
        ),
    )

    parser.add_argument(
        "--save_individual_masks",
        action="store_true",
        default=False,
        help=(
            "Also save each predicted binary mask "
            "as an individual PNG."
        ),
    )

    args = parser.parse_args()

    # ------------------------------------------------------------------------
    # Validate
    # ------------------------------------------------------------------------

    if not (0.0 <= args.vis_alpha <= 1.0):

        raise ValueError(
            "--vis_alpha must be between 0.0 and 1.0"
        )

    if args.batch_size <= 0:

        raise ValueError(
            "--batch_size must be > 0"
        )

    if args.num_workers < 0:

        raise ValueError(
            "--num_workers must be >= 0"
        )

    # ------------------------------------------------------------------------
    # Create output directories
    # ------------------------------------------------------------------------

    os.makedirs(
        os.path.dirname(
            args.output_path
        ) or ".",
        exist_ok=True,
    )

    if args.vis_dir is not None:

        os.makedirs(
            args.vis_dir,
            exist_ok=True,
        )

    # ------------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------------

    run_multi_gpu(args)


# ============================================================================
# Entry point
# ============================================================================

if __name__ == "__main__":
    main()
