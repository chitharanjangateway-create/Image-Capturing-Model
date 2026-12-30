"""Dual visual feature extractors for VinVL object features and DINOv2 global features.

Supports:
  1. Official VinVL pre-extracted features (pzzhang/VinVL TSV format: base64 float32 2048-d + 6-d box + tags).
  2. Live PyTorch Faster R-CNN (torchvision ResNet50-FPN-v2) extracting region features + 6-d boxes + COCO tags.
  3. Live Meta DINOv2 (via HuggingFace transformers or torch.hub) extracting [CLS] + spatial patch tokens,
     with optional multi-layer aggregation (last 4 ViT blocks) for richer scene representation.
  4. Lightweight deterministic offline extractor for CPU smoke tests / offline environments.
"""
from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


@dataclass
class VisualFeatureBundle:
    """Standardized output of the dual vision backbone for a single image."""

    region_feats: np.ndarray        # (N, region_dim) float32
    region_boxes: np.ndarray        # (N, 6) float32 [x1/W, y1/H, x2/W, y2/H, w/W, h/H]
    region_mask: np.ndarray         # (N,) bool
    dinov2_cls: np.ndarray          # (dinov2_dim,) float32
    dinov2_patches: np.ndarray      # (M, dinov2_dim) float32
    patch_mask: np.ndarray          # (M,) bool
    tags: List[str]                 # Detected object/attribute semantic tags
    boxes_px: Optional[np.ndarray] = None  # Original pixel coordinates [x1,y1,x2,y2]
    extractor_info: str = "unknown"


class SpatialBoxEncoder:
    """Encodes pixel bounding boxes into VinVL's exact 6-d normalized position vector."""

    @staticmethod
    def encode(boxes_xyxy: np.ndarray, width: float, height: float) -> np.ndarray:
        """Returns [x1/W, y1/H, x2/W, y2/H, (x2-x1)/W, (y2-y1)/H] matching VinVL Section 2.3."""
        w = max(float(width), 1.0)
        h = max(float(height), 1.0)
        boxes = np.asarray(boxes_xyxy, dtype=np.float32)
        if boxes.size == 0:
            return np.zeros((0, 6), dtype=np.float32)
        x1 = np.clip(boxes[:, 0] / w, 0.0, 1.0)
        y1 = np.clip(boxes[:, 1] / h, 0.0, 1.0)
        x2 = np.clip(boxes[:, 2] / w, 0.0, 1.0)
        y2 = np.clip(boxes[:, 3] / h, 0.0, 1.0)
        bw = np.clip(x2 - x1, 0.0, 1.0)
        bh = np.clip(y2 - y1, 0.0, 1.0)
        return np.stack([x1, y1, x2, y2, bw, bh], axis=-1).astype(np.float32)


def load_vinvl_tsv_line(
    line: str,
    max_regions: int = 50,
    region_dim: int = 2048,
    labels_by_id: Optional[Dict[str, List[str]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Parses one row of the official pzzhang/VinVL features.tsv file.

    Official TSV format:
      col 0: image_id
      col 1: JSON list of dicts with keys {'rect': [x1,y1,x2,y2], 'feature': base64, 'class': ..., 'conf': ...}
    """
    parts = line.rstrip("\n").split("\t")
    if len(parts) < 2:
        raise ValueError("Invalid VinVL TSV line: expected at least 2 tab-separated columns.")
    image_id = parts[0]
    info = json.loads(parts[1])
    if isinstance(info, dict) and "objects" in info:
        objs = info["objects"]
        img_w = float(info.get("width", 1.0))
        img_h = float(info.get("height", 1.0))
    else:
        objs = info
        img_w = max((float(o["rect"][2]) for o in objs), default=1.0)
        img_h = max((float(o["rect"][3]) for o in objs), default=1.0)

    # Sort by confidence descending and keep top max_regions
    objs = sorted(objs, key=lambda o: float(o.get("conf", 1.0)), reverse=True)[:max_regions]

    feats = np.zeros((max_regions, region_dim), dtype=np.float32)
    boxes = np.zeros((max_regions, 6), dtype=np.float32)
    mask = np.zeros((max_regions,), dtype=bool)
    tags: List[str] = []

    raw_rects = []
    for i, obj in enumerate(objs):
        raw = base64.b64decode(obj["feature"])
        vec = np.frombuffer(raw, dtype=np.float32)
        if vec.shape[0] >= region_dim:
            feats[i] = vec[:region_dim]
        else:
            feats[i, : vec.shape[0]] = vec
        rect = obj["rect"]
        raw_rects.append(rect)
        mask[i] = True
        cls_name = obj.get("class")
        if cls_name:
            tags.append(str(cls_name))

    if raw_rects:
        boxes[: len(raw_rects)] = SpatialBoxEncoder.encode(np.array(raw_rects), img_w, img_h)

    if labels_by_id and image_id in labels_by_id:
        tags = labels_by_id[image_id]
    return feats, boxes, mask, tags


class OfflineSpatialGlobalExtractor(nn.Module):
    """Deterministic zero-download visual descriptor matching VinVL & DINOv2 tensor shapes.

    Computes real color, gradient, edge, texture, spatial-quadrant, and salient-region
    descriptors from an input PIL image so the entire end-to-end project works offline
    on CPU without downloading multi-gigabyte checkpoints.
    """

    def __init__(self, region_dim: int = 2048, dinov2_dim: int = 768) -> None:
        super().__init__()
        self.region_dim = region_dim
        self.dinov2_dim = dinov2_dim

    @staticmethod
    def _tile_descriptor(arr: np.ndarray) -> np.ndarray:
        """Computes a rich 32-d color + edge + texture descriptor for an image crop."""
        if arr.size == 0:
            return np.zeros(32, dtype=np.float32)
        img = arr.astype(np.float32) / 255.0
        mean_rgb = img.mean(axis=(0, 1))
        std_rgb = img.std(axis=(0, 1))
        # Quantiles
        q25 = np.percentile(img, 25, axis=(0, 1))
        q75 = np.percentile(img, 75, axis=(0, 1))
        # Luminance & simple spatial gradients (texture/edge density)
        gray = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
        gx = np.abs(np.diff(gray, axis=1)).mean() if gray.shape[1] > 1 else 0.0
        gy = np.abs(np.diff(gray, axis=0)).mean() if gray.shape[0] > 1 else 0.0
        g_std = np.abs(np.diff(gray, axis=1)).std() if gray.shape[1] > 1 else 0.0
        # Hue-like ratios & brightness histogram
        r_g = float(mean_rgb[0] - mean_rgb[1])
        b_r = float(mean_rgb[2] - mean_rgb[0])
        g_b = float(mean_rgb[1] - mean_rgb[2])
        hist, _ = np.histogram(gray, bins=8, range=(0.0, 1.0), density=False)
        hist = hist.astype(np.float32) / max(float(gray.size), 1.0)
        # Spatial balance (top vs bottom, left vs right)
        h_half = max(1, gray.shape[0] // 2)
        w_half = max(1, gray.shape[1] // 2)
        top_b = float(gray[:h_half, :].mean())
        bot_b = float(gray[h_half:, :].mean())
        left_b = float(gray[:, :w_half].mean())
        right_b = float(gray[:, w_half:].mean())
        vec = np.concatenate([
            mean_rgb, std_rgb, q25, q75,
            np.array([gx, gy, g_std, r_g, b_r, g_b, top_b, bot_b, left_b, right_b], dtype=np.float32),
            hist,
            np.array([float(gray.mean()), float(gray.std())], dtype=np.float32),
        ])
        return vec[:32].astype(np.float32)

    @staticmethod
    def _lift_dim(vec: np.ndarray, target_dim: int, seed_offset: int = 0) -> np.ndarray:
        """Deterministic orthogonal-like projection to target_dim preserving cosine similarity."""
        rng = np.random.default_rng(1337 + seed_offset)
        # Cache small deterministic basis via fixed seed
        repeats = (target_dim + vec.shape[0] - 1) // vec.shape[0]
        tiled = np.tile(vec, repeats)[:target_dim]
        signs = rng.choice([-1.0, 1.0], size=target_dim).astype(np.float32)
        out = tiled * signs
        norm = np.linalg.norm(out) + 1e-6
        return (out / norm).astype(np.float32)

    def extract(
        self,
        image: Image.Image,
        max_regions: int = 36,
        max_patches: int = 16,
    ) -> VisualFeatureBundle:
        img = image.convert("RGB").resize((224, 224))
        arr = np.asarray(img, dtype=np.uint8)
        H, W, _ = arr.shape

        # Region grid (multi-scale salient crops approximating object proposals)
        boxes_px = []
        region_list = []
        for grid in (2, 3, 4):
            sh, sw = H // grid, W // grid
            for r in range(grid):
                for c in range(grid):
                    if len(region_list) >= max_regions:
                        break
                    x1, y1, x2, y2 = c * sw, r * sh, min(W, (c + 1) * sw), min(H, (r + 1) * sh)
                    crop = arr[y1:y2, x1:x2]
                    desc = self._tile_descriptor(crop)
                    region_list.append(self._lift_dim(desc, self.region_dim, seed_offset=0))
                    boxes_px.append([x1, y1, x2, y2])

        n_valid = len(region_list)
        region_feats = np.zeros((max_regions, self.region_dim), dtype=np.float32)
        region_boxes = np.zeros((max_regions, 6), dtype=np.float32)
        region_mask = np.zeros((max_regions,), dtype=bool)
        if n_valid > 0:
            region_feats[:n_valid] = np.stack(region_list, axis=0)
            region_boxes[:n_valid] = SpatialBoxEncoder.encode(np.array(boxes_px), W, H)
            region_mask[:n_valid] = True

        # DINOv2-style global [CLS] descriptor
        full_desc = self._tile_descriptor(arr)
        dinov2_cls = self._lift_dim(full_desc, self.dinov2_dim, seed_offset=99)

        # DINOv2-style spatial patch grid (sqrt(max_patches) x sqrt(max_patches))
        side = max(1, int(round(np.sqrt(max_patches))))
        ph, pw = H // side, W // side
        patches = []
        for r in range(side):
            for c in range(side):
                if len(patches) >= max_patches:
                    break
                crop = arr[r * ph : (r + 1) * ph, c * pw : (c + 1) * pw]
                patches.append(self._lift_dim(self._tile_descriptor(crop), self.dinov2_dim, seed_offset=99))
        p_valid = len(patches)
        dinov2_patches = np.zeros((max_patches, self.dinov2_dim), dtype=np.float32)
        patch_mask = np.zeros((max_patches,), dtype=bool)
        if p_valid > 0:
            dinov2_patches[:p_valid] = np.stack(patches, axis=0)
            patch_mask[:p_valid] = True

        # Simple color/scene heuristic tags for offline demo display
        mean_rgb = arr.mean(axis=(0, 1))
        tags = []
        if mean_rgb[2] > mean_rgb[0] + 25:
            tags.append("blue")
        if mean_rgb[1] > mean_rgb[0] + 20 and mean_rgb[1] > mean_rgb[2] + 15:
            tags.append("green")
        if mean_rgb[0] > mean_rgb[2] + 35:
            tags.append("warm")
        if mean_rgb.mean() > 170:
            tags.append("bright")
        elif mean_rgb.mean() < 75:
            tags.append("dark")
        tags.append("scene")

        return VisualFeatureBundle(
            region_feats=region_feats,
            region_boxes=region_boxes,
            region_mask=region_mask,
            dinov2_cls=dinov2_cls,
            dinov2_patches=dinov2_patches,
            patch_mask=patch_mask,
            tags=tags,
            boxes_px=np.array(boxes_px, dtype=np.float32) if boxes_px else None,
            extractor_info="offline_spatial_descriptor",
        )


class FeatureExtractorPipeline:
    """Unified dual-stream feature extractor: VinVL/Faster-RCNN + Meta DINOv2.

    On GPU with HuggingFace access, uses official VinVL features (when provided)
    or Faster R-CNN region features + Meta DINOv2 (facebook/dinov2-base / large)
    with multi-layer last-4 hidden-state averaging.
    Automatically falls back gracefully when pretrained weights are unavailable.
    """

    def __init__(
        self,
        region_dim: int = 2048,
        dinov2_dim: int = 768,
        dinov2_model_name: str = "facebook/dinov2-base",
        use_multi_layer_dinov2: bool = True,
        device: str = "cpu",
        allow_download: bool = False,
    ) -> None:
        self.region_dim = region_dim
        self.dinov2_dim = dinov2_dim
        self.dinov2_model_name = dinov2_model_name
        self.use_multi_layer_dinov2 = use_multi_layer_dinov2
        self.device = torch.device(device)
        self.allow_download = allow_download

        self._offline = OfflineSpatialGlobalExtractor(region_dim=region_dim, dinov2_dim=dinov2_dim)
        self._dinov2_model = None
        self._dinov2_proc = None
        self._frcnn_model = None
        self._frcnn_classes: List[str] = []

        if allow_download:
            self._try_load_pretrained()

    def _try_load_pretrained(self) -> None:
        # 1. Load Meta DINOv2
        try:
            from transformers import AutoImageProcessor, AutoModel

            self._dinov2_proc = AutoImageProcessor.from_pretrained(self.dinov2_model_name)
            self._dinov2_model = AutoModel.from_pretrained(
                self.dinov2_model_name, output_hidden_states=self.use_multi_layer_dinov2
            ).to(self.device)
            self._dinov2_model.eval()
        except Exception as exc:
            print(f"[Extractor] DINOv2 unavailable ({exc}); using offline fallback for global features.")
            self._dinov2_model = None

        # 2. Load torchvision Faster R-CNN ResNet50-FPN-v2
        try:
            from torchvision.models.detection import (
                FasterRCNN_ResNet50_FPN_V2_Weights,
                fasterrcnn_resnet50_fpn_v2,
            )

            weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
            self._frcnn_model = fasterrcnn_resnet50_fpn_v2(weights=weights).to(self.device)
            self._frcnn_model.eval()
            self._frcnn_classes = list(weights.meta.get("categories", []))
        except Exception as exc:
            print(f"[Extractor] Faster R-CNN unavailable ({exc}); using offline fallback for region features.")
            self._frcnn_model = None

    @torch.no_grad()
    def extract_dinov2(
        self, image: Image.Image, max_patches: int = 16
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extracts DINOv2 [CLS] global scene feature and pooled spatial patch tokens."""
        if self._dinov2_model is None or self._dinov2_proc is None:
            bundle = self._offline.extract(image, max_regions=1, max_patches=max_patches)
            return bundle.dinov2_cls, bundle.dinov2_patches, bundle.patch_mask

        inputs = self._dinov2_proc(images=image.convert("RGB"), return_tensors="pt").to(self.device)
        outputs = self._dinov2_model(**inputs)

        if self.use_multi_layer_dinov2 and getattr(outputs, "hidden_states", None):
            hs = torch.stack(outputs.hidden_states[-4:], dim=0).mean(dim=0)  # (1, 1+P, D)
        else:
            hs = outputs.last_hidden_state

        cls_vec = F.normalize(hs[0, 0], dim=-1).cpu().numpy().astype(np.float32)
        patch_toks = hs[0, 1:]  # (P, D)
        P, D = patch_toks.shape

        # Adaptive 2D pooling down to max_patches if needed
        if P > max_patches:
            side_in = int(round(P ** 0.5))
            side_out = int(round(max_patches ** 0.5))
            if side_in * side_in == P and side_out * side_out == max_patches:
                grid = patch_toks.view(1, side_in, side_in, D).permute(0, 3, 1, 2)
                pooled = F.adaptive_avg_pool2d(grid, (side_out, side_out))
                patch_toks = pooled.permute(0, 2, 3, 1).reshape(max_patches, D)
            else:
                patch_toks = patch_toks[:max_patches]

        patch_toks = F.normalize(patch_toks, dim=-1).cpu().numpy().astype(np.float32)
        out_patches = np.zeros((max_patches, self.dinov2_dim), dtype=np.float32)
        mask = np.zeros((max_patches,), dtype=bool)
        n = min(patch_toks.shape[0], max_patches)
        d = min(patch_toks.shape[1], self.dinov2_dim)
        out_patches[:n, :d] = patch_toks[:n, :d]
        mask[:n] = True

        out_cls = np.zeros((self.dinov2_dim,), dtype=np.float32)
        out_cls[: min(cls_vec.shape[0], self.dinov2_dim)] = cls_vec[: self.dinov2_dim]
        return out_cls, out_patches, mask

    @torch.no_grad()
    def extract_regions(
        self, image: Image.Image, max_regions: int = 36, score_thresh: float = 0.25
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], Optional[np.ndarray]]:
        """Extracts object-level region features via Faster R-CNN RoI head (or offline fallback)."""
        if self._frcnn_model is None:
            bundle = self._offline.extract(image, max_regions=max_regions, max_patches=1)
            return bundle.region_feats, bundle.region_boxes, bundle.region_mask, bundle.tags, bundle.boxes_px

        import torchvision.transforms.functional as TF

        img_rgb = image.convert("RGB")
        W, H = img_rgb.size
        tensor = TF.to_tensor(img_rgb).to(self.device)
        images_list, _ = self._frcnn_model.transform([tensor], None)
        features = self._frcnn_model.backbone(images_list.tensors)
        proposals, _ = self._frcnn_model.rpn(images_list, features, None)
        detections, _ = self._frcnn_model.roi_heads(features, proposals, images_list.image_sizes, None)

        det = detections[0]
        keep = det["scores"] >= score_thresh
        boxes = det["boxes"][keep][:max_regions]
        labels = det["labels"][keep][:max_regions]
        if boxes.shape[0] == 0:
            boxes = det["boxes"][: min(max_regions, 5)]
            labels = det["labels"][: min(max_regions, 5)]

        # Extract pooled RoI box features (1024-d in ResNet50-FPN-v2, lifted/padded to region_dim)
        roi_feats = self._frcnn_model.roi_heads.box_roi_pool(features, [boxes], images_list.image_sizes)
        box_head_feats = self._frcnn_model.roi_heads.box_head(roi_feats)
        box_head_feats = F.normalize(box_head_feats, dim=-1).cpu().numpy().astype(np.float32)

        # Map detected boxes back to original image scale
        scale_h = H / float(images_list.image_sizes[0][0])
        scale_w = W / float(images_list.image_sizes[0][1])
        boxes_np = boxes.cpu().numpy().astype(np.float32)
        boxes_np[:, [0, 2]] *= scale_w
        boxes_np[:, [1, 3]] *= scale_h

        region_feats = np.zeros((max_regions, self.region_dim), dtype=np.float32)
        region_boxes = np.zeros((max_regions, 6), dtype=np.float32)
        region_mask = np.zeros((max_regions,), dtype=bool)
        n = boxes_np.shape[0]
        if n > 0:
            d = min(box_head_feats.shape[1], self.region_dim)
            region_feats[:n, :d] = box_head_feats[:, :d]
            region_boxes[:n] = SpatialBoxEncoder.encode(boxes_np, W, H)
            region_mask[:n] = True

        tags = []
        for lbl in labels.cpu().tolist():
            if 0 <= lbl < len(self._frcnn_classes):
                tags.append(self._frcnn_classes[lbl])
        return region_feats, region_boxes, region_mask, tags, boxes_np

    def extract(
        self, image: Image.Image, max_regions: int = 36, max_patches: int = 16
    ) -> VisualFeatureBundle:
        if self._dinov2_model is None and self._frcnn_model is None:
            return self._offline.extract(image, max_regions=max_regions, max_patches=max_patches)

        region_feats, region_boxes, region_mask, tags, boxes_px = self.extract_regions(
            image, max_regions=max_regions
        )
        dinov2_cls, dinov2_patches, patch_mask = self.extract_dinov2(
            image, max_patches=max_patches
        )
        mode = f"frcnn={self._frcnn_model is not None},dinov2={self._dinov2_model is not None}"
        return VisualFeatureBundle(
            region_feats=region_feats,
            region_boxes=region_boxes,
            region_mask=region_mask,
            dinov2_cls=dinov2_cls,
            dinov2_patches=dinov2_patches,
            patch_mask=patch_mask,
            tags=tags,
            boxes_px=boxes_px,
            extractor_info=mode,
        )
