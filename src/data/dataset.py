"""Unified PyTorch Dataset supporting pre-extracted VinVL + DINOv2 NPZ features.

Each item loads:
  - region_feats:   (N, region_dim)  -- VinVL object-level features
  - region_boxes:   (N, 6)           -- Normalized box geometry [x1,y1,x2,y2,w,h]
  - region_mask:    (N,) bool        -- Valid region mask
  - dinov2_cls:     (dinov2_dim,)    -- DINOv2 global [CLS] scene vector
  - dinov2_patches: (M, dinov2_dim)  -- DINOv2 spatial patch tokens
  - patch_mask:     (M,) bool        -- Valid patch mask
  - tag_ids/mask:   (T_tag,)         -- Optional semantic anchor tag IDs
  - caption_in/tgt: (L,)             -- Shifted teacher-forcing input/target tokens
  - references:     list[str]        -- All reference captions (for CIDEr/BLEU/SCST)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .tokenizer import WordTokenizer


class CaptionDataset(Dataset):
    """Dataset for both VinVL Baseline and Hybrid VinVL-DINOv2 training/evaluation."""

    def __init__(
        self,
        annotations_file: str | Path,
        features_dir: str | Path,
        split: str,
        tokenizer: WordTokenizer,
        max_regions: int = 36,
        max_patches: int = 16,
        max_caption_len: int = 28,
        max_tags: int = 12,
        region_dim: int = 2048,
        dinov2_dim: int = 768,
        is_train: bool = True,
    ) -> None:
        super().__init__()
        self.features_dir = Path(features_dir)
        self.tokenizer = tokenizer
        self.split = split
        self.max_regions = max_regions
        self.max_patches = max_patches
        self.max_caption_len = max_caption_len
        self.max_tags = max_tags
        self.region_dim = region_dim
        self.dinov2_dim = dinov2_dim
        self.is_train = is_train

        raw = json.loads(Path(annotations_file).read_text(encoding="utf-8"))
        images = [img for img in raw["images"] if img["split"] == split]

        self.samples: List[Dict[str, Any]] = []
        if is_train:
            # One entry per (image, caption) pair for Cross-Entropy training
            for img in images:
                refs = list(img["captions"])
                for cap in refs:
                    self.samples.append({
                        "image_id": str(img["image_id"]),
                        "image_path": img.get("image_path", ""),
                        "feature_file": img.get("feature_file", f"{img['image_id']}.npz"),
                        "caption": cap,
                        "references": refs,
                        "tags": list(img.get("tags", [])),
                        "scene": img.get("scene", ""),
                    })
        else:
            # One entry per image for validation/testing/SCST
            for img in images:
                refs = list(img["captions"])
                self.samples.append({
                    "image_id": str(img["image_id"]),
                    "image_path": img.get("image_path", ""),
                    "feature_file": img.get("feature_file", f"{img['image_id']}.npz"),
                    "caption": refs[0] if refs else "",
                    "references": refs,
                    "tags": list(img.get("tags", [])),
                    "scene": img.get("scene", ""),
                })

    def __len__(self) -> int:
        return len(self.samples)

    def _pad_2d(self, arr: np.ndarray, max_rows: int, target_dim: int) -> tuple[np.ndarray, np.ndarray]:
        out = np.zeros((max_rows, target_dim), dtype=np.float32)
        mask = np.zeros((max_rows,), dtype=bool)
        if arr.ndim == 1:
            arr = arr[None, :]
        n = min(arr.shape[0], max_rows)
        d = min(arr.shape[1], target_dim)
        out[:n, :d] = arr[:n, :d].astype(np.float32)
        mask[:n] = True
        return out, mask

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]
        feat_path = self.features_dir / s["feature_file"]
        data = np.load(feat_path, allow_pickle=False)

        r_feats, r_mask = self._pad_2d(data["region_feats"], self.max_regions, self.region_dim)
        r_boxes, _ = self._pad_2d(data["region_boxes"], self.max_regions, 6)
        if "region_mask" in data:
            rm = data["region_mask"].astype(bool)[: self.max_regions]
            r_mask[: len(rm)] = rm

        d_cls = np.zeros((self.dinov2_dim,), dtype=np.float32)
        raw_cls = data["dinov2_cls"].astype(np.float32).reshape(-1)
        d_cls[: min(raw_cls.shape[0], self.dinov2_dim)] = raw_cls[: self.dinov2_dim]

        d_patches, p_mask = self._pad_2d(data["dinov2_patches"], self.max_patches, self.dinov2_dim)
        if "patch_mask" in data:
            pm = data["patch_mask"].astype(bool)[: self.max_patches]
            p_mask[: len(pm)] = pm

        tag_ids, tag_mask = self.tokenizer.encode_tags(s["tags"], max_tags=self.max_tags)
        cap_ids = self.tokenizer.encode_caption(s["caption"], max_len=self.max_caption_len)

        return {
            "image_id": s["image_id"],
            "image_path": s["image_path"],
            "scene": s["scene"],
            "region_feats": torch.from_numpy(r_feats),
            "region_boxes": torch.from_numpy(r_boxes),
            "region_mask": torch.from_numpy(r_mask),
            "dinov2_cls": torch.from_numpy(d_cls),
            "dinov2_patches": torch.from_numpy(d_patches),
            "patch_mask": torch.from_numpy(p_mask),
            "tag_ids": torch.tensor(tag_ids, dtype=torch.long),
            "tag_mask": torch.tensor(tag_mask, dtype=torch.bool),
            "caption_in_ids": torch.tensor(cap_ids[:-1], dtype=torch.long),
            "caption_tgt_ids": torch.tensor(cap_ids[1:], dtype=torch.long),
            "references": s["references"],
            "tags": s["tags"],
        }


def collate_captions(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collates variable-reference-count caption samples into GPU-ready batches."""
    tensor_keys = [
        "region_feats",
        "region_boxes",
        "region_mask",
        "dinov2_cls",
        "dinov2_patches",
        "patch_mask",
        "tag_ids",
        "tag_mask",
        "caption_in_ids",
        "caption_tgt_ids",
    ]
    out: Dict[str, Any] = {k: torch.stack([b[k] for b in batch], dim=0) for k in tensor_keys}
    out["image_id"] = [b["image_id"] for b in batch]
    out["image_path"] = [b["image_path"] for b in batch]
    out["scene"] = [b["scene"] for b in batch]
    out["references"] = [b["references"] for b in batch]
    out["tags"] = [b["tags"] for b in batch]
    return out


def collect_train_captions(annotations_file: str | Path, train_split: str = "train") -> List[str]:
    raw = json.loads(Path(annotations_file).read_text(encoding="utf-8"))
    caps: List[str] = []
    for img in raw["images"]:
        if img["split"] == train_split:
            caps.extend(img["captions"])
            caps.extend(img.get("tags", []))
    return caps
