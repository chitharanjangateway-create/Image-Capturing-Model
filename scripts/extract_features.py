"""Batch feature extraction utility (Faster R-CNN + Meta DINOv2) for custom image datasets."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.extractors import FeatureExtractorPipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dinov2-model", type=str, default="facebook/dinov2-base")
    parser.add_argument("--dinov2-dim", type=int, default=768)
    parser.add_argument("--region-dim", type=int, default=2048)
    parser.add_argument("--max-regions", type=int, default=36)
    parser.add_argument("--max-patches", type=int, default=16)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()

    import torch
    dev = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    extractor = FeatureExtractorPipeline(
        region_dim=args.region_dim,
        dinov2_dim=args.dinov2_dim,
        dinov2_model_name=args.dinov2_model,
        device=dev,
        allow_download=args.allow_download,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    paths = [p for p in sorted(args.images_dir.iterdir()) if p.suffix.lower() in exts]
    for p in tqdm(paths, desc="Extracting dual features"):
        with Image.open(p) as im:
            b = extractor.extract(im, max_regions=args.max_regions, max_patches=args.max_patches)
        np.savez_compressed(
            args.out_dir / f"{p.stem}.npz",
            region_feats=b.region_feats,
            region_boxes=b.region_boxes,
            region_mask=b.region_mask,
            dinov2_cls=b.dinov2_cls,
            dinov2_patches=b.dinov2_patches,
            patch_mask=b.patch_mask,
        )
    print(f"Extracted features for {len(paths)} images into {args.out_dir}")


if __name__ == "__main__":
    main()
