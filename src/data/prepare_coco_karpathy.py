"""Prepare official MS COCO Karpathy split aligned with VinVL TSV + DINOv2-Large NPZ features.

Usage (on GPU workstation / Colab / Kaggle):
    python -m src.data.prepare_coco_karpathy \
        --karpathy-json data/coco/dataset_coco.json \
        --images-dir data/coco/images \
        --vinvl-tsv data/coco/vinvl_features/features.tsv \
        --output-dir data/coco/aligned_npz \
        --dinov2-model facebook/dinov2-large \
        --max-regions 50 --max-patches 256
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from src.models.extractors import FeatureExtractorPipeline, load_vinvl_tsv_line


def build_karpathy_index(karpathy_json: Path, images_dir: Path) -> dict:
    raw = json.loads(karpathy_json.read_text(encoding="utf-8"))
    images_out = []
    for item in raw["images"]:
        split = item["split"]
        if split == "restval":
            split = "train"
        cocoid = str(item["cocoid"])
        filepath = item.get("filepath", "")
        filename = item["filename"]
        img_path = images_dir / filepath / filename
        if not img_path.exists():
            img_path = images_dir / filename
        captions = [s["raw"].strip() for s in item.get("sentences", []) if s.get("raw")]
        images_out.append({
            "image_id": cocoid,
            "split": split,
            "image_path": str(img_path),
            "feature_file": f"{cocoid}.npz",
            "captions": captions,
            "tags": [],
        })
    return {"dataset": "MS COCO Karpathy Split", "images": images_out}


def apply_reproducible_split(
    images: list[dict],
    split_mode: str = "karpathy",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> list[dict]:
    """Assigns reproducible splits with zero image_id overlap across train/val/test."""
    if split_mode != "70_15_15":
        return images
    # Deduplicate by image_id so the same image can NEVER appear in multiple splits
    by_id: dict[str, dict] = {}
    for item in images:
        by_id[str(item["image_id"])] = item
    unique_ids = sorted(by_id.keys())
    rng = random.Random(seed)
    rng.shuffle(unique_ids)

    n_total = len(unique_ids)
    n_train = int(round(n_total * train_ratio))
    n_val = int(round(n_total * val_ratio))
    train_set = set(unique_ids[:n_train])
    val_set = set(unique_ids[n_train : n_train + n_val])

    out = []
    for iid in unique_ids:
        entry = dict(by_id[iid])
        if iid in train_set:
            entry["split"] = "train"
        elif iid in val_set:
            entry["split"] = "val"
        else:
            entry["split"] = "test"
        out.append(entry)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Align MS COCO Karpathy + VinVL TSV + DINOv2 features")
    parser.add_argument("--karpathy-json", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--vinvl-tsv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--out-annotations", type=Path, default=None)
    parser.add_argument("--dinov2-model", type=str, default="facebook/dinov2-large")
    parser.add_argument("--dinov2-dim", type=int, default=1024)
    parser.add_argument("--max-regions", type=int, default=50)
    parser.add_argument("--max-patches", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--limit", type=int, default=0, help="e.g. 5000 for MS COCO 5,000-image benchmark")
    parser.add_argument("--split-mode", choices=["karpathy", "70_15_15"], default="karpathy")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    index = build_karpathy_index(args.karpathy_json, args.images_dir)
    if args.limit > 0:
        rng = random.Random(args.seed)
        imgs_sorted = sorted(index["images"], key=lambda x: str(x["image_id"]))
        rng.shuffle(imgs_sorted)
        index["images"] = imgs_sorted[: args.limit]
    if args.split_mode == "70_15_15":
        index["images"] = apply_reproducible_split(
            index["images"], split_mode="70_15_15", train_ratio=0.70, val_ratio=0.15, seed=args.seed
        )
        index["split_mode"] = "70_15_15"
        index["seed"] = args.seed
    wanted = {img["image_id"]: img for img in index["images"]}

    extractor = FeatureExtractorPipeline(
        region_dim=2048,
        dinov2_dim=args.dinov2_dim,
        dinov2_model_name=args.dinov2_model,
        use_multi_layer_dinov2=True,
        device=args.device,
        allow_download=True,
    )

    processed = 0
    with args.vinvl_tsv.open("r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Aligning VinVL TSV + DINOv2"):
            image_id = line.split("\t", 1)[0]
            if image_id not in wanted:
                continue
            entry = wanted[image_id]
            img_path = Path(entry["image_path"])
            if not img_path.exists():
                continue

            r_feats, r_boxes, r_mask, tags = load_vinvl_tsv_line(
                line, max_regions=args.max_regions, region_dim=2048
            )
            with Image.open(img_path) as im:
                d_cls, d_patches, p_mask = extractor.extract_dinov2(
                    im, max_patches=args.max_patches
                )

            entry["tags"] = tags[:20]
            np.savez_compressed(
                args.output_dir / f"{image_id}.npz",
                region_feats=r_feats,
                region_boxes=r_boxes,
                region_mask=r_mask,
                dinov2_cls=d_cls,
                dinov2_patches=d_patches,
                patch_mask=p_mask,
            )
            processed += 1

    out_ann = args.out_annotations or (args.output_dir.parent / "annotations_karpathy_aligned.json")
    out_ann.write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"Done! Saved {processed} aligned NPZ feature files to {args.output_dir} and {out_ann}")


if __name__ == "__main__":
    main()
