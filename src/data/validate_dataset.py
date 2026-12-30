"""Dataset integrity and anti-leakage validator for COCO Karpathy & local datasets.

Validates:
  - Required JSON schema (images, image_id, split, captions)
  - Split distribution (train / val / test)
  - Zero image_id overlap across train/val/test (prevents data leakage!)
  - Existence of NPZ feature files & raw image paths
  - Missing/empty captions and reference-count stats
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List


def validate_dataset(
    annotations_file: Path,
    features_dir: Path | None = None,
    root_dir: Path | None = None,
) -> Dict[str, Any]:
    if not annotations_file.exists():
        return {"valid": False, "error": f"Annotations file not found: {annotations_file}"}

    raw = json.loads(annotations_file.read_text(encoding="utf-8"))
    images: List[Dict[str, Any]] = raw.get("images", [])
    if not images:
        return {"valid": False, "error": "No entries under 'images' key."}

    split_counts: Counter = Counter()
    split_ids: Dict[str, set] = defaultdict(set)
    missing_features = 0
    missing_images = 0
    empty_captions = 0
    ref_counts: List[int] = []

    for item in images:
        iid = str(item.get("image_id", ""))
        sp = str(item.get("split", "unknown"))
        split_counts[sp] += 1
        split_ids[sp].add(iid)

        caps = [c for c in item.get("captions", []) if isinstance(c, str) and c.strip()]
        ref_counts.append(len(caps))
        if not caps:
            empty_captions += 1

        if features_dir is not None:
            ff = item.get("feature_file", f"{iid}.npz")
            if not (features_dir / ff).exists():
                missing_features += 1

        ip_raw = item.get("image_path", "")
        if ip_raw:
            ip = Path(ip_raw)
            if not ip.is_absolute() and root_dir is not None:
                ip = root_dir / ip
            if not ip.exists():
                missing_images += 1

    # Check data leakage across train / val / test
    leak_train_val = len(split_ids["train"] & split_ids["val"])
    leak_train_test = len(split_ids["train"] & split_ids["test"])
    leak_val_test = len(split_ids["val"] & split_ids["test"])
    total_leaks = leak_train_val + leak_train_test + leak_val_test

    avg_refs = round(sum(ref_counts) / max(len(ref_counts), 1), 2)
    is_valid = (total_leaks == 0) and (missing_features == 0) and (empty_captions == 0)

    return {
        "valid": is_valid,
        "dataset": raw.get("dataset", annotations_file.parent.name),
        "annotations_file": str(annotations_file.as_posix()),
        "total_images": len(images),
        "splits": dict(split_counts),
        "avg_captions_per_image": avg_refs,
        "empty_captions": empty_captions,
        "missing_features": missing_features,
        "missing_images": missing_images,
        "leakage": {
            "train_val_overlap": leak_train_val,
            "train_test_overlap": leak_train_test,
            "val_test_overlap": leak_val_test,
            "total_leaks": total_leaks,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate image captioning dataset integrity")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--features-dir", type=Path, default=None)
    parser.add_argument("--root-dir", type=Path, default=None)
    args = parser.parse_args()
    res = validate_dataset(args.annotations, args.features_dir, args.root_dir)
    print(json.dumps(res, indent=2))
    if not res.get("valid", False):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
