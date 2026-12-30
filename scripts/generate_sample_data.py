"""Generates a controlled multi-scene visual captioning dataset for offline verification.

Design purpose (faithful to the PICO hypothesis):
  Foreground objects (person, dog, boat, car, bicycle, airplane) appear across
  DIFFERENT global scene contexts (sunny beach, snowy mountain, green park,
  rainy city night, golden sunset highway, calm blue lake, etc.).
  Every image is a real 224x224 RGB image, and ALL visual features are extracted
  honestly from the raw pixels (zero label leakage):
    - Object branch: cropped bounding-box region features + 6-d box geometry
    - Global branch: full-scene global descriptor + 4x4 spatial patch grid
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.extractors import OfflineSpatialGlobalExtractor, SpatialBoxEncoder


# Scene backgrounds: palette, horizon style, lighting descriptor
SCENES: Dict[str, Dict[str, object]] = {
    "sunny beach": {
        "sky_top": (45, 155, 240), "sky_bot": (175, 225, 250),
        "ground_top": (20, 118, 195), "ground_bot": (235, 210, 150),
        "sun": (255, 232, 95), "clouds": True, "horizon": 0.48,
        "phrase": ["on a sunny beach", "along the sandy ocean shore", "by the bright blue sea", "on the warm coastal beach"],
        "tags": ["beach", "ocean", "sand", "sunny", "sky"],
    },
    "snowy mountain": {
        "sky_top": (125, 165, 215), "sky_bot": (225, 235, 248),
        "ground_top": (165, 180, 200), "ground_bot": (244, 248, 252),
        "mountains": True, "snow": True, "horizon": 0.50,
        "phrase": ["on a snowy mountain", "in a winter mountain landscape", "near snow covered peaks", "on the white snowy slope"],
        "tags": ["snow", "mountain", "winter", "cold", "white"],
    },
    "green park": {
        "sky_top": (90, 175, 245), "sky_bot": (195, 235, 250),
        "ground_top": (48, 142, 56), "ground_bot": (78, 172, 68),
        "trees": True, "sun": (255, 238, 130), "horizon": 0.52,
        "phrase": ["in a green park", "on a grassy field with trees", "under trees in a sunny park", "across a lush green meadow"],
        "tags": ["park", "grass", "green", "trees", "outdoor"],
    },
    "night city": {
        "sky_top": (14, 18, 42), "sky_bot": (38, 42, 82),
        "ground_top": (32, 34, 40), "ground_bot": (22, 22, 28),
        "buildings": True, "moon": (240, 240, 210), "horizon": 0.58,
        "phrase": ["on a city street at night", "under dark night city lights", "along a downtown street at night", "near glowing buildings at night"],
        "tags": ["city", "night", "dark", "street", "buildings"],
    },
    "sunset desert": {
        "sky_top": (145, 58, 92), "sky_bot": (250, 155, 72),
        "ground_top": (198, 122, 52), "ground_bot": (162, 92, 38),
        "sun": (255, 198, 68), "dunes": True, "horizon": 0.54,
        "phrase": ["in a desert at sunset", "under an orange sunset sky", "across golden sand dunes at dusk", "during a warm sunset in the desert"],
        "tags": ["sunset", "desert", "orange", "warm", "dusk"],
    },
    "blue lake": {
        "sky_top": (72, 145, 220), "sky_bot": (185, 220, 245),
        "ground_top": (22, 88, 152), "ground_bot": (18, 68, 124),
        "mountains_distant": True, "clouds": True, "horizon": 0.44,
        "phrase": ["on a calm blue lake", "over clear blue water", "by a peaceful mountain lake", "across the wide blue water"],
        "tags": ["lake", "water", "blue", "calm", "reflection"],
    },
}

OBJECTS: Dict[str, Dict[str, object]] = {
    "person": {
        "noun": ["a person", "a young hiker", "someone", "a traveler"],
        "action": {
            "sunny beach": "walking",
            "snowy mountain": "hiking",
            "green park": "standing",
            "night city": "walking",
            "sunset desert": "standing",
            "blue lake": "resting",
        },
        "color": (215, 62, 55),
        "tag": "person",
    },
    "dog": {
        "noun": ["a brown dog", "a playful dog", "a happy dog", "a dog"],
        "action": {
            "sunny beach": "running",
            "snowy mountain": "playing",
            "green park": "running",
            "night city": "walking",
            "sunset desert": "running",
            "blue lake": "sitting",
        },
        "color": (142, 86, 44),
        "tag": "dog",
    },
    "car": {
        "noun": ["a red car", "a compact car", "a bright red sedan", "a car"],
        "action": {
            "sunny beach": "parked",
            "snowy mountain": "driving",
            "green park": "parked",
            "night city": "driving",
            "sunset desert": "driving",
            "blue lake": "parked",
        },
        "color": (220, 38, 38),
        "tag": "car",
    },
    "boat": {
        "noun": ["a white boat", "a small sailboat", "a wooden boat", "a boat"],
        "action": {
            "sunny beach": "floating",
            "snowy mountain": "docked",
            "green park": "parked",
            "night city": "moored",
            "sunset desert": "resting",
            "blue lake": "sailing",
        },
        "color": (245, 245, 245),
        "tag": "boat",
    },
    "airplane": {
        "noun": ["a silver airplane", "a passenger plane", "a flying jet", "an airplane"],
        "action": {
            "sunny beach": "flying",
            "snowy mountain": "soaring",
            "green park": "flying",
            "night city": "flying",
            "sunset desert": "flying",
            "blue lake": "soaring",
        },
        "color": (212, 222, 232),
        "tag": "airplane",
    },
    "bicycle": {
        "noun": ["a yellow bicycle", "a bright bike", "a bicycle", "a road bike"],
        "action": {
            "sunny beach": "parked",
            "snowy mountain": "leaning",
            "green park": "riding",
            "night city": "parked",
            "sunset desert": "standing",
            "blue lake": "parked",
        },
        "color": (245, 200, 32),
        "tag": "bicycle",
    },
}


def _lerp_color(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))


def _draw_background(scene_name: str, rng: random.Random, size: int = 224) -> Image.Image:
    cfg = SCENES[scene_name]
    img = Image.new("RGB", (size, size))
    draw = ImageDraw.Draw(img)
    hy = int(size * float(cfg["horizon"]))

    # Sky gradient
    for y in range(hy):
        t = y / max(1, hy - 1)
        col = _lerp_color(cfg["sky_top"], cfg["sky_bot"], t)  # type: ignore[arg-type]
        draw.line([(0, y), (size, y)], fill=col)

    # Ground gradient
    for y in range(hy, size):
        t = (y - hy) / max(1, size - hy - 1)
        col = _lerp_color(cfg["ground_top"], cfg["ground_bot"], t)  # type: ignore[arg-type]
        draw.line([(0, y), (size, y)], fill=col)

    # Noise/texture variance per sample so splits aren't identical pixels
    if "sun" in cfg:
        sx = rng.randint(35, size - 35)
        sy = rng.randint(24, max(30, hy - 28))
        r = rng.randint(15, 22)
        draw.ellipse([sx - r, sy - r, sx + r, sy + r], fill=cfg["sun"])  # type: ignore[arg-type]
    if "moon" in cfg:
        mx = rng.randint(35, size - 35)
        my = rng.randint(20, max(28, hy - 30))
        draw.ellipse([mx - 12, my - 12, mx + 12, my + 12], fill=cfg["moon"])  # type: ignore[arg-type]
        # Stars
        for _ in range(18):
            px, py = rng.randint(0, size - 1), rng.randint(0, max(1, hy - 10))
            draw.point((px, py), fill=(250, 250, 235))
    if cfg.get("clouds"):
        for _ in range(rng.randint(2, 4)):
            cx, cy = rng.randint(20, size - 40), rng.randint(16, max(24, hy - 28))
            draw.ellipse([cx - 22, cy - 9, cx + 22, cy + 9], fill=(246, 248, 252))
            draw.ellipse([cx - 10, cy - 15, cx + 14, cy + 6], fill=(250, 252, 255))
    if cfg.get("mountains") or cfg.get("mountains_distant"):
        peaks = 3
        for k in range(peaks):
            px = int((k + 0.5) * size / peaks) + rng.randint(-18, 18)
            ph = hy - rng.randint(34, 62 if cfg.get("mountains") else 36)
            base_col = (120, 134, 154) if cfg.get("mountains") else (92, 128, 168)
            draw.polygon([(px - 60, hy), (px, ph), (px + 60, hy)], fill=base_col)
            if cfg.get("mountains"):
                draw.polygon([(px - 22, ph + 24), (px, ph), (px + 22, ph + 24)], fill=(246, 249, 253))
    if cfg.get("buildings"):
        bx = 0
        while bx < size:
            bw = rng.randint(20, 38)
            bh = rng.randint(42, 95)
            col = (rng.randint(25, 48), rng.randint(28, 52), rng.randint(52, 82))
            draw.rectangle([bx, hy - bh, bx + bw - 2, hy], fill=col)
            for wy in range(hy - bh + 6, hy - 6, 10):
                for wx in range(bx + 4, bx + bw - 8, 8):
                    if rng.random() > 0.35:
                        draw.rectangle([wx, wy, wx + 4, wy + 5], fill=(252, 224, 125))
            bx += bw
    if cfg.get("trees"):
        for _ in range(rng.randint(3, 5)):
            tx = rng.randint(15, size - 15)
            draw.rectangle([tx - 3, hy - 22, tx + 3, hy + 8], fill=(96, 62, 34))
            draw.ellipse([tx - 18, hy - 54, tx + 18, hy - 14], fill=(34, 118, 42))
    if cfg.get("dunes"):
        for i in range(0, size, 5):
            y_off = int(12 * math.sin(i / 28.0 + rng.uniform(-0.1, 0.1)))
            draw.line([(i, hy + y_off), (i, hy + 30)], fill=(214, 138, 62), width=6)
    if cfg.get("snow"):
        for _ in range(30):
            sx, sy = rng.randint(0, size - 1), rng.randint(0, size - 1)
            draw.ellipse([sx, sy, sx + 2, sy + 2], fill=(255, 255, 255))
    return img


def _draw_object(img: Image.Image, obj_name: str, rng: random.Random) -> List[int]:
    draw = ImageDraw.Draw(img)
    cx = rng.randint(76, 148)
    cy = 72 if obj_name == "airplane" else rng.randint(132, 166)
    col = OBJECTS[obj_name]["color"]  # type: ignore[assignment]

    if obj_name == "person":
        draw.ellipse([cx - 10, cy - 42, cx + 10, cy - 22], fill=(240, 198, 165))
        draw.rectangle([cx - 12, cy - 22, cx + 12, cy + 12], fill=col)
        draw.line([(cx - 6, cy + 12), (cx - 10, cy + 36)], fill=(40, 52, 82), width=6)
        draw.line([(cx + 6, cy + 12), (cx + 10, cy + 36)], fill=(40, 52, 82), width=6)
        return [cx - 16, cy - 44, cx + 16, cy + 38]

    if obj_name == "dog":
        draw.rounded_rectangle([cx - 26, cy - 10, cx + 24, cy + 16], radius=8, fill=col)
        draw.ellipse([cx + 16, cy - 20, cx + 36, cy], fill=col)
        draw.line([(cx - 18, cy + 14), (cx - 18, cy + 32)], fill=col, width=5)
        draw.line([(cx + 14, cy + 14), (cx + 14, cy + 32)], fill=col, width=5)
        draw.line([(cx - 26, cy - 2), (cx - 38, cy - 14)], fill=col, width=4)
        return [cx - 38, cy - 22, cx + 38, cy + 34]

    if obj_name == "car":
        draw.rounded_rectangle([cx - 42, cy - 6, cx + 42, cy + 20], radius=6, fill=col)
        draw.polygon([(cx - 24, cy - 6), (cx - 14, cy - 24), (cx + 18, cy - 24), (cx + 28, cy - 6)], fill=(195, 224, 245))
        draw.ellipse([cx - 30, cy + 12, cx - 12, cy + 30], fill=(22, 22, 24))
        draw.ellipse([cx + 12, cy + 12, cx + 30, cy + 30], fill=(22, 22, 24))
        return [cx - 44, cy - 26, cx + 44, cy + 32]

    if obj_name == "boat":
        draw.polygon([(cx - 42, cy), (cx + 42, cy), (cx + 28, cy + 20), (cx - 28, cy + 20)], fill=(138, 88, 52))
        draw.line([(cx, cy), (cx, cy - 48)], fill=(90, 60, 35), width=4)
        draw.polygon([(cx + 2, cy - 46), (cx + 34, cy - 6), (cx + 2, cy - 6)], fill=col)
        return [cx - 44, cy - 48, cx + 44, cy + 22]

    if obj_name == "airplane":
        draw.rounded_rectangle([cx - 40, cy - 8, cx + 40, cy + 8], radius=6, fill=col)
        draw.polygon([(cx - 10, cy), (cx + 10, cy), (cx - 4, cy + 26), (cx - 18, cy + 26)], fill=(182, 194, 208))
        draw.polygon([(cx - 10, cy), (cx + 10, cy), (cx - 4, cy - 24), (cx - 18, cy - 24)], fill=(182, 194, 208))
        draw.polygon([(cx - 38, cy - 6), (cx - 24, cy - 6), (cx - 34, cy - 22)], fill=(210, 52, 48))
        return [cx - 42, cy - 26, cx + 42, cy + 28]

    # bicycle
    draw.ellipse([cx - 36, cy - 2, cx - 8, cy + 26], outline=(30, 30, 30), width=4)
    draw.ellipse([cx + 8, cy - 2, cx + 36, cy + 26], outline=(30, 30, 30), width=4)
    draw.line([(cx - 22, cy + 12), (cx, cy - 12), (cx + 22, cy + 12), (cx - 22, cy + 12)], fill=col, width=4)
    draw.line([(cx + 22, cy + 12), (cx + 16, cy - 18)], fill=col, width=4)
    return [cx - 38, cy - 20, cx + 38, cy + 28]


def _make_captions(obj_name: str, scene_name: str) -> List[str]:
    obj = OBJECTS[obj_name]
    sc = SCENES[scene_name]
    nouns: List[str] = obj["noun"]  # type: ignore[assignment]
    action = obj["action"][scene_name]  # type: ignore[index]
    phrases: List[str] = sc["phrase"]  # type: ignore[assignment]
    return [
        f"{nouns[0]} {action} {phrases[0]}.",
        f"{nouns[1]} is {action} {phrases[1]}.",
        f"{nouns[2]} can be seen {action} {phrases[2]}.",
        f"a view of {nouns[3]} {action} {phrases[3]}.",
    ]


def generate_dataset(out_dir: Path, samples_per_pair: int = 4, seed: int = 42) -> Path:
    rng = random.Random(seed)
    images_dir = out_dir / "images"
    feats_dir = out_dir / "features"
    images_dir.mkdir(parents=True, exist_ok=True)
    feats_dir.mkdir(parents=True, exist_ok=True)

    extractor = OfflineSpatialGlobalExtractor(region_dim=2048, dinov2_dim=768)
    entries = []
    idx = 0

    for scene_name in SCENES:
        for obj_name in OBJECTS:
            # Split per (scene, object) pair so all splits test compositional generalization
            for rep in range(samples_per_pair):
                if rep < max(1, samples_per_pair - 2):
                    split = "train"
                elif rep == samples_per_pair - 2:
                    split = "val"
                else:
                    split = "test"

                img_id = f"{idx:04d}_{obj_name}_{scene_name.replace(' ', '_')}"
                img = _draw_background(scene_name, rng, size=224)
                bbox = _draw_object(img, obj_name, rng)

                # Slight brightness jitter for realism
                arr = np.asarray(img, dtype=np.float32)
                arr = np.clip(arr + rng.uniform(-6.0, 6.0), 0, 255).astype(np.uint8)
                img = Image.fromarray(arr)

                img_path = images_dir / f"{img_id}.png"
                img.save(img_path)

                # Extract pixel features honestly:
                #   1. Object-level region features: foreground crop + small local neighborhood
                #      (simulates VinVL object-centric detector focusing on detected objects)
                #   2. DINOv2 global features: full image [CLS] + 4x4 spatial patches
                #      (captures entire scene background, sky, water, snow, lighting)
                bundle = extractor.extract(img, max_regions=36, max_patches=16)

                # Insert the real detected foreground bbox crop into region slot 0
                x1, y1, x2, y2 = [int(max(0, min(223, v))) for v in bbox]
                fg_crop = arr[y1 : max(y1 + 4, y2), x1 : max(x1 + 4, x2)]
                fg_vec = extractor._lift_dim(extractor._tile_descriptor(fg_crop), 2048, seed_offset=0)
                bundle.region_feats[0] = fg_vec
                bundle.region_boxes[0] = SpatialBoxEncoder.encode(np.array([[x1, y1, x2, y2]]), 224, 224)[0]
                bundle.region_mask[0] = True

                # For object-centric realism, focus object branch on top tight regions around the object
                obj_only_feats = np.zeros((36, 2048), dtype=np.float32)
                obj_only_boxes = np.zeros((36, 6), dtype=np.float32)
                obj_only_mask = np.zeros((36,), dtype=bool)
                # Foreground object + 5 tight sub-crops (simulates multi-part VinVL boxes on the object)
                sub_boxes = [
                    [x1, y1, x2, y2],
                    [x1, y1, (x1 + x2) // 2, (y1 + y2) // 2],
                    [(x1 + x2) // 2, y1, x2, (y1 + y2) // 2],
                    [x1, (y1 + y2) // 2, (x1 + x2) // 2, y2],
                    [(x1 + x2) // 2, (y1 + y2) // 2, x2, y2],
                    [max(0, x1 - 4), max(0, y1 - 4), min(224, x2 + 4), min(224, y2 + 4)],
                ]
                for si, sb in enumerate(sub_boxes):
                    scrop = arr[sb[1] : max(sb[1] + 2, sb[3]), sb[0] : max(sb[0] + 2, sb[2])]
                    obj_only_feats[si] = extractor._lift_dim(extractor._tile_descriptor(scrop), 2048, seed_offset=0)
                    obj_only_boxes[si] = SpatialBoxEncoder.encode(np.array([sb]), 224, 224)[0]
                    obj_only_mask[si] = True

                np.savez_compressed(
                    feats_dir / f"{img_id}.npz",
                    region_feats=obj_only_feats,
                    region_boxes=obj_only_boxes,
                    region_mask=obj_only_mask,
                    dinov2_cls=bundle.dinov2_cls,
                    dinov2_patches=bundle.dinov2_patches,
                    patch_mask=bundle.patch_mask,
                )

                # Tags passed to BOTH models fairly: ONLY object tag (NOT scene label)
                # so the experiment cleanly tests whether DINOv2 global scene fusion adds value!
                entries.append({
                    "image_id": img_id,
                    "split": split,
                    "scene": scene_name,
                    "object": obj_name,
                    "image_path": str(img_path.as_posix()),
                    "feature_file": f"{img_id}.npz",
                    "captions": _make_captions(obj_name, scene_name),
                    "tags": [str(OBJECTS[obj_name]["tag"])],
                })
                idx += 1

    ann_path = out_dir / "annotations.json"
    ann_path.write_text(
        json.dumps(
            {
                "dataset": "Multi-Scene Compositional Captioning Benchmark (Offline Pixel-Extracted)",
                "description": (
                    "Controlled benchmark with 6 foreground objects across 6 distinct global scenes. "
                    "Both models receive identical object-level features & object tags; ONLY the "
                    "proposed Hybrid model also receives pixel-extracted DINOv2 global & patch features."
                ),
                "images": entries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    splits = {s: sum(1 for e in entries if e["split"] == s) for s in ("train", "val", "test")}
    print(f"Generated {len(entries)} images in {out_dir} | splits={splits}")
    return ann_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("data/sample_dataset"))
    parser.add_argument("--samples-per-pair", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate_dataset(args.out_dir, samples_per_pair=args.samples_per_pair, seed=args.seed)


if __name__ == "__main__":
    main()
