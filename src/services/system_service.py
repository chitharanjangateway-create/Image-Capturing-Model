"""Real-time system, hardware, model checkpoint, and dataset readiness status."""
from __future__ import annotations

import json
import os
import platform
from pathlib import Path
from typing import Any, Dict

import torch


def _ckpt_info(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"exists": False, "path": str(path.as_posix()), "size_mb": 0.0}
    return {
        "exists": True,
        "path": str(path.as_posix()),
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "modified_ts": int(path.stat().st_mtime),
    }


def _hf_cache_present(repo_slug: str) -> bool:
    cache_root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    target = cache_root / f"models--{repo_slug.replace('/', '--')}"
    return target.exists()


def get_system_status(root: Path, processed_count: int = 0) -> Dict[str, Any]:
    out_dir = root / "outputs"
    base_ckpt = out_dir / "checkpoints" / "vinvl_baseline.pt"
    hyb_ckpt = out_dir / "checkpoints" / "hybrid_vinvl_dinov2.pt"
    report_path = out_dir / "comparison_report.json"
    sample_ann = root / "data" / "sample_dataset" / "annotations.json"
    coco_ann = root / "data" / "coco" / "annotations_karpathy_aligned.json"
    coco_raw = root / "data" / "coco" / "dataset_coco.json"
    vinvl_tsv = root / "data" / "coco" / "vinvl_features" / "features.tsv"

    cuda_avail = torch.cuda.is_available()
    gpu_info: Dict[str, Any] = {"available": cuda_avail}
    if cuda_avail:
        props = torch.cuda.get_device_properties(0)
        gpu_info.update({
            "name": torch.cuda.get_device_name(0),
            "memory_total_gb": round(props.total_memory / (1024 ** 3), 2),
            "memory_allocated_gb": round(torch.cuda.memory_allocated(0) / (1024 ** 3), 2),
            "memory_reserved_gb": round(torch.cuda.memory_reserved(0) / (1024 ** 3), 2),
        })

    sample_stats = {"available": False}
    if sample_ann.exists():
        try:
            raw = json.loads(sample_ann.read_text(encoding="utf-8"))
            imgs = raw.get("images", [])
            sample_stats = {
                "available": True,
                "name": raw.get("dataset", "sample_dataset"),
                "total_images": len(imgs),
                "splits": {
                    s: sum(1 for e in imgs if e.get("split") == s)
                    for s in ("train", "val", "test")
                },
            }
        except Exception:
            sample_stats = {"available": False}

    eval_status = {"available": False}
    if report_path.exists():
        try:
            rep = json.loads(report_path.read_text(encoding="utf-8"))
            eval_status = {
                "available": True,
                "backend": rep.get("measured_test_metrics", {}).get("hybrid_vinvl_dinov2", {}).get("evaluator_backend", ""),
                "test_images": rep.get("experiment_info", {}).get("test_images", 0),
                "dataset_scope": "Offline Compositional Benchmark (144 imgs)",
            }
        except Exception:
            pass

    return {
        "hardware": {
            "device": "cuda" if cuda_avail else "cpu",
            "cpu_count": os.cpu_count() or 1,
            "platform": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "gpu": gpu_info,
        },
        "checkpoints": {
            "vinvl_baseline_custom": _ckpt_info(base_ckpt),
            "hybrid_vinvl_dinov2_custom": _ckpt_info(hyb_ckpt),
            "official_vinvl_x152_c4_tsv": _ckpt_info(vinvl_tsv),
        },
        "pretrained_cache": {
            "dinov2_small": _hf_cache_present("facebook/dinov2-small"),
            "blip_base": _hf_cache_present("Salesforce/blip-image-captioning-base"),
            "faster_rcnn_fpnv2": (Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth").exists(),
        },
        "datasets": {
            "local_ablation": sample_stats,
            "coco_karpathy": {
                "aligned_ready": coco_ann.exists(),
                "raw_karpathy_json": coco_raw.exists(),
                "vinvl_tsv_present": vinvl_tsv.exists(),
            },
        },
        "training": {
            "state": "idle",
            "last_run_completed": hyb_ckpt.exists(),
            "note": "Use scripts/train_and_compare.py (local) or Colab GPU notebook (MS COCO Karpathy).",
        },
        "evaluation": eval_status,
        "processed_images_session": processed_count,
        "research_integrity": {
            "vinvl_x152_c4_reproduced_locally": False,
            "substitute_detector_note": (
                "Official VinVL X152-C4 weights/TSV are not present locally. "
                "Mode 3 uses torchvision Faster R-CNN ResNet50-FPN-v2 + Meta DINOv2-Small + BLIP "
                "as a clearly separated real-photo demonstration pipeline."
            ),
        },
    }
