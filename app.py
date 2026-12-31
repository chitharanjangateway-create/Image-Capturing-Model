"""Hybrid VinVL-DINOv2 Research Platform — Flask Backend API & Static Server.

Serves the redesigned AI research dashboard from `frontend/` and exposes
validated REST API endpoints for:
  - System / hardware / checkpoint telemetry        GET  /api/status
  - Dataset integrity & anti-leakage check          GET  /api/dataset-status
  - Evaluation analytics (measured + targets)       GET  /api/evaluation & /api/report
  - Training status & history                       GET  /api/training-status
  - Experiment history registry                     GET  /api/experiments[/<exp_id>]
  - Held-out ablation samples                       GET  /api/samples
  - Single held-out sample prediction               GET  /api/predict-sample/<image_id>
  - Live image upload inference (Mode 1/2/3)        POST /api/predict-upload
  - Side-by-side 3-mode model comparison            POST /api/compare

Launch:
    .venv\\Scripts\\python.exe -u app.py
"""
from __future__ import annotations

import base64
import gc
import importlib.util
import io
import json
import logging
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from scripts.predict import build_models_from_ckpts
from src.data.validate_dataset import validate_dataset
from src.models.extractors import FeatureExtractorPipeline, VisualFeatureBundle
from src.services.experiment_service import ExperimentRegistry
from src.services.system_service import get_system_status
from src.utils.visualization import plot_cross_attention_overlay, plot_fusion_gate_weights

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("vinvl_dinov2_app")

OUT_DIR = ROOT / "outputs"
PLOTS_DIR = OUT_DIR / "plots"
UPLOAD_DIR = OUT_DIR / "web_uploads"
REPORT_PATH = OUT_DIR / "comparison_report.json"
EXPERIMENTS_PATH = OUT_DIR / "experiments.json"
BASE_CKPT = OUT_DIR / "checkpoints" / "vinvl_baseline.pt"
HYBRID_CKPT = OUT_DIR / "checkpoints" / "hybrid_vinvl_dinov2.pt"
SAMPLE_ANN = ROOT / "data" / "sample_dataset" / "annotations.json"
SAMPLE_FEATS = ROOT / "data" / "sample_dataset" / "features"
FRONTEND_DIR = ROOT / "frontend"

ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_CONTENT_MB = 16

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(
    __name__,
    static_folder=str(FRONTEND_DIR / "static"),
    static_url_path="/static",
)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_MB * 1024 * 1024

# Keep memory footprint small on low-RAM cloud hosts (e.g., Render Free 512 MB)
if os.environ.get("RENDER"):
    try:
        torch.set_num_threads(1)
    except Exception:
        pass

_STATE: Dict[str, Any] = {"loaded": False, "processed_count": 0}
_REAL_ENGINE: Any = None
_REGISTRY = ExperimentRegistry(EXPERIMENTS_PATH, report_path=REPORT_PATH)


def _real_mode_status() -> tuple[bool, str]:
    """Fast non-blocking check whether Mode 3 (Faster R-CNN + DINOv2 + BLIP) can safely run."""
    if os.environ.get("RENDER") and os.environ.get("ENABLE_REAL_MODE") != "1":
        return (
            False,
            "Mode 3 (Faster R-CNN + DINOv2 + BLIP) requires >=2–4 GB RAM and is disabled on Render Free Tier (512 MB) to prevent 502 OOM crashes. Use Mode 1 (Hybrid) or Mode 2 (Baseline), or upgrade Render instance and set ENABLE_REAL_MODE=1.",
        )
    if importlib.util.find_spec("transformers") is None:
        return (
            False,
            "Mode 3 requires the 'transformers' package (install requirements-gpu.txt) and >=2 GB RAM. Use Mode 1 (Hybrid) or Mode 2 (Baseline) on lightweight deployments.",
        )
    return True, "available"


@app.after_request
def _add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


@app.errorhandler(413)
def _too_large(_err):
    return jsonify({"error": f"Image exceeds maximum allowed size of {MAX_CONTENT_MB} MB."}), 413


@app.errorhandler(500)
def _server_error(err):
    logger.exception("Unhandled server error: %s", err)
    return jsonify({"error": "Internal server error. Check server logs."}), 500


def get_runtime() -> Dict[str, Any]:
    if not _STATE["loaded"]:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if BASE_CKPT.exists() and HYBRID_CKPT.exists():
            base_m, hyb_m, tok, cfg = build_models_from_ckpts(BASE_CKPT, HYBRID_CKPT, device)
            ext = FeatureExtractorPipeline(
                region_dim=int(cfg["features"]["region_dim"]),
                dinov2_dim=int(cfg["features"]["dinov2_dim"]),
                dinov2_model_name=str(cfg["features"].get("dinov2_model_name", "facebook/dinov2-base")),
                device=str(device),
                allow_download=False,
            )
            _STATE.update({
                "loaded": True,
                "device": device,
                "base": base_m,
                "hybrid": hyb_m,
                "tokenizer": tok,
                "cfg": cfg,
                "extractor": ext,
            })
            logger.info("Loaded custom checkpoints on %s", device)
    return _STATE


def get_real_engine():
    global _REAL_ENGINE
    if _REAL_ENGINE is None:
        from src.models.realtime_hybrid import RealPhotoHybridEngine

        _REAL_ENGINE = RealPhotoHybridEngine(
            dinov2_model_name="facebook/dinov2-small",
            blip_model_name="Salesforce/blip-image-captioning-base",
            device="auto",
        )
    return _REAL_ENGINE


def _img_to_b64(path: Path) -> str:
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _validate_upload(file_storage) -> Image.Image:
    if file_storage is None or not file_storage.filename:
        raise ValueError("No image file selected.")
    ext = Path(file_storage.filename).suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise ValueError(f"Unsupported format '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTS))}.")
    try:
        img = Image.open(file_storage.stream).convert("RGB")
        # Downscale giant smartphone photos early for fast CPU inference & low RAM
        max_side = 640
        if max(img.size) > max_side:
            img.thumbnail((max_side, max_side), Image.BILINEAR)
        return img
    except Exception as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc


def _load_samples(limit: int = 12) -> List[Dict[str, Any]]:
    if not SAMPLE_ANN.exists():
        return []
    raw = json.loads(SAMPLE_ANN.read_text(encoding="utf-8"))
    tests = [e for e in raw.get("images", []) if e.get("split") == "test"]
    return tests[:limit]


def _run_ablation_bundle(
    bundle: VisualFeatureBundle,
    image: Image.Image,
    tags_override: List[str] | None = None,
    beam_size: int = 4,
) -> Dict[str, Any]:
    st = get_runtime()
    if not st.get("loaded"):
        return {"error": "Custom checkpoints not found. Run scripts/train_and_compare.py first."}
    device = st["device"]
    cfg = st["cfg"]
    tok = st["tokenizer"]
    dcfg = cfg["data"]
    tags = tags_override if tags_override is not None else bundle.tags
    tag_ids, tag_mask = tok.encode_tags(tags, max_tags=int(dcfg["max_tags"]))

    inp = dict(
        region_feats=torch.from_numpy(bundle.region_feats).unsqueeze(0).to(device),
        region_boxes=torch.from_numpy(bundle.region_boxes).unsqueeze(0).to(device),
        region_mask=torch.from_numpy(bundle.region_mask).unsqueeze(0).to(device),
        dinov2_cls=torch.from_numpy(bundle.dinov2_cls).unsqueeze(0).to(device),
        dinov2_patches=torch.from_numpy(bundle.dinov2_patches).unsqueeze(0).to(device),
        patch_mask=torch.from_numpy(bundle.patch_mask).unsqueeze(0).to(device),
        tag_ids=torch.tensor([tag_ids], dtype=torch.long, device=device),
        tag_mask=torch.tensor([tag_mask], dtype=torch.bool, device=device),
        beam_size=max(1, min(8, beam_size)),
        max_len=int(cfg["training"]["max_gen_len"]),
    )

    t0 = time.time()
    with torch.no_grad():
        b_seq, _ = st["base"].generate(**inp)
    base_ms = round(time.time() - t0, 3)

    t1 = time.time()
    with torch.no_grad():
        h_seq, h_info = st["hybrid"].generate(**inp, return_attn=True)
    hyb_ms = round(time.time() - t1, 3)

    run_id = uuid.uuid4().hex[:8]
    attn_b64 = ""
    gate_b64 = ""
    alpha_obj = float(h_info.get("mean_alpha_obj", 0.5))
    alpha_glb = float(h_info.get("mean_alpha_global", 0.5))
    valid_n = int(bundle.region_mask.sum())

    region_alphas: List[float] = []
    if "cross_attn_weights" in h_info:
        try:
            attn_np = h_info["cross_attn_weights"][0, : max(1, valid_n)].cpu().numpy()
            ap = UPLOAD_DIR / f"{run_id}_attn.png"
            plot_cross_attention_overlay(image, attn_np, ap)
            attn_b64 = _img_to_b64(ap)
        except Exception as exc:
            logger.warning("Attention overlay skipped: %s", exc)
    if "alpha_per_region" in h_info:
        region_alphas = [round(float(a), 4) for a in h_info["alpha_per_region"][0, : max(1, valid_n)].cpu().tolist()]
        if not os.environ.get("RENDER"):
            try:
                gp = UPLOAD_DIR / f"{run_id}_gate.png"
                plot_fusion_gate_weights(alpha_obj, alpha_glb, gp, region_alphas=region_alphas)
                gate_b64 = _img_to_b64(gp)
            except Exception as exc:
                logger.warning("Gate plot skipped: %s", exc)
    gc.collect()

    return {
        "baseline_caption": tok.decode(b_seq[0].tolist()),
        "hybrid_caption": tok.decode(h_seq[0].tolist()),
        "baseline_latency_sec": base_ms,
        "hybrid_latency_sec": hyb_ms,
        "latency_sec": round(base_ms + hyb_ms, 3),
        "alpha_obj_pct": round(alpha_obj * 100.0, 1),
        "alpha_global_pct": round(alpha_glb * 100.0, 1),
        "alpha_per_region": region_alphas,
        "tags": tags,
        "extractor": bundle.extractor_info,
        "detector_note": (
            "Custom local ablation checkpoint (144-image compositional benchmark, offline pixel-extracted features). "
            "Not the original MS COCO-trained VinVL X152-C4 detector."
        ),
        "attn_plot_b64": attn_b64,
        "gate_plot_b64": gate_b64,
    }


def _jaccard_overlap(a: str, b: str) -> float:
    sa = {w.strip(".,!?").lower() for w in a.split() if w.strip(".,!?")}
    sb = {w.strip(".,!?").lower() for w in b.split() if w.strip(".,!?")}
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return round(len(sa & sb) / len(sa | sb), 4)


# ---------------- Frontend Routes ----------------
@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/plots/<path:filename>")
def serve_plot(filename: str):
    return send_from_directory(PLOTS_DIR, filename)


@app.route("/sample-image/<image_id>")
def serve_sample_image(image_id: str):
    for e in _load_samples(200):
        if e["image_id"] == image_id:
            p = Path(e["image_path"])
            if not p.is_absolute():
                p = ROOT / p
            return send_from_directory(p.parent, p.name)
    return jsonify({"error": "Sample image not found"}), 404


# ---------------- Research Telemetry & Registry APIs ----------------
@app.route("/api/status")
def api_status():
    data = get_system_status(ROOT, processed_count=int(_STATE["processed_count"]))
    ok, reason = _real_mode_status()
    data["real_mode_available"] = ok
    data["real_mode_reason"] = reason
    return jsonify(data)


@app.route("/api/dataset-status")
def api_dataset_status():
    sample_val = validate_dataset(SAMPLE_ANN, SAMPLE_FEATS, ROOT) if SAMPLE_ANN.exists() else {"valid": False}
    coco_ann = ROOT / "data" / "coco" / "annotations_karpathy_aligned.json"
    coco_val = validate_dataset(coco_ann, ROOT / "data" / "coco" / "dinov2_large_features", ROOT) if coco_ann.exists() else {
        "valid": False,
        "note": "MS COCO Karpathy aligned features not present locally. Use Colab GPU notebook.",
    }
    return jsonify({"local_ablation": sample_val, "coco_karpathy": coco_val})


@app.route("/api/evaluation")
@app.route("/api/report")
def api_evaluation():
    if not REPORT_PATH.exists():
        return jsonify({"error": "No evaluation report found yet."}), 404
    rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    mt = rep.get("measured_test_metrics", {})
    if "relative_improvement_pct" not in mt and mt.get("vinvl_baseline") and mt.get("improvement_delta"):
        bm = mt["vinvl_baseline"]
        rel = {}
        for k, d in mt["improvement_delta"].items():
            bv = float(bm.get(k, 0.0))
            rel[k] = round((float(d) / bv) * 100.0, 2) if bv > 0 else 0.0
        mt["relative_improvement_pct"] = rel
    return jsonify(rep)


@app.route("/api/training-status")
def api_training_status():
    st = get_system_status(ROOT, processed_count=int(_STATE["processed_count"]))
    history = None
    if REPORT_PATH.exists():
        rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        history = rep.get("training_history")
    return jsonify({
        "training": st["training"],
        "hardware": st["hardware"],
        "checkpoints": st["checkpoints"],
        "history": history,
    })


@app.route("/api/experiments")
def api_experiments():
    return jsonify({"experiments": _REGISTRY.list_experiments()})


@app.route("/api/experiments/<exp_id>")
def api_experiment_detail(exp_id: str):
    item = _REGISTRY.get_experiment(exp_id)
    if item is None:
        return jsonify({"error": "Experiment not found"}), 404
    return jsonify(item)


@app.route("/api/samples")
def api_samples():
    return jsonify({"samples": _load_samples(12)})


# ---------------- Inference & Comparison APIs ----------------
@app.route("/api/predict-sample/<image_id>")
def api_predict_sample(image_id: str):
    beam = int(request.args.get("beam_size", 4))
    raw = json.loads(SAMPLE_ANN.read_text(encoding="utf-8"))
    entry = next((e for e in raw["images"] if e["image_id"] == image_id), None)
    if entry is None:
        return jsonify({"error": "Sample not found"}), 404

    feat_p = SAMPLE_FEATS / entry["feature_file"]
    data = np.load(feat_p, allow_pickle=False)
    bundle = VisualFeatureBundle(
        region_feats=data["region_feats"],
        region_boxes=data["region_boxes"],
        region_mask=data["region_mask"],
        dinov2_cls=data["dinov2_cls"],
        dinov2_patches=data["dinov2_patches"],
        patch_mask=data["patch_mask"],
        tags=list(entry.get("tags", [])),
        extractor_info="preextracted_sample_npz",
    )
    img_p = Path(entry["image_path"])
    if not img_p.is_absolute():
        img_p = ROOT / img_p
    image = Image.open(img_p).convert("RGB")
    res = _run_ablation_bundle(bundle, image, tags_override=entry.get("tags", []), beam_size=beam)
    res["mode"] = "hybrid"
    res["reference"] = entry["captions"][0] if entry.get("captions") else ""
    res["scene"] = entry.get("scene", "")
    _STATE["processed_count"] += 1
    return jsonify(res)


@app.route("/api/predict-upload", methods=["POST"])
def api_predict_upload():
    try:
        image = _validate_upload(request.files.get("image"))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    beam = int(request.form.get("beam_size", 4))
    mode = str(request.form.get("mode", "real")).lower()
    if mode not in {"real", "hybrid", "baseline", "ablation"}:
        return jsonify({"error": f"Unknown mode: {mode}"}), 400

    _STATE["processed_count"] += 1
    if mode == "real":
        ok, reason = _real_mode_status()
        if not ok:
            return jsonify({"error": reason, "code": "real_mode_unavailable"}), 400
        eng = get_real_engine()
        run_id = uuid.uuid4().hex[:8]
        out = eng.analyze(image, UPLOAD_DIR, run_id=run_id, beam_size=beam)
        attn_b64 = _img_to_b64(Path(out.dinov2_attn_path)) if out.dinov2_attn_path else ""
        gc.collect()
        return jsonify({
            "mode": "real",
            "baseline_caption": out.baseline_caption,
            "hybrid_caption": out.hybrid_caption,
            "detected_objects": out.detected_objects,
            "alpha_obj_pct": out.alpha_obj_pct,
            "alpha_global_pct": out.alpha_global_pct,
            "extractor": out.extractor_info,
            "dinov2_stats": out.dinov2_stats,
            "detector_note": out.detector_note,
            "latency_sec": out.latency_sec,
            "attn_plot_b64": attn_b64,
            "gate_plot_b64": "",
        })

    st = get_runtime()
    if not st.get("loaded"):
        return jsonify({"error": "Custom checkpoints not loaded"}), 500
    dcfg = st["cfg"]["data"]
    bundle = st["extractor"].extract(
        image, max_regions=int(dcfg["max_regions"]), max_patches=int(dcfg["max_patches"])
    )
    res = _run_ablation_bundle(bundle, image, beam_size=beam)
    res["mode"] = "baseline" if mode == "baseline" else "hybrid"
    return jsonify(res)


@app.route("/api/compare", methods=["POST"])
def api_compare():
    try:
        image = _validate_upload(request.files.get("image"))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    include_blip = str(request.form.get("include_blip", "1")) in {"1", "true", "yes"}
    beam = int(request.form.get("beam_size", 4))
    _STATE["processed_count"] += 1

    st = get_runtime()
    if not st.get("loaded"):
        return jsonify({"error": "Custom checkpoints not loaded"}), 500
    dcfg = st["cfg"]["data"]
    bundle = st["extractor"].extract(
        image, max_regions=int(dcfg["max_regions"]), max_patches=int(dcfg["max_patches"])
    )
    ab = _run_ablation_bundle(bundle, image, beam_size=beam)

    payload: Dict[str, Any] = {
        "vinvl_baseline": {
            "caption": ab["baseline_caption"],
            "latency_sec": ab["baseline_latency_sec"],
            "model": "VinVL Baseline (Custom Local Checkpoint)",
        },
        "hybrid_vinvl_dinov2": {
            "caption": ab["hybrid_caption"],
            "latency_sec": ab["hybrid_latency_sec"],
            "alpha_obj_pct": ab["alpha_obj_pct"],
            "alpha_global_pct": ab["alpha_global_pct"],
            "model": "Proposed Hybrid VinVL-DINOv2 (Custom Local Checkpoint)",
        },
        "semantic_overlap": {
            "baseline_vs_hybrid_jaccard": _jaccard_overlap(ab["baseline_caption"], ab["hybrid_caption"]),
        },
        "detector_note": ab["detector_note"],
    }

    if include_blip:
        ok, reason = _real_mode_status()
        if not ok:
            payload["blip_demo_note"] = reason
        else:
            eng = get_real_engine()
            run_id = uuid.uuid4().hex[:8]
            out = eng.analyze(image, UPLOAD_DIR, run_id=run_id, beam_size=beam)
            payload["blip_demo"] = {
                "caption": out.hybrid_caption,
                "baseline_blip_caption": out.baseline_caption,
                "latency_sec": out.latency_sec,
                "model": "Mode 3 Pretrained Demo (Faster R-CNN + DINOv2 + BLIP — NOT Hybrid Benchmark)",
            }
            payload["detected_objects"] = out.detected_objects
            payload["dinov2_stats"] = out.dinov2_stats
            gc.collect()

    return jsonify(payload)


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "0.0.0.0")
    logger.info("Starting Hybrid VinVL-DINOv2 Research Platform at http://%s:%d", host, port)
    app.run(host=host, port=port, debug=False)
