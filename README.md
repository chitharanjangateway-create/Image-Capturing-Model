# Hybrid VinVL–DINOv2 Image Captioning Research Platform

Complete, reproducible PyTorch research implementation and AI research dashboard for:
> **"Improving Image Captioning Accuracy Using Hybrid VinVL–DINOv2 Feature Fusion over the VinVL Baseline."**

---

## 1. Research Integrity & Three Clearly Separated Model Modes

| Mode | Pipeline | Status |
|---|---|---|
| **Mode 1 — Proposed Hybrid VinVL–DINOv2** | Region features (`2048-d + 6-d box + tags`) + DINOv2 global `[CLS]` & spatial patch tokens → **Adaptive Feature Fusion (`AFFM`: FiLM + Gate + SE)** → **Bidirectional Cross-Attention (`CRM`: SwiGLU + LayerScale)** → **Transformer Decoder** (`CE` + `InfoNCE` → `SCST k=5`) | Real trainable PyTorch architecture + local checkpoint verified |
| **Mode 2 — Original VinVL Baseline** | Object-level region features (`2048-d + 6-d box + anchor tags`) → Transformer Decoder (same split, seed, optimizer, SCST schedule) | Fair ablation baseline; official `X152-C4` TSV loader built in (`load_vinvl_tsv_line`) |
| **Mode 3 — Pretrained Real-Photo Demo** | **Faster R-CNN ResNet50-FPN-v2** + **Meta DINOv2-Small** + **Pretrained BLIP** (`Salesforce/blip-image-captioning-base`) | Verified live on real photographs (e.g., `person: 99.9%` on tropical beach). **NOT** VinVL X152-C4 and **never** mixed into benchmark tables. |

> **Honesty Disclosure:** Official Microsoft VinVL `X152-C4` pretrained weights (1,848 object / 524 attribute categories) and the 113k MS COCO Karpathy dataset are **not** bundled locally. Faster R-CNN ResNet50-FPN-v2 is explicitly labeled as a substitute detector inside Mode 3.

---

## 2. Evaluation Results vs. Research Targets vs. Base Paper

### A. Measured Local Controlled Ablation (CPU Verification — NOT COCO 5k)
Dataset: `data/sample_dataset` (`144` images: `72` train / `36` val / `36` test, **zero train/val/test leakage verified** by `src/data/validate_dataset.py`). Identical seed (`42`), decoder, `26` CE + `4` SCST epochs, `beam_size=4`.

| Metric | VinVL Baseline | Proposed Hybrid | Absolute Δ | Relative % |
|---|---:|---:|---:|---:|
| **BLEU@1** | 97.40 | **100.00** | **+2.60** | **+2.67%** |
| **BLEU@2** | 97.15 | **100.00** | **+2.85** | **+2.93%** |
| **BLEU@3** | 96.86 | **100.00** | **+3.14** | **+3.24%** |
| **BLEU@4** | 96.54 | **100.00** | **+3.46** | **+3.58%** |
| **METEOR** | 97.17 | **99.97** | **+2.80** | **+2.88%** |
| **ROUGE-L** | 97.25 | **100.00** | **+2.75** | **+2.83%** |
| **CIDEr** | 32.89 | **34.65** | **+1.76** | **+5.35%** |
| **SPICE** | 47.66 | **48.62** | **+0.96** | **+2.01%** |

Learned Adaptive Fusion Gate: **57.2% Object (α) / 42.8% Global DINOv2 (1−α)**.

### B. Research Targets (Goals for Full MS COCO Karpathy 5k GPU Run — NOT Yet Achieved)

| Metric | Base paper (OSCAR+ Base, SCST) | Our Target Range |
|---|---:|---:|
| **BLEU-4** | 40.9 | **41.5–42.0** |
| **METEOR** | 30.9 | **31.2–31.5** |
| **CIDEr** | 140.4 | **143–146** |
| **SPICE** | 25.1 | **25.4–25.8** |

### C. Published Base Paper Reference (*VinVL, Zhang et al., CVPR 2021 — Tables 7 & 8*)
- **Table 7 (COCO Karpathy 5k, single model):**
  - `OSCAR+_B w/ VinVL` (CE): B@4 `38.2`, M `30.3`, C `129.3`, S `23.6`
  - `OSCAR+_L w/ VinVL` (CE): B@4 `38.5`, M `30.4`, C `130.8`, S `23.4`
  - `OSCAR+_B w/ VinVL` (SCST): B@4 `40.9`, M `30.9`, C `140.4`, S `25.1`
  - `OSCAR+_L w/ VinVL` (SCST): B@4 `41.0`, M `31.1`, C `140.9`, S `25.2`

---

## 3. Quick Start & Commands

```powershell
# 1. Start the AI Research Dashboard (http://127.0.0.1:5000)
.venv\Scripts\python.exe -u app.py

# 2. Validate dataset integrity & check zero train/val/test leakage
.venv\Scripts\python.exe -m src.data.validate_dataset --annotations data/sample_dataset/annotations.json --features-dir data/sample_dataset/features --root-dir .

# 3. Run unit tests (8 tests)
.venv\Scripts\python.exe -m pytest tests/test_pipeline.py -v

# 4. Run full fair training & ablation comparison (saves checkpoints, plots & experiment history)
.venv\Scripts\python.exe -u scripts/train_and_compare.py --config configs/default.yaml

# 5. Multi-seed beam logit ensemble (GPU COCO target push)
.venv\Scripts\python.exe scripts/ensemble_eval.py --ckpts c1.pt c2.pt c3.pt --annotations data/coco/annotations_karpathy_aligned.json --features-dir data/coco/dinov2_large_features
```

---

## 4. Dashboard Pages & REST API Endpoints

**7 Dashboard Pages** (modern dark AI research lab UI in `frontend/`):
- **Overview** — KPIs, CPU/GPU telemetry, dataset/checkpoint readiness, architecture flow, research integrity notice
- **Live Captioning** — drag-and-drop upload (`.jpg/.jpeg/.png/.webp/.bmp`, ≤16 MB), preview/remove, Mode 1/2/3 selector, beam size, progress bar, copy/download JSON, object chips, fusion bar
- **Visual Analysis** — real DINOv2 embedding stats (`dim`, `cls_l2_norm`, `patch_count`, `saliency_mean`), object boxes + saliency overlay, **interactive Chart.js per-region learned fusion gate chart**
- **Model Comparison** — side-by-side VinVL Baseline vs. Proposed Hybrid vs. optional Pretrained BLIP Demo on the same uploaded image + Jaccard word overlap
- **Training Monitor** — interactive Chart.js loss / CIDEr / BLEU@4 curves (Stage 1 CE → Stage 2 SCST)
- **Evaluation Analytics** — measured ablation table (absolute Δ + relative %), Chart.js comparison bars, separate **Research Targets** table, and CVPR 2021 base paper reference
- **Experiment History** — persistent JSON registry (`outputs/experiments.json`) with inspect modal

**REST APIs:**
`GET /api/status` · `GET /api/dataset-status` · `GET /api/evaluation` · `GET /api/report` · `GET /api/training-status` · `GET /api/experiments` · `GET /api/experiments/<id>` · `GET /api/samples` · `GET /api/predict-sample/<image_id>` · `POST /api/predict-upload` · `POST /api/compare`

---

## 5. Full MS COCO Karpathy 5k GPU Training

Open **`notebooks/Train_Hybrid_VinVL_DINOv2_COCO_Colab.ipynb`** in Google Colab (L4 / A100 / T4 GPU). It contains all **13 organized sections** covering environment setup, dependencies (+ `default-jre` for SPICE), dataset validation, official VinVL TSV check, multi-layer DINOv2-Large extraction, Adaptive Fusion + Cross-Attention + Decoder verification, Stage-1 CE + Stage-2 **Multi-Sample SCST (`k=5` leave-one-out)** training with early stopping, official `pycocoevalcap` evaluation with absolute Δ / relative % / target check, and zip checkpoint export.

---

## 6. Project Structure

```text
├── app.py                            # Modular Flask REST API + frontend server (CORS, logging, validation)
├── frontend/
│   ├── index.html                    # 7-page AI Research Laboratory UI
│   └── static/{style.css,app.js}     # Dark theme styling + Chart.js + drag-drop + API client
├── src/
│   ├── models/                       # extractors, fusion (AFFM/CRM), decoder, vinvl_baseline, hybrid_model, realtime_hybrid
│   ├── data/                         # tokenizer, dataset, prepare_coco_karpathy, validate_dataset (anti-leakage)
│   ├── metrics/evaluator.py          # BLEU-1..4, METEOR, ROUGE-L, CIDEr-D, SPICE
│   ├── training/                     # losses (CE/InfoNCE/SCST) & trainer (multi-sample SCST k=5 + early stopping)
│   ├── services/                     # system_service & experiment_service (persistent outputs/experiments.json)
│   └── utils/                        # io, seed, visualization
├── configs/                          # default.yaml & coco_karpathy_scst.yaml
├── scripts/                          # train_and_compare, evaluate, predict, extract_features, ensemble_eval, generate_sample_data
├── notebooks/                        # 13-section Train_Hybrid_VinVL_DINOv2_COCO_Colab.ipynb
├── tests/test_pipeline.py            # Automated pytest verification suite (8 tests)
├── outputs/                          # Checkpoints, comparison_report.json, experiments.json, plots
└── requirements*.txt                 # Core & GPU dependencies
```
