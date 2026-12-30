"""Fair end-to-end training & comparison script: VinVL Baseline vs. Hybrid VinVL-DINOv2.

Runs BOTH models on the exact same dataset split, seed, optimizer, label smoothing,
SCST CIDEr-D optimization schedule, beam search decoder, and evaluation metrics.
Saves:
  - outputs/checkpoints/vinvl_baseline.pt
  - outputs/checkpoints/hybrid_vinvl_dinov2.pt
  - outputs/tokenizer.json
  - outputs/comparison_report.json
  - outputs/comparison_table.csv
  - outputs/plots/metric_comparison.png
  - outputs/plots/training_curves.png
  - outputs/plots/fusion_gate_weights.png
  - outputs/plots/qualitative_comparison.png
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from typing import Dict, List

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import CaptionDataset, collect_train_captions, collate_captions
from src.data.tokenizer import WordTokenizer
from src.models.hybrid_model import HybridVinVLDINOv2Model
from src.models.vinvl_baseline import VinVLBaselineModel
from src.training.trainer import CaptionTrainer
from src.utils.io import load_yaml, save_checkpoint, save_json
from src.utils.seed import set_seed
from src.utils.visualization import (
    plot_fusion_gate_weights,
    plot_metric_comparison,
    plot_qualitative_grid,
    plot_training_curves,
)


# Exact published benchmark numbers copied verbatim from the uploaded CVPR 2021 VinVL PDF
PUBLISHED_VINVL_PAPER_BENCHMARKS = {
    "source": "Zhang et al., 'VinVL: Revisiting Visual Representations in Vision-Language Models', CVPR 2021",
    "coco_karpathy_5k_table7": {
        "OSCAR+_B_VinVL_CE": {"BLEU@4": 38.2, "METEOR": 30.3, "CIDEr": 129.3, "SPICE": 23.6},
        "OSCAR+_L_VinVL_CE": {"BLEU@4": 38.5, "METEOR": 30.4, "CIDEr": 130.8, "SPICE": 23.4},
        "OSCAR+_B_VinVL_SCST": {"BLEU@4": 40.9, "METEOR": 30.9, "CIDEr": 140.4, "SPICE": 25.1},
        "OSCAR+_L_VinVL_SCST": {"BLEU@4": 41.0, "METEOR": 31.1, "CIDEr": 140.9, "SPICE": 25.2},
    },
    "coco_online_40k_table8": {
        "OSCAR+_VinVL_c5": {"BLEU@4": 40.4, "METEOR": 30.6, "ROUGE-L": 60.4, "CIDEr-D": 134.7},
        "OSCAR+_VinVL_c40": {"BLEU@4": 74.9, "METEOR": 40.8, "ROUGE-L": 76.8, "CIDEr-D": 138.7},
    },
}

# Proposed COCO Karpathy 5k targets vs. VinVL OSCAR+ Base (SCST, Table 7)
PROPOSED_TARGETS_VS_OSCAR_BASE = {
    "reference_model": "OSCAR+_B w/ VinVL (CIDEr SCST, CVPR 2021 Table 7)",
    "metrics": {
        "BLEU@4": {"base_paper": 40.9, "target_low": 41.5, "target_high": 42.0, "target_label": "41.5–42.0"},
        "METEOR": {"base_paper": 30.9, "target_low": 31.2, "target_high": 31.5, "target_label": "31.2–31.5"},
        "CIDEr": {"base_paper": 140.4, "target_low": 143.0, "target_high": 146.0, "target_label": "143–146"},
        "SPICE": {"base_paper": 25.1, "target_low": 25.4, "target_high": 25.8, "target_label": "25.4–25.8"},
    },
}


def resolve_device(pref: str) -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & Compare VinVL Baseline vs Hybrid VinVL-DINOv2")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--ce-epochs", type=int, default=None)
    parser.add_argument("--scst-epochs", type=int, default=None)
    parser.add_argument("--fusion-type", type=str, default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(cfg.get("device", "auto"))
    print(f"Running on device: {device} | seed={seed}")

    dcfg = cfg["data"]
    fcfg = cfg["features"]
    mcfg = cfg["model"]
    tcfg = cfg["training"]

    ce_epochs = args.ce_epochs if args.ce_epochs is not None else int(tcfg["ce_epochs"])
    scst_epochs = args.scst_epochs if args.scst_epochs is not None else int(tcfg["scst_epochs"])
    fusion_type = args.fusion_type if args.fusion_type is not None else str(mcfg["fusion_type"])
    enable_scst = bool(tcfg.get("enable_scst", True)) and scst_epochs > 0

    out_dir = ROOT / cfg["output"]["dir"]
    ckpt_dir = out_dir / "checkpoints"
    plots_dir = out_dir / "plots"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    ann_file = ROOT / dcfg["annotations_file"]
    feats_dir = ROOT / dcfg["features_dir"]
    if not ann_file.exists():
        print(f"Dataset not found at {ann_file}. Generating offline multi-scene benchmark...")
        from scripts.generate_sample_data import generate_dataset
        generate_dataset(ann_file.parent, samples_per_pair=5, seed=seed)

    # Build vocabulary strictly from training split (no test leakage)
    train_texts = collect_train_captions(ann_file, train_split="train")
    tokenizer = WordTokenizer.build(train_texts, min_freq=int(dcfg.get("min_word_freq", 1)))
    vocab_path = out_dir / "tokenizer.json"
    tokenizer.save(vocab_path)
    print(f"Built tokenizer with vocab_size={len(tokenizer)}")

    common_ds = dict(
        annotations_file=ann_file,
        features_dir=feats_dir,
        tokenizer=tokenizer,
        max_regions=int(dcfg["max_regions"]),
        max_patches=int(dcfg["max_patches"]),
        max_caption_len=int(dcfg["max_caption_len"]),
        max_tags=int(dcfg["max_tags"]),
        region_dim=int(fcfg["region_dim"]),
        dinov2_dim=int(fcfg["dinov2_dim"]),
    )
    train_ds = CaptionDataset(split="train", is_train=True, **common_ds)
    scst_ds = CaptionDataset(split="train", is_train=False, **common_ds)
    val_ds = CaptionDataset(split="val", is_train=False, **common_ds)
    test_ds = CaptionDataset(split="test", is_train=False, **common_ds)

    bs = int(dcfg["batch_size"])
    nw = int(dcfg.get("num_workers", 0))
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, collate_fn=collate_captions, num_workers=nw)
    scst_loader = DataLoader(scst_ds, batch_size=bs, shuffle=True, collate_fn=collate_captions, num_workers=nw)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, collate_fn=collate_captions, num_workers=nw)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, collate_fn=collate_captions, num_workers=nw)
    corpus_refs = [s["references"] for s in scst_ds.samples]
    print(f"Split sizes -> train_pairs={len(train_ds)}, train_imgs={len(scst_ds)}, val_imgs={len(val_ds)}, test_imgs={len(test_ds)}")

    # ---------------- 1. Train VinVL Baseline (Comparison C) ----------------
    print("\n================ TRAINING MODEL 1: VinVL Baseline (Object Only) ================")
    set_seed(seed)
    baseline_model = VinVLBaselineModel(
        vocab_size=len(tokenizer),
        region_dim=int(fcfg["region_dim"]),
        box_dim=int(fcfg["box_dim"]),
        d_model=int(mcfg["d_model"]),
        nhead=int(mcfg["nhead"]),
        num_decoder_layers=int(mcfg["num_decoder_layers"]),
        dim_feedforward=int(mcfg["dim_feedforward"]),
        dropout=float(mcfg["dropout"]),
        max_len=int(dcfg["max_caption_len"]) + 8,
        use_semantic_tags=bool(mcfg["use_semantic_tags"]),
        pad_id=tokenizer.pad_id,
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
    )
    base_params = count_params(baseline_model)
    base_trainer = CaptionTrainer(
        model=baseline_model,
        tokenizer=tokenizer,
        device=device,
        label_smoothing=float(tcfg["label_smoothing"]),
        align_loss_weight=float(tcfg.get("align_loss_weight", 0.15)),
        grad_clip=float(tcfg["grad_clip"]),
        amp_bf16=bool(tcfg.get("amp_bf16", False)),
    )
    base_train_info = base_trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        scst_loader=scst_loader,
        ce_epochs=ce_epochs,
        ce_lr=float(tcfg["ce_lr"]),
        weight_decay=float(tcfg["weight_decay"]),
        warmup_ratio=float(tcfg["warmup_ratio"]),
        enable_scst=enable_scst,
        scst_epochs=scst_epochs,
        scst_lr=float(tcfg["scst_lr"]),
        scst_sample_k=int(tcfg.get("scst_sample_k", 1)),
        beam_size=int(tcfg["beam_size"]),
        max_gen_len=int(tcfg["max_gen_len"]),
        length_penalty=float(tcfg["length_penalty"]),
        repetition_penalty=float(tcfg["repetition_penalty"]),
        corpus_refs=corpus_refs,
        label="VinVL-Base",
    )
    base_metrics, base_preds, test_refs, _ = base_trainer.evaluate(
        test_loader,
        beam_size=int(tcfg["beam_size"]),
        max_len=int(tcfg["max_gen_len"]),
        length_penalty=float(tcfg["length_penalty"]),
        repetition_penalty=float(tcfg["repetition_penalty"]),
        corpus_refs=corpus_refs,
    )
    save_checkpoint(baseline_model, cfg, vocab_path, base_metrics, ckpt_dir / "vinvl_baseline.pt")

    # ---------------- 2. Train Existing VinVL + DINOv2 (Simple Concat, No Cross-Attn) ----------------
    print("\n================ TRAINING MODEL 2: Existing VinVL + DINOv2 (Simple Concat) ================")
    set_seed(seed)
    concat_model = HybridVinVLDINOv2Model(
        vocab_size=len(tokenizer),
        region_dim=int(fcfg["region_dim"]),
        box_dim=int(fcfg["box_dim"]),
        dinov2_dim=int(fcfg["dinov2_dim"]),
        d_model=int(mcfg["d_model"]),
        nhead=int(mcfg["nhead"]),
        num_decoder_layers=int(mcfg["num_decoder_layers"]),
        dim_feedforward=int(mcfg["dim_feedforward"]),
        dropout=float(mcfg["dropout"]),
        max_len=int(dcfg["max_caption_len"]) + 8,
        fusion_type="concat",
        cross_attn_layers=0,
        bidirectional_cross_attn=False,
        use_semantic_tags=bool(mcfg["use_semantic_tags"]),
        use_global_cls=True,
        use_patch_tokens=False,
        pad_id=tokenizer.pad_id,
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
    )
    concat_params = count_params(concat_model)
    concat_trainer = CaptionTrainer(
        model=concat_model,
        tokenizer=tokenizer,
        device=device,
        label_smoothing=float(tcfg["label_smoothing"]),
        align_loss_weight=float(tcfg.get("align_loss_weight", 0.15)),
        grad_clip=float(tcfg["grad_clip"]),
        amp_bf16=bool(tcfg.get("amp_bf16", False)),
    )
    concat_train_info = concat_trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        scst_loader=scst_loader,
        ce_epochs=ce_epochs,
        ce_lr=float(tcfg["ce_lr"]),
        weight_decay=float(tcfg["weight_decay"]),
        warmup_ratio=float(tcfg["warmup_ratio"]),
        enable_scst=enable_scst,
        scst_epochs=scst_epochs,
        scst_lr=float(tcfg["scst_lr"]),
        scst_sample_k=int(tcfg.get("scst_sample_k", 1)),
        early_stop_patience=int(tcfg.get("early_stop_patience", 0)),
        beam_size=int(tcfg["beam_size"]),
        max_gen_len=int(tcfg["max_gen_len"]),
        length_penalty=float(tcfg["length_penalty"]),
        repetition_penalty=float(tcfg["repetition_penalty"]),
        corpus_refs=corpus_refs,
        label="Concat-V-D",
    )
    concat_metrics, concat_preds, _, _ = concat_trainer.evaluate(
        test_loader,
        beam_size=int(tcfg["beam_size"]),
        max_len=int(tcfg["max_gen_len"]),
        length_penalty=float(tcfg["length_penalty"]),
        repetition_penalty=float(tcfg["repetition_penalty"]),
        corpus_refs=corpus_refs,
    )
    save_checkpoint(concat_model, cfg, vocab_path, concat_metrics, ckpt_dir / "existing_vinvl_dinov2_concat.pt")

    # ---------------- 3. Train Hybrid VinVL-DINOv2 (Innovation I) ----------------
    print(f"\n================ TRAINING MODEL 3: Proposed Hybrid VinVL-DINOv2 ({fusion_type}) ================")
    set_seed(seed)
    hybrid_model = HybridVinVLDINOv2Model(
        vocab_size=len(tokenizer),
        region_dim=int(fcfg["region_dim"]),
        box_dim=int(fcfg["box_dim"]),
        dinov2_dim=int(fcfg["dinov2_dim"]),
        d_model=int(mcfg["d_model"]),
        nhead=int(mcfg["nhead"]),
        num_decoder_layers=int(mcfg["num_decoder_layers"]),
        dim_feedforward=int(mcfg["dim_feedforward"]),
        dropout=float(mcfg["dropout"]),
        max_len=int(dcfg["max_caption_len"]) + 8,
        fusion_type=fusion_type,
        cross_attn_layers=int(mcfg["cross_attn_layers"]),
        bidirectional_cross_attn=bool(mcfg.get("bidirectional_cross_attn", True)),
        use_semantic_tags=bool(mcfg["use_semantic_tags"]),
        use_global_cls=bool(mcfg.get("use_global_cls", True)),
        use_patch_tokens=bool(mcfg.get("use_patch_tokens", True)),
        layer_scale_init=float(mcfg.get("layer_scale_init", 0.1)),
        pad_id=tokenizer.pad_id,
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
    )
    hybrid_params = count_params(hybrid_model)
    hybrid_trainer = CaptionTrainer(
        model=hybrid_model,
        tokenizer=tokenizer,
        device=device,
        label_smoothing=float(tcfg["label_smoothing"]),
        align_loss_weight=float(tcfg.get("align_loss_weight", 0.15)),
        grad_clip=float(tcfg["grad_clip"]),
        amp_bf16=bool(tcfg.get("amp_bf16", False)),
    )
    hybrid_train_info = hybrid_trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        scst_loader=scst_loader,
        ce_epochs=ce_epochs,
        ce_lr=float(tcfg["ce_lr"]),
        weight_decay=float(tcfg["weight_decay"]),
        warmup_ratio=float(tcfg["warmup_ratio"]),
        enable_scst=enable_scst,
        scst_epochs=scst_epochs,
        scst_lr=float(tcfg["scst_lr"]),
        scst_sample_k=int(tcfg.get("scst_sample_k", 1)),
        beam_size=int(tcfg["beam_size"]),
        max_gen_len=int(tcfg["max_gen_len"]),
        length_penalty=float(tcfg["length_penalty"]),
        repetition_penalty=float(tcfg["repetition_penalty"]),
        corpus_refs=corpus_refs,
        label="Hybrid-V-D",
    )
    hybrid_metrics, hybrid_preds, _, hybrid_diag = hybrid_trainer.evaluate(
        test_loader,
        beam_size=int(tcfg["beam_size"]),
        max_len=int(tcfg["max_gen_len"]),
        length_penalty=float(tcfg["length_penalty"]),
        repetition_penalty=float(tcfg["repetition_penalty"]),
        corpus_refs=corpus_refs,
    )
    save_checkpoint(hybrid_model, cfg, vocab_path, hybrid_metrics, ckpt_dir / "hybrid_vinvl_dinov2.pt")

    # ---------------- 3. Compute Gains & Save Reports/Plots ----------------
    metric_keys = ["BLEU@1", "BLEU@2", "BLEU@3", "BLEU@4", "METEOR", "ROUGE-L", "CIDEr", "SPICE"]
    deltas: Dict[str, float] = {
        k: round(float(hybrid_metrics[k]) - float(base_metrics[k]), 2) for k in metric_keys
    }
    relative_pct: Dict[str, float] = {
        k: round((deltas[k] / float(base_metrics[k])) * 100.0, 2) if float(base_metrics[k]) > 0 else 0.0
        for k in metric_keys
    }
    deltas_vs_concat: Dict[str, float] = {
        k: round(float(hybrid_metrics[k]) - float(concat_metrics[k]), 2) for k in metric_keys
    }
    relative_vs_concat_pct: Dict[str, float] = {
        k: round((deltas_vs_concat[k] / float(concat_metrics[k])) * 100.0, 2) if float(concat_metrics[k]) > 0 else 0.0
        for k in metric_keys
    }

    qualitative: List[Dict[str, str]] = []
    for sample in test_ds.samples[:8]:
        iid = sample["image_id"]
        qualitative.append({
            "image_id": iid,
            "image_path": sample["image_path"],
            "scene": sample.get("scene", ""),
            "reference": test_refs[iid][0] if test_refs.get(iid) else "",
            "baseline_caption": base_preds.get(iid, ""),
            "hybrid_caption": hybrid_preds.get(iid, ""),
        })

    # Inspect per-region alpha gate on first test sample for visualization
    first_item = test_ds[0]
    hybrid_model.eval()
    with torch.no_grad():
        _, first_info = hybrid_model.generate(
            region_feats=first_item["region_feats"].unsqueeze(0).to(device),
            region_boxes=first_item["region_boxes"].unsqueeze(0).to(device),
            region_mask=first_item["region_mask"].unsqueeze(0).to(device),
            dinov2_cls=first_item["dinov2_cls"].unsqueeze(0).to(device),
            dinov2_patches=first_item["dinov2_patches"].unsqueeze(0).to(device),
            patch_mask=first_item["patch_mask"].unsqueeze(0).to(device),
            tag_ids=first_item["tag_ids"].unsqueeze(0).to(device),
            tag_mask=first_item["tag_mask"].unsqueeze(0).to(device),
            beam_size=1,
            max_len=16,
            return_attn=True,
        )

    region_alphas = []
    if "alpha_per_region" in first_info:
        valid_len = int(first_item["region_mask"].sum().item())
        region_alphas = first_info["alpha_per_region"][0, :valid_len].cpu().tolist()

    report = {
        "experiment_info": {
            "dataset": str(ann_file.as_posix()),
            "device": str(device),
            "seed": seed,
            "fusion_type": fusion_type,
            "ce_epochs": ce_epochs,
            "scst_epochs": scst_epochs if enable_scst else 0,
            "beam_size": int(tcfg["beam_size"]),
            "train_pairs": len(train_ds),
            "val_images": len(val_ds),
            "test_images": len(test_ds),
            "baseline_params": base_params,
            "concat_params": concat_params,
            "hybrid_params": hybrid_params,
            "baseline_train_time_sec": base_train_info["train_time_sec"],
            "concat_train_time_sec": concat_train_info["train_time_sec"],
            "hybrid_train_time_sec": hybrid_train_info["train_time_sec"],
        },
        "measured_test_metrics": {
            "vinvl_baseline": base_metrics,
            "existing_vinvl_dinov2_concat": concat_metrics,
            "hybrid_vinvl_dinov2": hybrid_metrics,
            "improvement_delta": deltas,
            "relative_improvement_pct": relative_pct,
            "improvement_vs_concat_delta": deltas_vs_concat,
            "relative_vs_concat_pct": relative_vs_concat_pct,
        },
        "fusion_diagnostics": {
            "mean_alpha_obj": hybrid_diag.get("mean_alpha_obj", 0.5),
            "mean_alpha_global": hybrid_diag.get("mean_alpha_global", 0.5),
            "sample_region_alphas": [round(a, 4) for a in region_alphas],
        },
        "training_history": {
            "vinvl_baseline": base_train_info["history"],
            "existing_vinvl_dinov2_concat": concat_train_info["history"],
            "hybrid_vinvl_dinov2": hybrid_train_info["history"],
        },
        "qualitative_examples": qualitative,
        "proposed_targets": PROPOSED_TARGETS_VS_OSCAR_BASE,
        "published_base_paper_reference": PUBLISHED_VINVL_PAPER_BENCHMARKS,
    }
    save_json(report, out_dir / "comparison_report.json")

    from src.services.experiment_service import ExperimentRegistry
    ExperimentRegistry(out_dir / "experiments.json").record({
        "model_version": f"Hybrid VinVL–DINOv2 ({fusion_type})",
        "baseline_model": "VinVL Baseline (Object Features Only)",
        "dataset_version": ann_file.parent.name,
        "dataset_scope": str(ann_file.as_posix()),
        "config": report["experiment_info"],
        "checkpoints": {
            "baseline": str((ckpt_dir / "vinvl_baseline.pt").as_posix()),
            "hybrid": str((ckpt_dir / "hybrid_vinvl_dinov2.pt").as_posix()),
        },
        "metrics": report["measured_test_metrics"],
        "fusion_diagnostics": report["fusion_diagnostics"],
        "status": "completed",
    })

    csv_path = out_dir / "comparison_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "VinVL Baseline", f"Hybrid VinVL-DINOv2 ({fusion_type})", "Delta (Hybrid - Base)"])
        for k in metric_keys:
            d = deltas[k]
            writer.writerow([k, base_metrics[k], hybrid_metrics[k], f"{d:+.2f}"])

    if cfg["output"].get("save_plots", True):
        plot_metric_comparison(base_metrics, hybrid_metrics, plots_dir / "metric_comparison.png")
        plot_training_curves(base_train_info["history"], hybrid_train_info["history"], plots_dir / "training_curves.png")
        plot_fusion_gate_weights(
            hybrid_diag.get("mean_alpha_obj", 0.5),
            hybrid_diag.get("mean_alpha_global", 0.5),
            plots_dir / "fusion_gate_weights.png",
            region_alphas=region_alphas,
        )
        plot_qualitative_grid(qualitative, plots_dir / "qualitative_comparison.png")

    # Pretty console summary (3-way fair ablation)
    print("\n================ FINAL MEASURED TEST RESULTS (3-WAY ABLATION) ================")
    print(f"{'Metric':<10} | {'VinVL Base':>10} | {'Concat V+D':>10} | {'Proposed':>10} | {'vs Concat':>10} | {'vs Base':>10}")
    print("-" * 76)
    for k in metric_keys:
        print(
            f"{k:<10} | {float(base_metrics[k]):>10.2f} | {float(concat_metrics[k]):>10.2f} | "
            f"{float(hybrid_metrics[k]):>10.2f} | {deltas_vs_concat[k]:>+10.2f} | {deltas[k]:>+10.2f}"
        )
    print("-" * 76)
    print(f"Adaptive Fusion Mean Gate -> Object (α): {hybrid_diag.get('mean_alpha_obj', 0.0)*100:.1f}% | Global (1-α): {hybrid_diag.get('mean_alpha_global', 0.0)*100:.1f}%")
    print(f"Backend: {hybrid_metrics['evaluator_backend']}")
    print(f"Reports & plots saved to: {out_dir}")


if __name__ == "__main__":
    main()
