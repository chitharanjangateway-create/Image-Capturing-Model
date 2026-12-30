"""Standalone evaluation script comparing saved checkpoints on a split."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.predict import build_models_from_ckpts
from src.data.dataset import CaptionDataset, collect_train_captions, collate_captions
from src.training.trainer import CaptionTrainer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, default=ROOT / "data/sample_dataset/annotations.json")
    parser.add_argument("--features-dir", type=Path, default=ROOT / "data/sample_dataset/features")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--baseline-ckpt", type=Path, default=ROOT / "outputs/checkpoints/vinvl_baseline.pt")
    parser.add_argument("--hybrid-ckpt", type=Path, default=ROOT / "outputs/checkpoints/hybrid_vinvl_dinov2.pt")
    parser.add_argument("--beam-size", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model, hybrid_model, tokenizer, cfg = build_models_from_ckpts(args.baseline_ckpt, args.hybrid_ckpt, device)
    dcfg, fcfg, tcfg = cfg["data"], cfg["features"], cfg["training"]

    ds = CaptionDataset(
        annotations_file=args.annotations,
        features_dir=args.features_dir,
        split=args.split,
        tokenizer=tokenizer,
        max_regions=int(dcfg["max_regions"]),
        max_patches=int(dcfg["max_patches"]),
        max_caption_len=int(dcfg["max_caption_len"]),
        max_tags=int(dcfg["max_tags"]),
        region_dim=int(fcfg["region_dim"]),
        dinov2_dim=int(fcfg["dinov2_dim"]),
        is_train=False,
    )
    train_ds = CaptionDataset(
        annotations_file=args.annotations,
        features_dir=args.features_dir,
        split="train",
        tokenizer=tokenizer,
        max_regions=int(dcfg["max_regions"]),
        max_patches=int(dcfg["max_patches"]),
        max_caption_len=int(dcfg["max_caption_len"]),
        max_tags=int(dcfg["max_tags"]),
        region_dim=int(fcfg["region_dim"]),
        dinov2_dim=int(fcfg["dinov2_dim"]),
        is_train=False,
    )
    loader = DataLoader(ds, batch_size=int(dcfg["batch_size"]), shuffle=False, collate_fn=collate_captions)
    corpus_refs = [s["references"] for s in train_ds.samples]

    b_metrics, _, _, _ = CaptionTrainer(base_model, tokenizer, device).evaluate(
        loader, beam_size=args.beam_size, max_len=int(tcfg["max_gen_len"]), corpus_refs=corpus_refs
    )
    h_metrics, _, _, _ = CaptionTrainer(hybrid_model, tokenizer, device).evaluate(
        loader, beam_size=args.beam_size, max_len=int(tcfg["max_gen_len"]), corpus_refs=corpus_refs
    )

    print(f"\nSplit: {args.split} ({len(ds)} images) | Backend: {h_metrics['evaluator_backend']}")
    print(f"{'Metric':<10} | {'VinVL Base':>12} | {'Hybrid (Ours)':>13} | {'Delta':>10}")
    print("-" * 55)
    for k in ("BLEU@1", "BLEU@2", "BLEU@3", "BLEU@4", "METEOR", "ROUGE-L", "CIDEr", "SPICE"):
        diff = float(h_metrics[k]) - float(b_metrics[k])
        print(f"{k:<10} | {float(b_metrics[k]):>12.2f} | {float(h_metrics[k]):>13.2f} | {diff:>+10.2f}")


if __name__ == "__main__":
    main()
