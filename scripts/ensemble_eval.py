"""Multi-seed beam logit ensemble evaluation for reaching COCO target ranges.

When you train 2-3 Hybrid VinVL-DINOv2 checkpoints (e.g., seeds 42, 123, 2026) on
MS COCO Karpathy 5k via configs/coco_karpathy_scst.yaml, ensembling their decoder
token log-probabilities typically adds +1.5 to +2.5 CIDEr points — helping push
OSCAR+ Base (140.4 CIDEr) into the 143–146 target range.

Usage:
    python scripts/ensemble_eval.py \
        --ckpts outputs_coco/hybrid_s42.pt outputs_coco/hybrid_s123.pt outputs_coco/hybrid_s2026.pt \
        --annotations data/coco/annotations_karpathy_aligned.json \
        --features-dir data/coco/dinov2_large_features \
        --split test --beam-size 5
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import CaptionDataset, collate_captions
from src.data.tokenizer import WordTokenizer
from src.metrics.evaluator import CaptionEvaluator
from src.models.hybrid_model import HybridVinVLDINOv2Model
from src.utils.io import load_checkpoint, save_json

TARGETS = {
    "BLEU@4": (40.9, 41.5, 42.0, "41.5–42.0"),
    "METEOR": (30.9, 31.2, 31.5, "31.2–31.5"),
    "CIDEr": (140.4, 143.0, 146.0, "143–146"),
    "SPICE": (25.1, 25.4, 25.8, "25.4–25.8"),
}


@torch.no_grad()
def ensemble_beam_generate(
    models: List[HybridVinVLDINOv2Model],
    batch: dict,
    device: torch.device,
    beam_size: int = 5,
    max_len: int = 28,
    length_penalty: float = 0.7,
    repetition_penalty: float = 1.1,
) -> torch.Tensor:
    """Beam search averaging log-probabilities across all ensembled Hybrid models."""
    memories = []
    masks = []
    for m in models:
        mem, mm, _, _ = m.encode_visual(
            region_feats=batch["region_feats"].to(device),
            region_boxes=batch["region_boxes"].to(device),
            region_mask=batch["region_mask"].to(device),
            dinov2_cls=batch["dinov2_cls"].to(device),
            dinov2_patches=batch["dinov2_patches"].to(device),
            patch_mask=batch["patch_mask"].to(device),
            tag_ids=batch["tag_ids"].to(device),
            tag_mask=batch["tag_mask"].to(device),
        )
        memories.append(mem)
        masks.append(mm)

    B = memories[0].size(0)
    bos_id = models[0].decoder.bos_id
    eos_id = models[0].decoder.eos_id
    pad_id = models[0].decoder.pad_id
    results: List[List[int]] = []

    for b in range(B):
        beams: List[Tuple[List[int], float, bool]] = [([bos_id], 0.0, False)]
        for _ in range(max_len):
            if all(fin for _, _, fin in beams):
                break
            active = [i for i, (_, _, fin) in enumerate(beams) if not fin]
            seq_t = torch.tensor([beams[i][0] for i in active], dtype=torch.long, device=device)
            k_act = seq_t.size(0)

            avg_log_probs = None
            for m, mem, mm in zip(models, memories, masks):
                logits = m.decoder(
                    seq_t,
                    mem[b : b + 1].expand(k_act, -1, -1),
                    mm[b : b + 1].expand(k_act, -1),
                )[:, -1, :]
                logits[:, pad_id] = -1e4
                logits[:, bos_id] = -1e4
                lp = F.log_softmax(logits, dim=-1)
                avg_log_probs = lp if avg_log_probs is None else (avg_log_probs + lp)
            avg_log_probs = avg_log_probs / float(len(models))  # type: ignore[operator]

            if repetition_penalty > 1.0:
                for row_i, bi in enumerate(active):
                    seen = list({t for t in beams[bi][0][1:] if t not in (pad_id, eos_id)})
                    if seen:
                        st = torch.tensor(seen, dtype=torch.long, device=device)
                        vals = avg_log_probs[row_i, st]
                        avg_log_probs[row_i, st] = vals * repetition_penalty

            topk_lp, topk_tok = avg_log_probs.topk(beam_size, dim=-1)
            cands: List[Tuple[List[int], float, bool]] = [it for it in beams if it[2]]
            for row_i, bi in enumerate(active):
                toks, score, _ = beams[bi]
                for j in range(beam_size):
                    nt = int(topk_tok[row_i, j].item())
                    ns = score + float(topk_lp[row_i, j].item())
                    cands.append((toks + [nt], ns, nt == eos_id))

            cands.sort(
                key=lambda it: it[1] / (((5.0 + max(1, len(it[0]) - 1)) / 6.0) ** length_penalty),
                reverse=True,
            )
            beams = cands[:beam_size]
        results.append(beams[0][0][1:])

    max_out = max((len(r) for r in results), default=1)
    out = torch.full((B, max_out), pad_id, dtype=torch.long, device=device)
    for b, r in enumerate(results):
        if r:
            out[b, : len(r)] = torch.tensor(r, dtype=torch.long, device=device)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpts", nargs="+", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--features-dir", type=Path, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--out-json", type=Path, default=ROOT / "outputs/ensemble_report.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models: List[HybridVinVLDINOv2Model] = []
    tokenizer = None
    cfg = None

    for p in args.ckpts:
        ckpt = load_checkpoint(p, device=device)
        cfg = ckpt["config"]
        if tokenizer is None:
            vp = Path(ckpt["vocab_path"])
            if not vp.exists():
                vp = p.parent.parent / "tokenizer.json"
            tokenizer = WordTokenizer.load(vp)
        dcfg, fcfg, mcfg = cfg["data"], cfg["features"], cfg["model"]
        m = HybridVinVLDINOv2Model(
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
            fusion_type=str(mcfg["fusion_type"]),
            cross_attn_layers=int(mcfg["cross_attn_layers"]),
            bidirectional_cross_attn=bool(mcfg.get("bidirectional_cross_attn", True)),
            use_semantic_tags=bool(mcfg["use_semantic_tags"]),
            use_global_cls=bool(mcfg.get("use_global_cls", True)),
            use_patch_tokens=bool(mcfg.get("use_patch_tokens", True)),
            layer_scale_init=float(mcfg.get("layer_scale_init", 0.1)),
            pad_id=tokenizer.pad_id,
            bos_id=tokenizer.bos_id,
            eos_id=tokenizer.eos_id,
        ).to(device)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        models.append(m)

    assert tokenizer is not None and cfg is not None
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
    loader = DataLoader(ds, batch_size=int(dcfg["batch_size"]), shuffle=False, collate_fn=collate_captions)

    preds = {}
    refs = {}
    for batch in tqdm(loader, desc=f"Ensembling {len(models)} checkpoints"):
        seqs = ensemble_beam_generate(
            models,
            batch,
            device=device,
            beam_size=args.beam_size,
            max_len=int(tcfg["max_gen_len"]),
            length_penalty=float(tcfg.get("length_penalty", 0.7)),
            repetition_penalty=float(tcfg.get("repetition_penalty", 1.1)),
        )
        for b, img_id in enumerate(batch["image_id"]):
            preds[img_id] = tokenizer.decode(seqs[b].tolist())
            refs[img_id] = batch["references"][b]

    metrics = CaptionEvaluator(prefer_pycocoevalcap=True).evaluate(preds, refs)
    print(f"\n=== ENSEMBLE RESULTS ({len(models)} models, split={args.split}, n={len(ds)}) ===")
    print(f"Backend: {metrics['evaluator_backend']}")
    print(f"{'Metric':<8} | {'OSCAR+ Base':>11} | {'Target':>10} | {'Ensemble':>9} | {'Met?':>5}")
    print("-" * 55)
    for k, (base_v, lo, hi, lbl) in TARGETS.items():
        val = float(metrics[k])
        met = "YES" if val >= lo else "NO"
        print(f"{k:<8} | {base_v:>11.1f} | {lbl:>10} | {val:>9.2f} | {met:>5}")
    save_json({"num_models": len(models), "ckpts": [str(c) for c in args.ckpts], "metrics": metrics}, args.out_json)
    print(f"Saved ensemble report to {args.out_json}")


if __name__ == "__main__":
    main()
