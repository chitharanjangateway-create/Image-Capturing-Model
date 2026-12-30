"""Single-image CLI inference comparing VinVL Baseline vs. Hybrid VinVL-DINOv2."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.tokenizer import WordTokenizer
from src.models.extractors import FeatureExtractorPipeline
from src.models.hybrid_model import HybridVinVLDINOv2Model
from src.models.vinvl_baseline import VinVLBaselineModel
from src.utils.io import load_checkpoint
from src.utils.visualization import plot_cross_attention_overlay, plot_fusion_gate_weights


def build_models_from_ckpts(base_ckpt_path: Path, hybrid_ckpt_path: Path, device: torch.device):
    b_ckpt = load_checkpoint(base_ckpt_path, device=device)
    h_ckpt = load_checkpoint(hybrid_ckpt_path, device=device)
    cfg = h_ckpt["config"]
    vocab_path = Path(h_ckpt["vocab_path"])
    if not vocab_path.exists():
        vocab_path = hybrid_ckpt_path.parent.parent / "tokenizer.json"
    tokenizer = WordTokenizer.load(vocab_path)

    dcfg, fcfg, mcfg = cfg["data"], cfg["features"], cfg["model"]
    base_model = VinVLBaselineModel(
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
    ).to(device)
    base_model.load_state_dict(b_ckpt["state_dict"])
    base_model.eval()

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
    hybrid_model.load_state_dict(h_ckpt["state_dict"])
    hybrid_model.eval()

    return base_model, hybrid_model, tokenizer, cfg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--baseline-ckpt", type=Path, default=ROOT / "outputs/checkpoints/vinvl_baseline.pt")
    parser.add_argument("--hybrid-ckpt", type=Path, default=ROOT / "outputs/checkpoints/hybrid_vinvl_dinov2.pt")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/predictions")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--beam-size", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model, hybrid_model, tokenizer, cfg = build_models_from_ckpts(args.baseline_ckpt, args.hybrid_ckpt, device)
    dcfg, fcfg = cfg["data"], cfg["features"]

    extractor = FeatureExtractorPipeline(
        region_dim=int(fcfg["region_dim"]),
        dinov2_dim=int(fcfg["dinov2_dim"]),
        dinov2_model_name=str(fcfg.get("dinov2_model_name", "facebook/dinov2-base")),
        device=str(device),
        allow_download=args.allow_download,
    )
    image = Image.open(args.image).convert("RGB")
    bundle = extractor.extract(image, max_regions=int(dcfg["max_regions"]), max_patches=int(dcfg["max_patches"]))

    tag_ids, tag_mask = tokenizer.encode_tags(bundle.tags, max_tags=int(dcfg["max_tags"]))
    inputs = dict(
        region_feats=torch.from_numpy(bundle.region_feats).unsqueeze(0).to(device),
        region_boxes=torch.from_numpy(bundle.region_boxes).unsqueeze(0).to(device),
        region_mask=torch.from_numpy(bundle.region_mask).unsqueeze(0).to(device),
        dinov2_cls=torch.from_numpy(bundle.dinov2_cls).unsqueeze(0).to(device),
        dinov2_patches=torch.from_numpy(bundle.dinov2_patches).unsqueeze(0).to(device),
        patch_mask=torch.from_numpy(bundle.patch_mask).unsqueeze(0).to(device),
        tag_ids=torch.tensor([tag_ids], dtype=torch.long, device=device),
        tag_mask=torch.tensor([tag_mask], dtype=torch.bool, device=device),
        beam_size=args.beam_size,
        max_len=int(cfg["training"]["max_gen_len"]),
    )

    with torch.no_grad():
        base_seq, _ = base_model.generate(**inputs)
        hyb_seq, h_info = hybrid_model.generate(**inputs, return_attn=True)

    base_cap = tokenizer.decode(base_seq[0].tolist())
    hyb_cap = tokenizer.decode(hyb_seq[0].tolist())
    print(f"Image:          {args.image}")
    print(f"Extractor:      {bundle.extractor_info}")
    print(f"Detected Tags:  {', '.join(bundle.tags)}")
    print(f"VinVL Baseline: {base_cap}")
    print(f"Hybrid (Ours):  {hyb_cap}")
    if "mean_alpha_obj" in h_info:
        print(f"Fusion Gate:    Object={h_info['mean_alpha_obj']*100:.1f}% | Global={h_info['mean_alpha_global']*100:.1f}%")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if "cross_attn_weights" in h_info:
        valid_n = int(bundle.region_mask.sum())
        attn = h_info["cross_attn_weights"][0, : max(1, valid_n)].cpu().numpy()
        plot_cross_attention_overlay(image, attn, args.out_dir / f"{args.image.stem}_cross_attn.png")
    if "alpha_per_region" in h_info:
        valid_n = int(bundle.region_mask.sum())
        alphas = h_info["alpha_per_region"][0, : max(1, valid_n)].cpu().tolist()
        plot_fusion_gate_weights(
            h_info["mean_alpha_obj"],
            h_info["mean_alpha_global"],
            args.out_dir / f"{args.image.stem}_gate.png",
            region_alphas=alphas,
        )
    print(f"Saved attention & gate plots to: {args.out_dir}")


if __name__ == "__main__":
    main()
