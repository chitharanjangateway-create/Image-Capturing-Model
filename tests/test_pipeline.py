"""Unit and integration tests for Hybrid VinVL-DINOv2 Image Captioning pipeline."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.tokenizer import WordTokenizer
from src.metrics.evaluator import CaptionEvaluator, compute_cider_batch, compute_rouge_l
from src.models.extractors import OfflineSpatialGlobalExtractor, SpatialBoxEncoder
from src.models.fusion import AdaptiveFeatureFusion, CrossAttentionRefinement
from src.models.hybrid_model import HybridVinVLDINOv2Model
from src.models.vinvl_baseline import VinVLBaselineModel
from src.training.losses import LabelSmoothedCELoss, VisualTextAlignmentLoss, scst_policy_gradient_loss


def test_spatial_box_encoder():
    boxes = np.array([[0, 0, 100, 50], [50, 25, 200, 100]], dtype=np.float32)
    enc = SpatialBoxEncoder.encode(boxes, width=200, height=100)
    assert enc.shape == (2, 6)
    assert np.allclose(enc[0], [0.0, 0.0, 0.5, 0.5, 0.5, 0.5])
    assert np.allclose(enc[1], [0.25, 0.25, 1.0, 1.0, 0.75, 0.75])


@pytest.mark.parametrize("fusion_type", ["concat", "gated", "adaptive_film_se"])
def test_adaptive_feature_fusion_shapes_and_gates(fusion_type: str):
    fusion = AdaptiveFeatureFusion(d_model=64, fusion_type=fusion_type)
    obj = torch.randn(3, 10, 64, requires_grad=True)
    glb = torch.randn(3, 64, requires_grad=True)
    mask = torch.ones(3, 10, dtype=torch.bool)
    mask[:, 7:] = False

    out, stats = fusion(obj, glb, region_mask=mask)
    assert out.shape == (3, 10, 64)
    assert stats.alpha_per_region.shape == (3, 10)
    assert 0.0 <= stats.mean_alpha_obj <= 1.0
    assert abs((stats.mean_alpha_obj + stats.mean_alpha_global) - 1.0) < 1e-4
    out.sum().backward()
    assert obj.grad is not None and glb.grad is not None


def test_cross_attention_refinement_returns_attn():
    crm = CrossAttentionRefinement(d_model=64, nhead=4, num_layers=2, dim_feedforward=128, bidirectional=True)
    obj = torch.randn(2, 8, 64)
    patches = torch.randn(2, 16, 64)
    o_out, p_out, attn = crm(obj, patches, return_attn=True)
    assert o_out.shape == (2, 8, 64)
    assert p_out.shape == (2, 16, 64)
    assert attn is not None and attn.shape == (2, 8, 16)


def test_baseline_and_hybrid_forward_generate_and_scst():
    vocab_size = 50
    B, N, M, T = 2, 12, 16, 10
    region_feats = torch.randn(B, N, 64)
    region_boxes = torch.rand(B, N, 6)
    region_mask = torch.ones(B, N, dtype=torch.bool)
    dinov2_cls = torch.randn(B, 48)
    dinov2_patches = torch.randn(B, M, 48)
    patch_mask = torch.ones(B, M, dtype=torch.bool)
    tag_ids = torch.randint(4, vocab_size, (B, 4))
    tag_mask = torch.ones(B, 4, dtype=torch.bool)
    cap_in = torch.randint(1, vocab_size, (B, T))
    cap_tgt = torch.randint(1, vocab_size, (B, T))

    base = VinVLBaselineModel(vocab_size=vocab_size, region_dim=64, d_model=64, nhead=4, num_decoder_layers=2, dim_feedforward=128)
    hyb = HybridVinVLDINOv2Model(
        vocab_size=vocab_size, region_dim=64, dinov2_dim=48, d_model=64, nhead=4,
        num_decoder_layers=2, dim_feedforward=128, cross_attn_layers=2,
    )

    out_b = base(region_feats, region_boxes, region_mask, cap_in, tag_ids=tag_ids, tag_mask=tag_mask)
    out_h = hyb(region_feats, region_boxes, region_mask, dinov2_cls, dinov2_patches, cap_in, patch_mask=patch_mask, tag_ids=tag_ids, tag_mask=tag_mask)
    assert out_b["logits"].shape == (B, T, vocab_size)
    assert out_h["logits"].shape == (B, T, vocab_size)

    ce = LabelSmoothedCELoss()
    align = VisualTextAlignmentLoss()
    loss_h = ce(out_h["logits"], cap_tgt) + 0.1 * align(out_h["pooled_vis"], hyb.decoder.token_embed, cap_tgt)
    loss_h.backward()

    # Beam search generation
    seq_b, _ = base.generate(region_feats, region_boxes, region_mask, tag_ids=tag_ids, tag_mask=tag_mask, beam_size=3, max_len=8)
    seq_h, h_info = hyb.generate(region_feats, region_boxes, region_mask, dinov2_cls, dinov2_patches, patch_mask=patch_mask, tag_ids=tag_ids, tag_mask=tag_mask, beam_size=3, max_len=8)
    assert seq_b.size(0) == B and seq_h.size(0) == B
    assert "cross_attn_weights" in h_info
    assert "mean_alpha_obj" in h_info

    # SCST policy gradient step
    mem, mm, _, _ = hyb.encode_visual(region_feats, region_boxes, region_mask, dinov2_cls, dinov2_patches, patch_mask=patch_mask)
    _, samp_lps, samp_mask = hyb.decoder.step_decode(mem, mm, max_len=6, sample=True)
    pg_loss = scst_policy_gradient_loss(samp_lps, samp_mask, torch.tensor([120.0, 80.0]), torch.tensor([100.0, 90.0]))
    assert torch.isfinite(pg_loss)


def test_tokenizer_and_evaluator():
    tok = WordTokenizer.build(["a brown dog running on a sunny beach.", "a white boat sailing on a calm blue lake."])
    ids = tok.encode_caption("a brown dog running on a sunny beach.", max_len=16)
    decoded = tok.decode(ids)
    assert "dog" in decoded and "beach" in decoded

    ev = CaptionEvaluator(prefer_pycocoevalcap=False)
    preds = {"1": "a brown dog running on a sunny beach", "2": "a white boat sailing on a calm blue lake"}
    refs = {
        "1": ["a brown dog running on a sunny beach", "a playful dog is running along the sandy shore"],
        "2": ["a white boat sailing on a calm blue lake", "a small sailboat over clear blue water"],
    }
    res = ev.evaluate(preds, refs)
    for k in ("BLEU@1", "BLEU@4", "METEOR", "ROUGE-L", "CIDEr", "SPICE"):
        assert k in res and float(res[k]) > 0.0
    assert compute_rouge_l(["a dog runs"], [["a dog runs"]]) == 100.0
    assert compute_cider_batch(["a dog runs"], [["a dog runs"]])[0] > 0.0


def test_offline_extractor():
    img = Image.fromarray(np.random.randint(0, 255, (160, 160, 3), dtype=np.uint8))
    ext = OfflineSpatialGlobalExtractor(region_dim=2048, dinov2_dim=768)
    b = ext.extract(img, max_regions=20, max_patches=16)
    assert b.region_feats.shape == (20, 2048)
    assert b.region_boxes.shape == (20, 6)
    assert b.dinov2_cls.shape == (768,)
    assert b.dinov2_patches.shape == (16, 768)
