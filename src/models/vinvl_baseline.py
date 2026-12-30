"""VinVL Baseline Model (Comparison C in the PICO specification).

Faithfully mirrors the VinVL / OSCAR+ captioning architecture (Zhang et al., CVPR 2021):
  - Input: object-level region features v_hat (2048-d) + 6-d box position encoding z
  - Optional: semantic anchor tags q (detected object/attribute labels)
  - Projection: linear layer W mapping position-augmented regions into d_model
  - Decoder: autoregressive Transformer caption decoder
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .decoder import TransformerCaptionDecoder


class VinVLBaselineModel(nn.Module):
    """Object-only VinVL baseline for fair ablation against Hybrid VinVL-DINOv2."""

    def __init__(
        self,
        vocab_size: int,
        region_dim: int = 2048,
        box_dim: int = 6,
        d_model: int = 256,
        nhead: int = 8,
        num_decoder_layers: int = 3,
        dim_feedforward: int = 768,
        dropout: float = 0.15,
        max_len: int = 64,
        use_semantic_tags: bool = True,
        pad_id: int = 0,
        bos_id: int = 1,
        eos_id: int = 2,
    ) -> None:
        super().__init__()
        self.model_name = "VinVL Baseline (Object Features Only)"
        self.d_model = d_model
        self.use_semantic_tags = use_semantic_tags
        self.pad_id = pad_id

        # Position-augmented VinVL region projection: [v_hat; z] -> d_model
        self.region_proj = nn.Sequential(
            nn.Linear(region_dim + box_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        # Type embeddings distinguishing object region tokens vs semantic tag tokens
        self.type_embed = nn.Embedding(2, d_model)

        self.decoder = TransformerCaptionDecoder(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_len=max_len,
            pad_id=pad_id,
            bos_id=bos_id,
            eos_id=eos_id,
        )

    def encode_visual(
        self,
        region_feats: torch.Tensor,
        region_boxes: torch.Tensor,
        region_mask: torch.Tensor,
        tag_ids: Optional[torch.Tensor] = None,
        tag_mask: Optional[torch.Tensor] = None,
        **_: object,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, object]]:
        """Encodes VinVL object-level features (+ optional semantic anchor tags)."""
        B, N, _ = region_feats.shape
        x = torch.cat([region_feats, region_boxes], dim=-1)
        obj_tokens = self.region_proj(x) + self.type_embed.weight[0].view(1, 1, -1)

        if self.use_semantic_tags and tag_ids is not None and tag_mask is not None:
            tag_tokens = self.decoder.token_embed(tag_ids) * self.decoder.embed_scale
            tag_tokens = tag_tokens + self.type_embed.weight[1].view(1, 1, -1)
            memory = torch.cat([obj_tokens, tag_tokens], dim=1)
            mem_mask = torch.cat([region_mask, tag_mask], dim=1)
        else:
            memory = obj_tokens
            mem_mask = region_mask

        # Masked pooled visual feature for auxiliary alignment loss
        valid_f = region_mask.unsqueeze(-1).to(obj_tokens.dtype)
        pooled_vis = (obj_tokens * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
        return memory, mem_mask, pooled_vis, {}

    def forward(
        self,
        region_feats: torch.Tensor,
        region_boxes: torch.Tensor,
        region_mask: torch.Tensor,
        caption_in_ids: torch.Tensor,
        tag_ids: Optional[torch.Tensor] = None,
        tag_mask: Optional[torch.Tensor] = None,
        **_: object,
    ) -> Dict[str, torch.Tensor]:
        memory, mem_mask, pooled_vis, _ = self.encode_visual(
            region_feats, region_boxes, region_mask, tag_ids=tag_ids, tag_mask=tag_mask
        )
        logits = self.decoder(caption_in_ids, memory, mem_mask)
        return {"logits": logits, "pooled_vis": pooled_vis}

    @torch.no_grad()
    def generate(
        self,
        region_feats: torch.Tensor,
        region_boxes: torch.Tensor,
        region_mask: torch.Tensor,
        tag_ids: Optional[torch.Tensor] = None,
        tag_mask: Optional[torch.Tensor] = None,
        beam_size: int = 4,
        max_len: int = 24,
        length_penalty: float = 0.8,
        repetition_penalty: float = 1.15,
        **_: object,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        memory, mem_mask, _, info = self.encode_visual(
            region_feats, region_boxes, region_mask, tag_ids=tag_ids, tag_mask=tag_mask
        )
        seqs = self.decoder.generate_beam(
            memory,
            mem_mask,
            beam_size=beam_size,
            max_len=max_len,
            length_penalty=length_penalty,
            repetition_penalty=repetition_penalty,
        )
        return seqs, info
