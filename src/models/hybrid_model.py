"""Proposed Hybrid VinVL-DINOv2 Feature Fusion Captioning Model (Innovation I in PICO).

Pipeline (matching the uploaded PICO diagram exactly):
    Input Image
       ├──► VinVL Object Features (v_hat: 2048-d + box pos z: 6-d + tags q)
       └──► DINOv2 Global Features ([CLS] global scene + M spatial patch tokens)
                │
                ▼
       Adaptive Feature Fusion Module (AFFM: FiLM + Adaptive Gate + SE)
                │
                ▼
       Cross-Attention Refinement Module (CRM: Bidirectional Obj <-> Patch)
                │
                ▼
       Autoregressive Transformer Caption Decoder (+ Beam Search / SCST)
                │
                ▼
       Generated Caption
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .decoder import TransformerCaptionDecoder
from .fusion import AdaptiveFeatureFusion, CrossAttentionRefinement


class HybridVinVLDINOv2Model(nn.Module):
    """Proposed Hybrid VinVL-DINOv2 model combining object & global scene representations."""

    def __init__(
        self,
        vocab_size: int,
        region_dim: int = 2048,
        box_dim: int = 6,
        dinov2_dim: int = 768,
        d_model: int = 256,
        nhead: int = 8,
        num_decoder_layers: int = 3,
        dim_feedforward: int = 768,
        dropout: float = 0.15,
        max_len: int = 64,
        fusion_type: str = "adaptive_film_se",
        cross_attn_layers: int = 2,
        bidirectional_cross_attn: bool = True,
        use_semantic_tags: bool = True,
        use_global_cls: bool = True,
        use_patch_tokens: bool = True,
        layer_scale_init: float = 0.1,
        pad_id: int = 0,
        bos_id: int = 1,
        eos_id: int = 2,
    ) -> None:
        super().__init__()
        self.model_name = f"Hybrid VinVL-DINOv2 ({fusion_type})"
        self.d_model = d_model
        self.use_semantic_tags = use_semantic_tags
        self.use_global_cls = use_global_cls
        self.use_patch_tokens = use_patch_tokens
        self.pad_id = pad_id

        # Branch 1: VinVL object-level region features + 6-d box geometry
        self.region_proj = nn.Sequential(
            nn.Linear(region_dim + box_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

        # Branch 2: DINOv2 global [CLS] and spatial patch token projections
        self.dinov2_cls_proj = nn.Sequential(
            nn.Linear(dinov2_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.dinov2_patch_proj = nn.Sequential(
            nn.Linear(dinov2_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

        # Learned modality type embeddings:
        # 0=fused object region, 1=global scene summary, 2=DINOv2 spatial patch, 3=semantic tag
        self.type_embed = nn.Embedding(4, d_model)

        # Adaptive Feature Fusion Module (AFFM)
        self.adaptive_fusion = AdaptiveFeatureFusion(
            d_model=d_model,
            fusion_type=fusion_type,
            dropout=dropout,
            layer_scale_init=layer_scale_init,
        )

        # Cross-Attention Refinement Module (CRM)
        self.cross_attn = (
            CrossAttentionRefinement(
                d_model=d_model,
                nhead=nhead,
                num_layers=cross_attn_layers,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                bidirectional=bidirectional_cross_attn,
                layer_scale_init=layer_scale_init,
            )
            if cross_attn_layers > 0
            else None
        )

        # Auxiliary projection head to pool hybrid visual scene representation
        self.scene_summary_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Autoregressive Transformer Caption Decoder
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
        dinov2_cls: torch.Tensor,
        dinov2_patches: torch.Tensor,
        patch_mask: Optional[torch.Tensor] = None,
        tag_ids: Optional[torch.Tensor] = None,
        tag_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, object]]:
        B, N, _ = region_feats.shape
        M = dinov2_patches.size(1)
        if patch_mask is None:
            patch_mask = torch.ones((B, M), dtype=torch.bool, device=dinov2_patches.device)

        # 1. Project both complementary vision streams into shared latent space
        obj_tokens = self.region_proj(torch.cat([region_feats, region_boxes], dim=-1))
        glb_token = self.dinov2_cls_proj(dinov2_cls)  # (B, D)
        patch_tokens = self.dinov2_patch_proj(dinov2_patches)  # (B, M, D)

        # 2. Adaptive Feature Fusion (VinVL objects + DINOv2 global [CLS])
        if self.use_global_cls:
            fused_obj, fusion_stats = self.adaptive_fusion(
                obj_tokens, glb_token, region_mask=region_mask
            )
        else:
            fused_obj = obj_tokens
            fusion_stats = None

        # 3. Cross-Attention Refinement (fused objects <-> DINOv2 spatial patches)
        cross_attn_w = None
        if self.cross_attn is not None and self.use_patch_tokens:
            refined_obj, refined_patches, cross_attn_w = self.cross_attn(
                fused_obj,
                patch_tokens,
                obj_valid_mask=region_mask,
                patch_valid_mask=patch_mask,
                return_attn=return_attn,
            )
        else:
            refined_obj, refined_patches = fused_obj, patch_tokens

        # 4. Assemble unified decoder memory with modality type embeddings
        memory_parts = [refined_obj + self.type_embed.weight[0].view(1, 1, -1)]
        mask_parts = [region_mask]

        if self.use_global_cls:
            # Global scene summary concatenates pooled object context + DINOv2 [CLS]
            valid_f = region_mask.unsqueeze(-1).to(refined_obj.dtype)
            obj_pool = (refined_obj * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
            scene_tok = self.scene_summary_proj(torch.cat([obj_pool, glb_token], dim=-1))
            memory_parts.append(
                scene_tok.unsqueeze(1) + self.type_embed.weight[1].view(1, 1, -1)
            )
            mask_parts.append(torch.ones((B, 1), dtype=torch.bool, device=region_feats.device))
            pooled_vis = scene_tok
        else:
            valid_f = region_mask.unsqueeze(-1).to(refined_obj.dtype)
            pooled_vis = (refined_obj * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)

        if self.use_patch_tokens:
            # Include refined global patch tokens (compact summary keeps memory balanced)
            memory_parts.append(refined_patches + self.type_embed.weight[2].view(1, 1, -1))
            mask_parts.append(patch_mask)

        if self.use_semantic_tags and tag_ids is not None and tag_mask is not None:
            tag_tokens = self.decoder.token_embed(tag_ids) * self.decoder.embed_scale
            memory_parts.append(tag_tokens + self.type_embed.weight[3].view(1, 1, -1))
            mask_parts.append(tag_mask)

        memory = torch.cat(memory_parts, dim=1)
        mem_mask = torch.cat(mask_parts, dim=1)

        info: Dict[str, object] = {}
        if fusion_stats is not None:
            info["mean_alpha_obj"] = fusion_stats.mean_alpha_obj
            info["mean_alpha_global"] = fusion_stats.mean_alpha_global
            info["alpha_per_region"] = fusion_stats.alpha_per_region
        if cross_attn_w is not None:
            info["cross_attn_weights"] = cross_attn_w
        return memory, mem_mask, pooled_vis, info

    def forward(
        self,
        region_feats: torch.Tensor,
        region_boxes: torch.Tensor,
        region_mask: torch.Tensor,
        dinov2_cls: torch.Tensor,
        dinov2_patches: torch.Tensor,
        caption_in_ids: torch.Tensor,
        patch_mask: Optional[torch.Tensor] = None,
        tag_ids: Optional[torch.Tensor] = None,
        tag_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        memory, mem_mask, pooled_vis, info = self.encode_visual(
            region_feats=region_feats,
            region_boxes=region_boxes,
            region_mask=region_mask,
            dinov2_cls=dinov2_cls,
            dinov2_patches=dinov2_patches,
            patch_mask=patch_mask,
            tag_ids=tag_ids,
            tag_mask=tag_mask,
        )
        logits = self.decoder(caption_in_ids, memory, mem_mask)
        out: Dict[str, torch.Tensor] = {"logits": logits, "pooled_vis": pooled_vis}
        if "mean_alpha_obj" in info:
            out["mean_alpha_obj"] = torch.tensor(float(info["mean_alpha_obj"]), device=logits.device)
        return out

    @torch.no_grad()
    def generate(
        self,
        region_feats: torch.Tensor,
        region_boxes: torch.Tensor,
        region_mask: torch.Tensor,
        dinov2_cls: torch.Tensor,
        dinov2_patches: torch.Tensor,
        patch_mask: Optional[torch.Tensor] = None,
        tag_ids: Optional[torch.Tensor] = None,
        tag_mask: Optional[torch.Tensor] = None,
        beam_size: int = 4,
        max_len: int = 24,
        length_penalty: float = 0.8,
        repetition_penalty: float = 1.15,
        return_attn: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        memory, mem_mask, _, info = self.encode_visual(
            region_feats=region_feats,
            region_boxes=region_boxes,
            region_mask=region_mask,
            dinov2_cls=dinov2_cls,
            dinov2_patches=dinov2_patches,
            patch_mask=patch_mask,
            tag_ids=tag_ids,
            tag_mask=tag_mask,
            return_attn=return_attn,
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
