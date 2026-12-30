"""Adaptive Feature Fusion Module (AFFM) and Cross-Attention Refinement Module (CRM).

Core innovation for:
"Improving Image Captioning Accuracy Using Hybrid VinVL-DINOv2 Feature Fusion
over the VinVL Baseline"
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class FusionStats:
    """Interpretable gate and attention diagnostics returned during inference."""

    alpha_per_region: torch.Tensor          # (B, N) mean object gate weight in [0, 1]
    mean_alpha_obj: float                   # Scalar average object-feature contribution
    mean_alpha_global: float                # Scalar average global-feature contribution
    cross_attn_weights: Optional[torch.Tensor] = None  # (B, N, M) obj->patch attn weights


class SwiGLUFFN(nn.Module):
    """SwiGLU gated feed-forward network (Shazeer, 2020) for stronger expressivity."""

    def __init__(self, d_model: int, dim_feedforward: int, dropout: float = 0.1) -> None:
        super().__init__()
        hidden = max(64, int(dim_feedforward * 2 / 3))
        self.w_gate_up = nn.Linear(d_model, hidden * 2, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.dropout(F.silu(gate) * up))


class AdaptiveFeatureFusion(nn.Module):
    """Fuses VinVL object-level region features with DINOv2 global scene features.

    Supports three ablation modes:
      - ``concat``: Linear fusion of [obj; global].
      - ``gated``: Learned token-wise sigmoid gate blending obj and global streams.
      - ``adaptive_film_se`` (proposed): FiLM global modulation + multiplicative-aware
        bidirectional adaptive gate + Squeeze-and-Excitation channel recalibration
        with learnable LayerScale residual stabilization.
    """

    def __init__(
        self,
        d_model: int,
        fusion_type: str = "adaptive_film_se",
        dropout: float = 0.1,
        layer_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        if fusion_type not in {"concat", "gated", "adaptive_film_se"}:
            raise ValueError(f"Unsupported fusion_type: {fusion_type}")
        self.fusion_type = fusion_type
        self.d_model = d_model

        self.norm_obj = nn.LayerNorm(d_model)
        self.norm_glb = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        if fusion_type == "concat":
            self.proj = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
            )
            self.out_norm = nn.LayerNorm(d_model)

        elif fusion_type == "gated":
            self.gate = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.Sigmoid(),
            )
            self.out_norm = nn.LayerNorm(d_model)

        else:  # adaptive_film_se
            # FiLM conditioning: global context generates per-channel scale (gamma) & shift (beta)
            self.film = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model * 2),
            )
            # Zero-init final FiLM layer so training starts smoothly near identity
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)

            # Adaptive gate considers modulated obj, global, and elementwise interaction
            self.norm_inter = nn.LayerNorm(d_model)
            self.gate_net = nn.Sequential(
                nn.Linear(d_model * 3, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
            )
            # Balanced initialization so object & global streams both contribute smoothly
            nn.init.constant_(self.gate_net[-1].bias, 0.0)

            # Squeeze-and-Excitation channel attention
            se_hidden = max(32, d_model // 4)
            self.se = nn.Sequential(
                nn.Linear(d_model, se_hidden),
                nn.GELU(),
                nn.Linear(se_hidden, d_model),
                nn.Sigmoid(),
            )
            self.layer_scale = nn.Parameter(torch.full((d_model,), layer_scale_init))
            self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        obj_feats: torch.Tensor,
        global_feat: torch.Tensor,
        region_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, FusionStats]:
        """
        Args:
            obj_feats: (B, N, D) projected VinVL region features.
            global_feat: (B, D) projected DINOv2 global [CLS] scene feature.
            region_mask: (B, N) bool tensor where True indicates a VALID region.
        Returns:
            fused: (B, N, D) adaptively fused visual representation.
            stats: FusionStats with per-region gate contributions.
        """
        B, N, D = obj_feats.shape
        u_obj = self.norm_obj(obj_feats)
        u_glb = self.norm_glb(global_feat).unsqueeze(1).expand(B, N, D)

        if self.fusion_type == "concat":
            fused_delta = self.proj(torch.cat([u_obj, u_glb], dim=-1))
            fused = self.out_norm(obj_feats + self.dropout(fused_delta))
            alpha_region = torch.full((B, N), 0.5, device=obj_feats.device, dtype=obj_feats.dtype)

        elif self.fusion_type == "gated":
            alpha = self.gate(torch.cat([u_obj, u_glb], dim=-1))
            mixed = alpha * u_obj + (1.0 - alpha) * u_glb
            fused = self.out_norm(obj_feats + self.dropout(mixed))
            alpha_region = alpha.mean(dim=-1)

        else:  # adaptive_film_se
            film_params = self.film(self.norm_glb(global_feat))
            gamma, beta = film_params.chunk(2, dim=-1)
            v_mod = u_obj * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)

            interaction = self.norm_inter(v_mod * u_glb)
            gate_logits = self.gate_net(torch.cat([v_mod, u_glb, interaction], dim=-1))
            alpha = torch.sigmoid(gate_logits)  # (B, N, D)

            mixed = alpha * v_mod + (1.0 - alpha) * u_glb

            # Masked mean pool for Squeeze-and-Excitation
            if region_mask is not None:
                valid = region_mask.unsqueeze(-1).to(mixed.dtype)
                denom = valid.sum(dim=1).clamp(min=1.0)
                pooled = (mixed * valid).sum(dim=1) / denom
            else:
                pooled = mixed.mean(dim=1)
            channel_scale = self.se(pooled).unsqueeze(1)  # (B, 1, D)
            recalibrated = mixed * channel_scale

            fused = self.out_norm(obj_feats + self.layer_scale * self.dropout(recalibrated))
            alpha_region = alpha.mean(dim=-1)

        if region_mask is not None:
            valid_f = region_mask.to(alpha_region.dtype)
            mean_alpha_obj = float(((alpha_region * valid_f).sum() / valid_f.sum().clamp(min=1.0)).detach().item())
        else:
            mean_alpha_obj = float(alpha_region.mean().detach().item())

        stats = FusionStats(
            alpha_per_region=alpha_region.detach(),
            mean_alpha_obj=mean_alpha_obj,
            mean_alpha_global=1.0 - mean_alpha_obj,
        )
        return fused, stats


class CrossAttentionBlock(nn.Module):
    """One Pre-LN bidirectional cross-attention + object self-attention + SwiGLU block."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        bidirectional: bool = True,
        layer_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.bidirectional = bidirectional

        # 1. Object queries attend to DINOv2 spatial patch tokens
        self.norm_q_obj = nn.LayerNorm(d_model)
        self.norm_kv_patch = nn.LayerNorm(d_model)
        self.obj_to_patch = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.ls_o2p = nn.Parameter(torch.full((d_model,), layer_scale_init))

        # 2. Object self-attention for inter-object relationships
        self.norm_obj_sa = nn.LayerNorm(d_model)
        self.obj_self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.ls_sa = nn.Parameter(torch.full((d_model,), layer_scale_init))

        # 3. Object SwiGLU FFN
        self.norm_obj_ffn = nn.LayerNorm(d_model)
        self.obj_ffn = SwiGLUFFN(d_model, dim_feedforward, dropout=dropout)
        self.ls_ffn = nn.Parameter(torch.full((d_model,), layer_scale_init))

        # 4. Optional reverse Global-to-Object cross-attention
        if bidirectional:
            self.norm_q_patch = nn.LayerNorm(d_model)
            self.norm_kv_obj = nn.LayerNorm(d_model)
            self.patch_to_obj = nn.MultiheadAttention(
                d_model, nhead, dropout=dropout, batch_first=True
            )
            self.ls_p2o = nn.Parameter(torch.full((d_model,), layer_scale_init))
            self.norm_patch_ffn = nn.LayerNorm(d_model)
            self.patch_ffn = SwiGLUFFN(d_model, dim_feedforward, dropout=dropout)
            self.ls_pffn = nn.Parameter(torch.full((d_model,), layer_scale_init))

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        obj_tokens: torch.Tensor,
        patch_tokens: torch.Tensor,
        obj_valid_mask: Optional[torch.Tensor] = None,
        patch_valid_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        # PyTorch MultiheadAttention uses True = IGNORE for key_padding_mask
        obj_kpm = (~obj_valid_mask) if obj_valid_mask is not None else None
        patch_kpm = (~patch_valid_mask) if patch_valid_mask is not None else None

        # Object -> Patch cross-attention
        q = self.norm_q_obj(obj_tokens)
        kv = self.norm_kv_patch(patch_tokens)
        o2p, attn_w = self.obj_to_patch(
            q, kv, kv,
            key_padding_mask=patch_kpm,
            need_weights=return_attn,
            average_attn_weights=True,
        )
        obj_tokens = obj_tokens + self.ls_o2p * self.dropout(o2p)

        # Object self-attention
        s = self.norm_obj_sa(obj_tokens)
        sa_out, _ = self.obj_self_attn(
            s, s, s, key_padding_mask=obj_kpm, need_weights=False
        )
        obj_tokens = obj_tokens + self.ls_sa * self.dropout(sa_out)

        # Object FFN
        obj_tokens = obj_tokens + self.ls_ffn * self.dropout(
            self.obj_ffn(self.norm_obj_ffn(obj_tokens))
        )

        # Reverse Patch -> Object update
        if self.bidirectional:
            pq = self.norm_q_patch(patch_tokens)
            pkv = self.norm_kv_obj(obj_tokens)
            p2o, _ = self.patch_to_obj(
                pq, pkv, pkv, key_padding_mask=obj_kpm, need_weights=False
            )
            patch_tokens = patch_tokens + self.ls_p2o * self.dropout(p2o)
            patch_tokens = patch_tokens + self.ls_pffn * self.dropout(
                self.patch_ffn(self.norm_patch_ffn(patch_tokens))
            )

        return obj_tokens, patch_tokens, (attn_w.detach() if return_attn and attn_w is not None else None)


class CrossAttentionRefinement(nn.Module):
    """Multi-layer Cross-Attention Refinement Module (CRM)."""

    def __init__(
        self,
        d_model: int,
        nhead: int = 8,
        num_layers: int = 2,
        dim_feedforward: int = 768,
        dropout: float = 0.1,
        bidirectional: bool = True,
        layer_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                CrossAttentionBlock(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    bidirectional=bidirectional,
                    layer_scale_init=layer_scale_init,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm_obj = nn.LayerNorm(d_model)
        self.final_norm_patch = nn.LayerNorm(d_model)

    def forward(
        self,
        obj_tokens: torch.Tensor,
        patch_tokens: torch.Tensor,
        obj_valid_mask: Optional[torch.Tensor] = None,
        patch_valid_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        last_attn = None
        for idx, layer in enumerate(self.layers):
            want_attn = return_attn and (idx == len(self.layers) - 1)
            obj_tokens, patch_tokens, attn_w = layer(
                obj_tokens,
                patch_tokens,
                obj_valid_mask=obj_valid_mask,
                patch_valid_mask=patch_valid_mask,
                return_attn=want_attn,
            )
            if attn_w is not None:
                last_attn = attn_w
        return (
            self.final_norm_obj(obj_tokens),
            self.final_norm_patch(patch_tokens),
            last_attn,
        )
