"""Training objectives for Hybrid VinVL-DINOv2 Captioning:

1. Label-Smoothed Cross-Entropy Loss (Stage 1)
2. Auxiliary Visual-Text InfoNCE Alignment Loss (sharpens cross-modal grounding)
3. Self-Critical Sequence Training (SCST) CIDEr-D Policy Gradient Loss (Stage 2)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LabelSmoothedCELoss(nn.Module):
    """Cross-entropy loss with padding mask and label smoothing."""

    def __init__(self, pad_id: int = 0, label_smoothing: float = 0.08) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: (B, T, V), targets: (B, T)
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=self.pad_id,
            label_smoothing=self.label_smoothing,
        )


class VisualTextAlignmentLoss(nn.Module):
    """Symmetric in-batch InfoNCE loss aligning pooled visual feature with caption embedding."""

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        pooled_vis: torch.Tensor,
        token_embed: nn.Embedding,
        caption_tgt_ids: torch.Tensor,
        pad_id: int = 0,
    ) -> torch.Tensor:
        B = pooled_vis.size(0)
        if B < 2:
            return pooled_vis.new_tensor(0.0)
        txt_emb = token_embed(caption_tgt_ids)  # (B, T, D)
        valid = (~caption_tgt_ids.eq(pad_id)).unsqueeze(-1).to(txt_emb.dtype)
        pooled_txt = (txt_emb * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)

        v = F.normalize(pooled_vis, dim=-1)
        t = F.normalize(pooled_txt, dim=-1)
        logits = (v @ t.T) / self.temperature
        labels = torch.arange(B, device=logits.device)
        loss_v2t = F.cross_entropy(logits, labels)
        loss_t2v = F.cross_entropy(logits.T, labels)
        return 0.5 * (loss_v2t + loss_t2v)


def scst_policy_gradient_loss(
    sample_log_probs: torch.Tensor,
    sample_valid_mask: torch.Tensor,
    sample_rewards: torch.Tensor,
    baseline_rewards: torch.Tensor,
    reward_scale: float = 100.0,
) -> torch.Tensor:
    """Computes Self-Critical Sequence Training (Rennie et al., CVPR 2017) loss.

    Args:
        sample_log_probs: (B, L) log-prob of each sampled token.
        sample_valid_mask: (B, L) bool mask for active tokens up to EOS.
        sample_rewards: (B,) CIDEr-D reward of sampled caption.
        baseline_rewards: (B,) CIDEr-D reward of greedy baseline caption.
        reward_scale: Normalizes CIDEr-D reward magnitude for stable policy gradients.
    """
    advantage = ((sample_rewards - baseline_rewards) / max(reward_scale, 1.0)).clamp(-2.0, 2.0).detach()
    # Normalize sequence log-prob by valid token count for stability
    valid_f = sample_valid_mask.to(sample_log_probs.dtype)
    seq_lp = (sample_log_probs * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
    loss = -(advantage * seq_lp).mean()
    return loss
