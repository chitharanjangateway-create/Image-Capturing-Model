"""Autoregressive Transformer Caption Decoder with Beam Search & SCST sampling."""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class TransformerCaptionDecoder(nn.Module):
    """Pre-LN Transformer Decoder with weight tying, beam search, and SCST sampling."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 3,
        dim_feedforward: int = 768,
        dropout: float = 0.15,
        max_len: int = 64,
        pad_id: int = 0,
        bos_id: int = 1,
        eos_id: int = 2,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.max_len = max_len

        self.token_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        # BERT/GPT-2 standard init (std=0.02) prevents exploding initial CE loss with weight tying
        nn.init.normal_(self.token_embed.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.token_embed.weight[pad_id].zero_()
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len + 8, dropout=dropout)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # Weight tying improves sample efficiency and reduces overfitting
        self.lm_head.weight = self.token_embed.weight
        self.embed_scale = math.sqrt(d_model)

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.triu(
            torch.ones((seq_len, seq_len), device=device, dtype=torch.bool),
            diagonal=1,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        memory: torch.Tensor,
        memory_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Teacher-forced forward pass returning logits (B, T, V)."""
        T = input_ids.size(1)
        x = self.pos_enc(self.token_embed(input_ids) * self.embed_scale)
        tgt_mask = self._causal_mask(T, input_ids.device)
        tgt_kpm = input_ids.eq(self.pad_id)
        mem_kpm = (~memory_valid_mask) if memory_valid_mask is not None else None

        h = self.decoder(
            tgt=x,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_kpm,
            memory_key_padding_mask=mem_kpm,
        )
        return self.lm_head(self.final_norm(h))

    def step_decode(
        self,
        memory: torch.Tensor,
        memory_valid_mask: Optional[torch.Tensor] = None,
        max_len: int = 24,
        sample: bool = False,
        temperature: float = 1.0,
        repetition_penalty: float = 1.15,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Autoregressive greedy or stochastic decoding for evaluation & SCST.

        Returns:
            seqs: (B, L) generated token IDs (excluding BOS).
            log_probs: (B, L) log probabilities of each generated token.
            valid_mask: (B, L) bool mask up to and including first EOS.
        """
        B = memory.size(0)
        device = memory.device

        cur_ids = torch.full((B, 1), self.bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        seq_tokens: List[torch.Tensor] = []
        seq_log_probs: List[torch.Tensor] = []
        seq_masks: List[torch.Tensor] = []

        for _ in range(max_len):
            logits = self.forward(cur_ids, memory, memory_valid_mask)[:, -1, :]  # (B, V)
            # Suppress PAD/BOS generation
            logits[:, self.pad_id] = -1e4
            logits[:, self.bos_id] = -1e4

            # Mild repetition penalty over already generated tokens
            if repetition_penalty > 1.0 and len(seq_tokens) > 0:
                prev = torch.stack(seq_tokens, dim=1)  # (B, t)
                for b in range(B):
                    seen = prev[b].unique()
                    seen = seen[(seen != self.eos_id) & (seen != self.pad_id)]
                    if seen.numel() > 0:
                        vals = logits[b, seen]
                        logits[b, seen] = torch.where(
                            vals > 0, vals / repetition_penalty, vals * repetition_penalty
                        )

            log_p_all = F.log_softmax(logits / max(temperature, 1e-4), dim=-1)

            if sample:
                probs = log_p_all.exp()
                next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
            else:
                next_tok = log_p_all.argmax(dim=-1)

            tok_lp = log_p_all.gather(1, next_tok.unsqueeze(-1)).squeeze(-1)
            step_valid = ~finished

            next_tok = torch.where(finished, torch.full_like(next_tok, self.pad_id), next_tok)
            seq_tokens.append(next_tok)
            seq_log_probs.append(tok_lp * step_valid.to(tok_lp.dtype))
            seq_masks.append(step_valid)

            finished = finished | next_tok.eq(self.eos_id)
            cur_ids = torch.cat([cur_ids, next_tok.unsqueeze(-1)], dim=1)
            if finished.all():
                break

        return (
            torch.stack(seq_tokens, dim=1),
            torch.stack(seq_log_probs, dim=1),
            torch.stack(seq_masks, dim=1),
        )

    @torch.no_grad()
    def generate_beam(
        self,
        memory: torch.Tensor,
        memory_valid_mask: Optional[torch.Tensor] = None,
        beam_size: int = 4,
        max_len: int = 24,
        length_penalty: float = 0.8,
        repetition_penalty: float = 1.15,
    ) -> torch.Tensor:
        """Beam search decoding returning best token sequence (B, L) without BOS."""
        if beam_size <= 1:
            seqs, _, _ = self.step_decode(
                memory,
                memory_valid_mask,
                max_len=max_len,
                sample=False,
                repetition_penalty=repetition_penalty,
            )
            return seqs

        B = memory.size(0)
        device = memory.device
        results: List[List[int]] = []

        for b in range(B):
            mem_b = memory[b : b + 1].expand(beam_size, -1, -1)
            mask_b = (
                memory_valid_mask[b : b + 1].expand(beam_size, -1)
                if memory_valid_mask is not None
                else None
            )

            # Active beams: (tokens_list, cumulative_log_prob, is_finished)
            beams: List[Tuple[List[int], float, bool]] = [([self.bos_id], 0.0, False)]

            for _ in range(max_len):
                if all(fin for _, _, fin in beams):
                    break

                # Score unfinished beams in one forward pass
                active_indices = [i for i, (_, _, fin) in enumerate(beams) if not fin]
                seq_tensor = torch.tensor(
                    [beams[i][0] for i in active_indices], dtype=torch.long, device=device
                )
                k_act = seq_tensor.size(0)
                logits = self.forward(seq_tensor, mem_b[:k_act], mask_b[:k_act] if mask_b is not None else None)
                last_logits = logits[:, -1, :]
                last_logits[:, self.pad_id] = -1e4
                last_logits[:, self.bos_id] = -1e4

                if repetition_penalty > 1.0:
                    for row_idx, beam_idx in enumerate(active_indices):
                        seen_list = [t for t in beams[beam_idx][0][1:] if t not in (self.pad_id, self.eos_id)]
                        if seen_list:
                            seen = torch.tensor(list(set(seen_list)), dtype=torch.long, device=device)
                            vals = last_logits[row_idx, seen]
                            last_logits[row_idx, seen] = torch.where(
                                vals > 0, vals / repetition_penalty, vals * repetition_penalty
                            )

                log_probs = F.log_softmax(last_logits, dim=-1)
                topk_lp, topk_tok = log_probs.topk(beam_size, dim=-1)

                candidates: List[Tuple[List[int], float, bool]] = [
                    b_item for b_item in beams if b_item[2]
                ]
                for row_idx, beam_idx in enumerate(active_indices):
                    toks, score, _ = beams[beam_idx]
                    for j in range(beam_size):
                        nt = int(topk_tok[row_idx, j].item())
                        ns = score + float(topk_lp[row_idx, j].item())
                        candidates.append((toks + [nt], ns, nt == self.eos_id))

                def norm_score(item: Tuple[List[int], float, bool]) -> float:
                    length = max(1, len(item[0]) - 1)
                    lp = ((5.0 + length) / 6.0) ** length_penalty
                    return item[1] / lp

                candidates.sort(key=norm_score, reverse=True)
                beams = candidates[:beam_size]

            best_toks = beams[0][0][1:]  # strip BOS
            results.append(best_toks)

        max_out = max((len(r) for r in results), default=1)
        out = torch.full((B, max_out), self.pad_id, dtype=torch.long, device=device)
        for b, r in enumerate(results):
            if r:
                out[b, : len(r)] = torch.tensor(r, dtype=torch.long, device=device)
        return out
