"""Two-stage trainer (Stage 1: Label-Smoothed CE + Alignment, Stage 2: SCST CIDEr-D RL)."""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.tokenizer import WordTokenizer
from src.metrics.evaluator import CaptionEvaluator, _compute_doc_freq, compute_cider_batch
from .losses import LabelSmoothedCELoss, VisualTextAlignmentLoss, scst_policy_gradient_loss


def _to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


class CaptionTrainer:
    """Fair, identical trainer used for both VinVL Baseline and Hybrid VinVL-DINOv2."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: WordTokenizer,
        device: torch.device,
        label_smoothing: float = 0.08,
        align_loss_weight: float = 0.15,
        grad_clip: float = 1.0,
        amp_bf16: bool = False,
    ) -> None:
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.device = device
        self.ce_loss_fn = LabelSmoothedCELoss(
            pad_id=tokenizer.pad_id, label_smoothing=label_smoothing
        )
        self.align_loss_fn = VisualTextAlignmentLoss(temperature=0.07)
        self.align_loss_weight = align_loss_weight
        self.grad_clip = grad_clip
        self.amp_bf16 = amp_bf16 and device.type == "cuda"
        self.evaluator = CaptionEvaluator(prefer_pycocoevalcap=False)

    def _lr_lambda(self, current_step: int, total_steps: int, warmup_steps: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    @torch.no_grad()
    def compute_val_loss(self, loader: DataLoader) -> float:
        """Computes teacher-forced validation cross-entropy loss (no grad)."""
        self.model.eval()
        total_loss = 0.0
        n_batches = 0
        for raw_batch in loader:
            batch = _to_device(raw_batch, self.device)
            out = self.model(
                region_feats=batch["region_feats"],
                region_boxes=batch["region_boxes"],
                region_mask=batch["region_mask"],
                dinov2_cls=batch["dinov2_cls"],
                dinov2_patches=batch["dinov2_patches"],
                patch_mask=batch["patch_mask"],
                tag_ids=batch["tag_ids"],
                tag_mask=batch["tag_mask"],
                caption_in_ids=batch["caption_in_ids"],
            )
            loss_ce = self.ce_loss_fn(out["logits"], batch["caption_tgt_ids"])
            total_loss += float(loss_ce.detach().item())
            n_batches += 1
        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def predict(
        self,
        loader: DataLoader,
        beam_size: int = 4,
        max_len: int = 24,
        length_penalty: float = 0.8,
        repetition_penalty: float = 1.15,
    ) -> tuple[Dict[str, str], Dict[str, List[str]], Dict[str, Any]]:
        self.model.eval()
        preds: Dict[str, str] = {}
        refs: Dict[str, List[str]] = {}
        alpha_obj_vals: List[float] = []
        alpha_glb_vals: List[float] = []

        for raw_batch in loader:
            batch = _to_device(raw_batch, self.device)
            seqs, info = self.model.generate(
                region_feats=batch["region_feats"],
                region_boxes=batch["region_boxes"],
                region_mask=batch["region_mask"],
                dinov2_cls=batch["dinov2_cls"],
                dinov2_patches=batch["dinov2_patches"],
                patch_mask=batch["patch_mask"],
                tag_ids=batch["tag_ids"],
                tag_mask=batch["tag_mask"],
                beam_size=beam_size,
                max_len=max_len,
                length_penalty=length_penalty,
                repetition_penalty=repetition_penalty,
            )
            if "mean_alpha_obj" in info:
                alpha_obj_vals.append(float(info["mean_alpha_obj"]))
                alpha_glb_vals.append(float(info["mean_alpha_global"]))

            for b, img_id in enumerate(batch["image_id"]):
                preds[img_id] = self.tokenizer.decode(seqs[b].tolist())
                refs[img_id] = batch["references"][b]

        diagnostics: Dict[str, Any] = {}
        if alpha_obj_vals:
            diagnostics["mean_alpha_obj"] = round(sum(alpha_obj_vals) / len(alpha_obj_vals), 4)
            diagnostics["mean_alpha_global"] = round(sum(alpha_glb_vals) / len(alpha_glb_vals), 4)
        return preds, refs, diagnostics

    def evaluate(
        self,
        loader: DataLoader,
        beam_size: int = 4,
        max_len: int = 24,
        length_penalty: float = 0.8,
        repetition_penalty: float = 1.15,
        corpus_refs: Optional[List[List[str]]] = None,
        use_official: bool = True,
    ) -> tuple[Dict[str, object], Dict[str, str], Dict[str, List[str]], Dict[str, Any]]:
        preds, refs, diag = self.predict(
            loader,
            beam_size=beam_size,
            max_len=max_len,
            length_penalty=length_penalty,
            repetition_penalty=repetition_penalty,
        )
        ev = CaptionEvaluator(prefer_pycocoevalcap=use_official)
        metrics = ev.evaluate(preds, refs, corpus_references=corpus_refs)
        if diag:
            metrics.update(diag)
        return metrics, preds, refs, diag

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        scst_loader: Optional[DataLoader] = None,
        ce_epochs: int = 18,
        ce_lr: float = 5e-4,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.12,
        enable_scst: bool = True,
        scst_epochs: int = 4,
        scst_lr: float = 8e-5,
        scst_sample_k: int = 1,
        early_stop_patience: int = 0,
        beam_size: int = 4,
        max_gen_len: int = 24,
        length_penalty: float = 0.8,
        repetition_penalty: float = 1.15,
        corpus_refs: Optional[List[List[str]]] = None,
        label: str = "model",
    ) -> Dict[str, Any]:
        history: Dict[str, List[Any]] = {
            "epoch": [],
            "stage": [],
            "train_loss": [],
            "val_loss": [],
            "val_cider": [],
            "val_bleu4": [],
            "val_rouge_l": [],
            "val_meteor": [],
            "val_spice": [],
            "lr": [],
        }

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=ce_lr, weight_decay=weight_decay, betas=(0.9, 0.98)
        )
        total_steps = max(1, ce_epochs * len(train_loader))
        warmup_steps = int(total_steps * warmup_ratio)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda s: self._lr_lambda(s, total_steps, warmup_steps)
        )

        best_cider = -1.0
        no_improve = 0
        best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        start_time = time.time()

        # ---------------- Stage 1: Label-Smoothed Cross-Entropy ----------------
        for epoch in range(1, ce_epochs + 1):
            self.model.train()
            running_loss = 0.0
            n_batches = 0

            for raw_batch in train_loader:
                batch = _to_device(raw_batch, self.device)
                optimizer.zero_grad(set_to_none=True)

                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.amp_bf16,
                ):
                    out = self.model(
                        region_feats=batch["region_feats"],
                        region_boxes=batch["region_boxes"],
                        region_mask=batch["region_mask"],
                        dinov2_cls=batch["dinov2_cls"],
                        dinov2_patches=batch["dinov2_patches"],
                        patch_mask=batch["patch_mask"],
                        tag_ids=batch["tag_ids"],
                        tag_mask=batch["tag_mask"],
                        caption_in_ids=batch["caption_in_ids"],
                    )
                    loss_ce = self.ce_loss_fn(out["logits"], batch["caption_tgt_ids"])
                    loss = loss_ce
                    if self.align_loss_weight > 0.0 and "pooled_vis" in out:
                        loss_align = self.align_loss_fn(
                            out["pooled_vis"],
                            self.model.decoder.token_embed,
                            batch["caption_tgt_ids"],
                            pad_id=self.tokenizer.pad_id,
                        )
                        loss = loss + self.align_loss_weight * loss_align

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                optimizer.step()
                scheduler.step()

                running_loss += float(loss.detach().item())
                n_batches += 1

            avg_loss = running_loss / max(n_batches, 1)
            val_loss = self.compute_val_loss(val_loader)
            val_metrics, _, _, _ = self.evaluate(
                val_loader,
                beam_size=1,  # fast greedy during epoch tracking
                max_len=max_gen_len,
                length_penalty=length_penalty,
                repetition_penalty=repetition_penalty,
                corpus_refs=corpus_refs,
                use_official=False,
            )
            val_cider = float(val_metrics["CIDEr"])
            cur_lr = float(optimizer.param_groups[0]["lr"])

            history["epoch"].append(epoch)
            history["stage"].append("CE")
            history["train_loss"].append(round(avg_loss, 4))
            history["val_loss"].append(round(val_loss, 4))
            history["val_cider"].append(val_cider)
            history["val_bleu4"].append(float(val_metrics["BLEU@4"]))
            history["val_rouge_l"].append(float(val_metrics["ROUGE-L"]))
            history["val_meteor"].append(float(val_metrics["METEOR"]))
            history["val_spice"].append(float(val_metrics["SPICE"]))
            history["lr"].append(cur_lr)

            if val_cider >= best_cider:
                best_cider = val_cider
                no_improve = 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                no_improve += 1

            if epoch == 1 or epoch % max(1, ce_epochs // 6) == 0 or epoch == ce_epochs:
                print(
                    f"[{label}] CE Epoch {epoch:02d}/{ce_epochs:02d} | "
                    f"train_loss={avg_loss:.4f} val_loss={val_loss:.4f} | val B@4={val_metrics['BLEU@4']:.2f} "
                    f"R-L={val_metrics['ROUGE-L']:.2f} CIDEr={val_cider:.2f}"
                )

            if early_stop_patience > 0 and no_improve >= early_stop_patience:
                print(f"[{label}] Early stopping at CE epoch {epoch} (no CIDEr gain for {no_improve} epochs).")
                break

        # Load best CE checkpoint before Stage 2
        self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})

        # ---------------- Stage 2: SCST CIDEr-D Optimization ----------------
        if enable_scst and scst_epochs > 0 and scst_loader is not None:
            # Precompute IDF table across all training references once
            all_refs = corpus_refs if corpus_refs else [r for b in scst_loader for r in b["references"]]
            df, log_n = _compute_doc_freq(all_refs, max_n=4)

            scst_opt = torch.optim.AdamW(
                self.model.parameters(), lr=scst_lr, weight_decay=weight_decay
            )
            for s_ep in range(1, scst_epochs + 1):
                self.model.train()
                running_loss = 0.0
                n_batches = 0
                for raw_batch in scst_loader:
                    batch = _to_device(raw_batch, self.device)
                    scst_opt.zero_grad(set_to_none=True)

                    memory, mem_mask, _, _ = self.model.encode_visual(
                        region_feats=batch["region_feats"],
                        region_boxes=batch["region_boxes"],
                        region_mask=batch["region_mask"],
                        dinov2_cls=batch["dinov2_cls"],
                        dinov2_patches=batch["dinov2_patches"],
                        patch_mask=batch["patch_mask"],
                        tag_ids=batch["tag_ids"],
                        tag_mask=batch["tag_mask"],
                    )

                    if scst_sample_k > 1:
                        # Multi-sample SCST with leave-one-out mean baseline (lower variance, higher CIDEr)
                        k = int(scst_sample_k)
                        all_lps = []
                        all_masks = []
                        all_rewards = []
                        for _ in range(k):
                            s_seqs, s_lps, s_mask = self.model.decoder.step_decode(
                                memory, mem_mask, max_len=max_gen_len, sample=True, temperature=1.0, repetition_penalty=repetition_penalty
                            )
                            s_caps = [self.tokenizer.decode(seq.tolist()) for seq in s_seqs]
                            s_r = torch.tensor(
                                compute_cider_batch(s_caps, batch["references"], df=df, log_n=log_n),
                                dtype=torch.float32,
                                device=self.device,
                            )
                            all_lps.append(s_lps)
                            all_masks.append(s_mask)
                            all_rewards.append(s_r)
                        r_stack = torch.stack(all_rewards, dim=0)  # (K, B)
                        r_sum = r_stack.sum(dim=0)
                        loss = memory.new_tensor(0.0)
                        for j in range(k):
                            loo_base = (r_sum - r_stack[j]) / float(k - 1)
                            loss = loss + scst_policy_gradient_loss(all_lps[j], all_masks[j], r_stack[j], loo_base)
                        loss = loss / float(k)
                    else:
                        # Classic greedy-baseline SCST (Rennie et al., CVPR 2017)
                        with torch.no_grad():
                            greedy_seqs, _, _ = self.model.decoder.step_decode(
                                memory.detach(), mem_mask, max_len=max_gen_len, sample=False, repetition_penalty=repetition_penalty
                            )
                            greedy_caps = [self.tokenizer.decode(seq.tolist()) for seq in greedy_seqs]
                            base_r = torch.tensor(
                                compute_cider_batch(greedy_caps, batch["references"], df=df, log_n=log_n),
                                dtype=torch.float32,
                                device=self.device,
                            )

                        # Sampled sequence with gradients
                        samp_seqs, samp_lps, samp_mask = self.model.decoder.step_decode(
                            memory, mem_mask, max_len=max_gen_len, sample=True, temperature=1.0, repetition_penalty=repetition_penalty
                        )
                        samp_caps = [self.tokenizer.decode(seq.tolist()) for seq in samp_seqs]
                        samp_r = torch.tensor(
                            compute_cider_batch(samp_caps, batch["references"], df=df, log_n=log_n),
                            dtype=torch.float32,
                            device=self.device,
                        )

                        loss = scst_policy_gradient_loss(samp_lps, samp_mask, samp_r, base_r)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    scst_opt.step()

                    running_loss += float(loss.detach().item())
                    n_batches += 1

                avg_loss = running_loss / max(n_batches, 1)
                val_metrics, _, _, _ = self.evaluate(
                    val_loader,
                    beam_size=1,
                    max_len=max_gen_len,
                    length_penalty=length_penalty,
                    repetition_penalty=repetition_penalty,
                    corpus_refs=corpus_refs,
                    use_official=False,
                )
                val_cider = float(val_metrics["CIDEr"])
                ep_num = ce_epochs + s_ep
                val_ce_loss = self.compute_val_loss(val_loader)
                history["epoch"].append(ep_num)
                history["stage"].append("SCST")
                history["train_loss"].append(round(avg_loss, 4))
                history["val_loss"].append(round(val_ce_loss, 4))
                history["val_cider"].append(val_cider)
                history["val_bleu4"].append(float(val_metrics["BLEU@4"]))
                history["val_rouge_l"].append(float(val_metrics["ROUGE-L"]))
                history["val_meteor"].append(float(val_metrics["METEOR"]))
                history["val_spice"].append(float(val_metrics["SPICE"]))
                history["lr"].append(float(scst_opt.param_groups[0]["lr"]))

                if val_cider >= best_cider:
                    best_cider = val_cider
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

                print(
                    f"[{label}] SCST Epoch {s_ep:02d}/{scst_epochs:02d} | "
                    f"pg_loss={avg_loss:.4f} | val B@4={val_metrics['BLEU@4']:.2f} "
                    f"R-L={val_metrics['ROUGE-L']:.2f} CIDEr={val_cider:.2f}"
                )

        self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        elapsed = round(time.time() - start_time, 2)
        return {"history": history, "best_val_cider": best_cider, "train_time_sec": elapsed}
