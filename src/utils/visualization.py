"""Publication-quality visualization utilities for the PICO comparison & viva deck."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw


def _get_plt():
    """Lazy Matplotlib import keeps web inference RAM minimal (<1 MB overlay)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _apply_turbo_colormap(heat_01: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy uint8 turbo-inspired colormap (zero Matplotlib RAM overhead)."""
    x = np.clip(heat_01.astype(np.float32), 0.0, 1.0)
    # Compact polynomial approximation of Turbo colormap (Anton Mikhailov, Google)
    stops = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    r = np.interp(x, stops, [48, 36, 160, 250, 122])
    g = np.interp(x, stops, [18, 162, 240, 128, 4])
    b = np.interp(x, stops, [59, 232, 82, 24, 3])
    return np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)


# Palette: slate baseline vs vibrant teal/indigo proposed hybrid
COLOR_BASELINE = "#64748b"
COLOR_HYBRID = "#0ea5e9"
COLOR_GAIN = "#10b981"
COLOR_PAPER = "#8b5cf6"


def plot_metric_comparison(
    baseline_metrics: Dict[str, Any],
    hybrid_metrics: Dict[str, Any],
    out_path: str | Path,
    title: str = "VinVL Baseline vs. Hybrid VinVL-DINOv2 Fusion (Measured Test Split)",
) -> None:
    keys = ["BLEU@1", "BLEU@4", "METEOR", "ROUGE-L", "SPICE"]
    base_vals = [float(baseline_metrics.get(k, 0.0)) for k in keys]
    hyb_vals = [float(hybrid_metrics.get(k, 0.0)) for k in keys]

    plt = _get_plt()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [3.2, 1.1]})
    fig.patch.set_facecolor("#ffffff")

    x = np.arange(len(keys))
    w = 0.36
    b1 = ax1.bar(x - w / 2, base_vals, w, label="VinVL Baseline (Object Only)", color=COLOR_BASELINE, edgecolor="#334155", linewidth=0.6)
    b2 = ax1.bar(x + w / 2, hyb_vals, w, label="Hybrid VinVL-DINOv2 (Proposed)", color=COLOR_HYBRID, edgecolor="#0369a1", linewidth=0.6)

    for rect in b1:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, color="#334155")
    for rect in b2:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0369a1")

    ax1.set_xticks(x)
    ax1.set_xticklabels(keys, fontsize=10, fontweight="bold")
    ax1.set_ylabel("Score (0 - 100)", fontsize=10)
    ax1.set_title("Language & Semantic Metrics", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, max(max(base_vals + hyb_vals, default=50) * 1.32, 20))
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 0.99))

    # CIDEr panel (different scale, e.g. 0-200+)
    c_base = float(baseline_metrics.get("CIDEr", 0.0))
    c_hyb = float(hybrid_metrics.get("CIDEr", 0.0))
    cb = ax2.bar([0, 1], [c_base, c_hyb], width=0.58, color=[COLOR_BASELINE, COLOR_HYBRID], edgecolor=["#334155", "#0369a1"], linewidth=0.6)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["VinVL\nBaseline", "Hybrid\n(Ours)"], fontsize=9.5, fontweight="bold")
    ax2.set_title("CIDEr-D Score", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, max(c_base, c_hyb, 20) * 1.25)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for rect, col in zip(cb, ["#334155", "#0369a1"]):
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 1.5, f"{h:.2f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=col)

    delta_c = c_hyb - c_base
    sign = "+" if delta_c >= 0 else ""
    ax2.annotate(
        f"Δ {sign}{delta_c:.2f}",
        xy=(0.5, max(c_base, c_hyb) * 1.13),
        ha="center",
        fontsize=9.5,
        fontweight="bold",
        color=COLOR_GAIN if delta_c >= 0 else "#dc2626",
    )

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(p, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(
    base_history: Dict[str, List[Any]],
    hybrid_history: Dict[str, List[Any]],
    out_path: str | Path,
) -> None:
    plt = _get_plt()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    fig.patch.set_facecolor("#ffffff")

    def mark_scst(ax: plt.Axes, hist: Dict[str, List[Any]]) -> None:
        stages = hist.get("stage", [])
        if "SCST" in stages:
            idx = stages.index("SCST")
            ep = hist["epoch"][idx]
            ax.axvline(ep - 0.5, color="#f59e0b", linestyle=":", linewidth=1.6, label="SCST CIDEr RL start")

    # Loss
    axes[0].plot(base_history["epoch"], base_history["train_loss"], "-o", markersize=3, color=COLOR_BASELINE, label="VinVL Baseline")
    axes[0].plot(hybrid_history["epoch"], hybrid_history["train_loss"], "-s", markersize=3, color=COLOR_HYBRID, label="Hybrid VinVL-DINOv2")
    mark_scst(axes[0], hybrid_history)
    axes[0].set_title("Training Loss (CE -> SCST)", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8.5)

    # Validation CIDEr
    axes[1].plot(base_history["epoch"], base_history["val_cider"], "-o", markersize=3, color=COLOR_BASELINE, label="VinVL Baseline")
    axes[1].plot(hybrid_history["epoch"], hybrid_history["val_cider"], "-s", markersize=3, color=COLOR_HYBRID, label="Hybrid VinVL-DINOv2")
    mark_scst(axes[1], hybrid_history)
    axes[1].set_title("Validation CIDEr-D Trajectory", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("CIDEr-D")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8.5)

    # Validation BLEU@4
    axes[2].plot(base_history["epoch"], base_history["val_bleu4"], "-o", markersize=3, color=COLOR_BASELINE, label="VinVL Baseline")
    axes[2].plot(hybrid_history["epoch"], hybrid_history["val_bleu4"], "-s", markersize=3, color=COLOR_HYBRID, label="Hybrid VinVL-DINOv2")
    mark_scst(axes[2], hybrid_history)
    axes[2].set_title("Validation BLEU@4 Trajectory", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("BLEU@4")
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=8.5)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(p, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_fusion_gate_weights(
    alpha_obj: float,
    alpha_global: float,
    out_path: str | Path,
    region_alphas: Optional[List[float]] = None,
) -> None:
    plt = _get_plt()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.8), gridspec_kw={"width_ratios": [1, 1.8]})
    fig.patch.set_facecolor("#ffffff")

    ax1.bar(
        ["VinVL\n(Object α)", "DINOv2\n(Global 1-α)"],
        [alpha_obj * 100.0, alpha_global * 100.0],
        color=["#475569", COLOR_HYBRID],
        width=0.55,
    )
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("Mean Learned Gate Weight (%)")
    ax1.set_title("Adaptive Feature Fusion Balance", fontweight="bold")
    for idx, val in enumerate([alpha_obj * 100.0, alpha_global * 100.0]):
        ax1.text(idx, val + 2.0, f"{val:.1f}%", ha="center", fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    if region_alphas and len(region_alphas) > 0:
        arr = np.asarray(region_alphas[:24], dtype=np.float32) * 100.0
        x = np.arange(len(arr))
        ax2.bar(x, arr, color="#475569", label="Object weight (α)", alpha=0.9)
        ax2.bar(x, 100.0 - arr, bottom=arr, color=COLOR_HYBRID, label="Global weight (1-α)", alpha=0.85)
        ax2.set_xlabel("Region Proposal Index")
        ax2.set_ylabel("Contribution (%)")
        ax2.set_title("Per-Region Adaptive Gate Distribution", fontweight="bold")
        ax2.legend(loc="lower right", fontsize=8.5)
        ax2.set_ylim(0, 100)
    else:
        ax2.axis("off")
        ax2.text(0.5, 0.5, "No per-region gate data available", ha="center", va="center")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_cross_attention_overlay(
    image: Image.Image,
    cross_attn_weights: np.ndarray,
    out_path: str | Path,
) -> None:
    """Overlays aggregated object->DINOv2-patch cross-attention weights using pure PIL+NumPy.

    Avoids Matplotlib canvas allocations so inference runs in <1 MB RAM on Render Free (512 MB).
    """
    size = 240
    img = image.convert("RGB").resize((size, size))
    arr = np.asarray(img, dtype=np.float32)

    # cross_attn_weights: (N, M) -> average across valid objects -> (M,)
    patch_scores = np.asarray(cross_attn_weights, dtype=np.float32).mean(axis=0)
    M = patch_scores.shape[0]
    side = max(1, int(round(np.sqrt(M))))
    grid = patch_scores[: side * side].reshape(side, side)
    grid = (grid - grid.min()) / (grid.max() - grid.min() + 1e-6)

    heat_gray = np.asarray(
        Image.fromarray((grid * 255.0).astype(np.uint8)).resize((size, size), resample=Image.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    heat_rgb = _apply_turbo_colormap(heat_gray)
    overlay_rgb = np.clip(0.55 * arr + 0.45 * heat_rgb.astype(np.float32), 0, 255).astype(np.uint8)

    pad = 12
    header_h = 28
    canvas_w = size * 3 + pad * 4
    canvas_h = size + header_h + pad * 2
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    panels = [
        ("Input Image", img),
        ("DINOv2 Cross-Attention Map", Image.fromarray(heat_rgb)),
        ("Fused Attention Overlay", Image.fromarray(overlay_rgb)),
    ]
    for idx, (title, panel_im) in enumerate(panels):
        x = pad + idx * (size + pad)
        draw.text((x + 6, 8), title, fill=(15, 23, 42))
        canvas.paste(panel_im, (x, header_h + pad // 2))

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(p, format="PNG")


def plot_qualitative_grid(
    examples: List[Dict[str, str]],
    out_path: str | Path,
) -> None:
    """Renders side-by-side sample images with Ground Truth, VinVL Baseline & Hybrid captions."""
    n = min(len(examples), 4)
    if n == 0:
        return
    plt = _get_plt()
    fig, axes = plt.subplots(n, 2, figsize=(12.5, 3.0 * n), gridspec_kw={"width_ratios": [1.0, 2.7]})
    if n == 1:
        axes = np.expand_dims(axes, axis=0)
    fig.patch.set_facecolor("#ffffff")

    for i in range(n):
        ex = examples[i]
        ax_img, ax_txt = axes[i, 0], axes[i, 1]
        img_p = Path(ex.get("image_path", ""))
        if img_p.exists():
            ax_img.imshow(Image.open(img_p).convert("RGB"))
        ax_img.set_title(f"Image #{ex.get('image_id', i)}", fontsize=10, fontweight="bold")
        ax_img.axis("off")

        ax_txt.axis("off")
        lines = [
            f"Scene: {ex.get('scene', 'N/A')}",
            f"Reference:      {ex.get('reference', '')}",
            f"VinVL Baseline: {ex.get('baseline_caption', '')}",
            f"Hybrid (Ours):  {ex.get('hybrid_caption', '')}",
        ]
        y_positions = [0.82, 0.58, 0.36, 0.14]
        colors = ["#64748b", "#0f172a", "#475569", "#0284c7"]
        weights = ["normal", "normal", "normal", "bold"]
        for txt, y, c, fw in zip(lines, y_positions, colors, weights):
            ax_txt.text(0.02, y, txt, transform=ax_txt.transAxes, fontsize=10, color=c, fontweight=fw, wrap=True, va="center")
        ax_txt.add_patch(plt.Rectangle((0.0, 0.02), 0.99, 0.94, fill=False, edgecolor="#e2e8f0", linewidth=1.2, transform=ax_txt.transAxes))

    plt.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
