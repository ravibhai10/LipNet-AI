"""Explainable AI visualisation for LipNet — publication-quality outputs.

Provides GradCAM, ScoreCAM, and per-block feature-map extraction for the
3-block Conv3D LipNet architecture.  Every function works with Keras 3 and
returns normalised float32 heatmaps in ``[0, 1]``.

Architecture reference (``app/modelutil.py``)::

    Block 1: Conv3D(128) → ReLU → MaxPool  →  (T, 23, 70, 128)
    Block 2: Conv3D(256) → ReLU → MaxPool  →  (T, 11, 35, 256)
    Block 3: Conv3D(75)  → ReLU → MaxPool  →  (T,  5, 17,  75)

Usage::

    from xai_visualization import XAIVisualizer, render_xai_comparison
    viz = XAIVisualizer(model)
    gradcam_map, scores = viz.gradcam(frames)
    render_xai_comparison(frames, gradcam_map, scores, save_path="xai.png")
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import tensorflow as tf


# ═══════════════════════════════════════════════════════════════════════════
#  XAIVisualizer — model introspection
# ═══════════════════════════════════════════════════════════════════════════

# Conv3D layer indices in the Sequential model
_CONV_INDICES = (0, 3, 6)
# MaxPool3D indices — sub-models stop here to capture post-pool activations
_POOL_INDICES = (2, 5, 8)
# Human-readable block names
BLOCK_NAMES = ("Block 1 — Conv3D(128)", "Block 2 — Conv3D(256)", "Block 3 — Conv3D(75)")


class XAIVisualizer:
    """GradCAM, ScoreCAM, and feature-map extraction for LipNet.

    Sub-models for each Conv3D block are built lazily on first call and
    cached for the lifetime of the instance.  Weight sharing with the
    parent model is guaranteed (verified with Keras 3).

    Parameters
    ----------
    model : tf.keras.Model
        The compiled LipNet model (Sequential, ``input_shape=(75,46,140,1)``).
    """

    def __init__(self, model: tf.keras.Model) -> None:
        self._model = model
        self._block_models: list[tf.keras.Model] = []
        self._built = False

    # ── lazy builder ────────────────────────────────────────────────────

    def _ensure_built(self) -> None:
        if self._built:
            return
        # Warm up the model so Sequential layer shapes are resolved
        dummy = tf.zeros((1, 75, 46, 140, 1), dtype=tf.float32)
        self._model(dummy, training=False)

        self._block_models = []
        for pool_idx in _POOL_INDICES:
            sub = tf.keras.Sequential(self._model.layers[: pool_idx + 1])
            sub(dummy, training=False)          # build sub-model
            self._block_models.append(sub)
        self._built = True

    # ── GradCAM ─────────────────────────────────────────────────────────

    def gradcam(
        self,
        frames: tf.Tensor,
        class_index: Optional[int] = None,
        target_size: Optional[tuple[int, int]] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """GradCAM heatmap over the last Conv3D block (Block 3).

        Parameters
        ----------
        frames : (T, H, W, C) float32 tensor, already normalised.
        class_index : optional target character; defaults to argmax.
        target_size : ``(H, W)`` to resize the spatial heatmap.

        Returns
        -------
        heatmap : ``(h, w)`` float32 in [0, 1], spatial average across frames.
        frame_scores : ``(T,)`` per-frame importance in [0, 1].
        """
        self._ensure_built()
        batch = tf.expand_dims(frames, axis=0)
        conv_layer = self._model.layers[_CONV_INDICES[-1]]

        with tf.GradientTape() as tape:
            x = batch
            activations = None
            for layer in self._model.layers:
                x = layer(x, training=False)
                if layer is conv_layer:
                    activations = x
            preds = x
            target = self._resolve_target(preds, class_index)
            score = tf.reduce_mean(preds[:, :, target])

        grads = tape.gradient(score, activations)
        if grads is None:
            raise ValueError("GradCAM: gradient is None — check model connectivity.")

        weights = tf.reduce_mean(grads, axis=(1, 2, 3))           # (1, C)
        weighted = tf.reduce_sum(
            activations[0] * weights[0][None, None, :], axis=-1
        )                                                           # (T, h, w)
        heatmap = tf.nn.relu(weighted)

        frame_scores = tf.reduce_mean(heatmap, axis=(1, 2))
        frame_scores = frame_scores / tf.maximum(tf.reduce_max(frame_scores), 1e-6)

        spatial = tf.reduce_mean(heatmap, axis=0)                  # (h, w)
        spatial = tf.nn.relu(spatial)
        spatial = spatial / tf.maximum(tf.reduce_max(spatial), 1e-6)
        if target_size is not None:
            spatial = tf.image.resize(
                spatial[..., None], size=target_size, method="bilinear"
            )[..., 0]
        return spatial.numpy(), frame_scores.numpy()

    # ── ScoreCAM ────────────────────────────────────────────────────────

    def scorecam(
        self,
        frames: tf.Tensor,
        class_index: Optional[int] = None,
        top_k: int = 12,
        target_size: Optional[tuple[int, int]] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """ScoreCAM attribution over the top-K channels of the last Conv3D block.

        Returns ``(heatmap (h,w) in [0,1], frame_scores (T,))``.
        """
        self._ensure_built()
        batch = tf.expand_dims(frames, axis=0)
        conv_layer = self._model.layers[_CONV_INDICES[-1]]
        intermediate = tf.keras.Model(self._model.inputs, conv_layer.output)

        preds = self._model(batch, training=False)
        target = self._resolve_target(preds, class_index)
        activations = intermediate(batch, training=False)
        _, t_len, h, w, c = activations.shape

        mean_act = tf.reduce_mean(tf.abs(activations), axis=(1, 2, 3))[0]
        k = min(top_k, int(c))
        top_channels = tf.math.top_k(mean_act, k=k).indices.numpy()

        input_h, input_w = int(frames.shape[1]), int(frames.shape[2])
        saliency = tf.zeros((h, w), dtype=tf.float32)
        for ch in top_channels:
            ch_map = tf.reduce_mean(activations[0, :, :, :, ch], axis=0)
            ch_map = ch_map / tf.maximum(tf.reduce_max(tf.abs(ch_map)), 1e-6)
            mask = tf.image.resize(
                ch_map[..., None], size=(input_h, input_w), method="bilinear"
            )[..., 0]
            masked = batch[0, :, :, :, 0] * mask[None, :, :]
            masked_batch = tf.expand_dims(masked[..., None], axis=0)
            score = self._model(masked_batch, training=False)[:, :, target]
            saliency += tf.reduce_mean(score) * ch_map

        saliency = tf.nn.relu(saliency)
        saliency = saliency / tf.maximum(tf.reduce_max(saliency), 1e-6)
        if target_size is not None:
            saliency = tf.image.resize(
                saliency[..., None], size=target_size, method="bilinear"
            )[..., 0]

        frame_scores = tf.reduce_mean(tf.abs(activations), axis=(2, 3, 4))[0]
        frame_scores = frame_scores / tf.maximum(tf.reduce_max(frame_scores), 1e-6)
        return saliency.numpy(), frame_scores.numpy()

    # ── Feature maps ────────────────────────────────────────────────────

    def feature_maps(
        self,
        frames: tf.Tensor,
        block: int = 0,
        top_k: int = 16,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract the top-K feature maps from a Conv3D block.

        Parameters
        ----------
        frames : (T, H, W, C) float32.
        block : 0, 1, or 2 (maps to Block 1, 2, 3).
        top_k : number of most-activated channels to return.

        Returns
        -------
        maps : ``(top_k, T, h, w)`` float32 in [0, 1].
        channel_scores : ``(top_k,)`` relative importance of each channel.
        """
        self._ensure_built()
        if block < 0 or block >= len(self._block_models):
            raise ValueError(f"block must be 0, 1, or 2 — got {block}")

        batch = tf.expand_dims(frames, axis=0)
        activations = self._block_models[block](batch, training=False)
        # activations: (1, T, h, w, C)
        _, t, h, w, c = activations.shape
        k = min(top_k, int(c))

        # Rank channels by mean absolute activation
        mean_abs = tf.reduce_mean(tf.abs(activations[0]), axis=(0, 1, 2))  # (C,)
        top_idx = tf.math.top_k(mean_abs, k=k).indices.numpy()

        selected = tf.gather(activations[0], top_idx, axis=-1)   # (T, h, w, k)
        selected = tf.transpose(selected, (3, 0, 1, 2))          # (k, T, h, w)

        # Normalise each channel independently
        maps = np.zeros_like(selected.numpy(), dtype=np.float32)
        for i in range(k):
            ch = selected[i].numpy()
            lo, hi = ch.min(), ch.max()
            maps[i] = (ch - lo) / max(hi - lo, 1e-6)

        scores = mean_abs.numpy()[top_idx]
        scores = scores / max(scores.max(), 1e-6)
        return maps, scores

    # ── helpers ─────────────────────────────────────────────────────────

    def _resolve_target(
        self, preds: tf.Tensor, class_index: Optional[int],
    ) -> int:
        if class_index is not None:
            return int(class_index)
        p = preds[0] if preds.ndim > 1 else preds
        if p.ndim == 2:
            p = tf.reduce_mean(p, axis=0)
        return int(tf.argmax(p[1:-1]) + 1)


# ═══════════════════════════════════════════════════════════════════════════
#  Publication-quality rendering
# ═══════════════════════════════════════════════════════════════════════════

_CMAPPABLE = "inferno"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
import matplotlib.cm as _cm  # noqa: E402


def _apply_style() -> None:
    """Set publication-quality matplotlib defaults."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "font.family": "serif",
        "font.size": 10,
        "legend.fontsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.15,
    })


def _to_display(frame: np.ndarray) -> np.ndarray:
    """Convert a single-channel (H,W) or (H,W,1) frame to displayable RGB."""
    if frame.ndim == 3 and frame.shape[-1] == 1:
        frame = frame[..., 0]
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
    return frame


def _normalise(frame: np.ndarray) -> np.ndarray:
    lo, hi = float(frame.min()), float(frame.max())
    return (frame - lo) / max(hi - lo, 1e-6)


def _heatmap_overlay(
    base_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45,
) -> np.ndarray:
    """Blend a normalised heatmap onto an RGB image."""
    coloured = _cm.get_cmap(_CMAPPABLE)(heatmap)[..., :3]
    return np.clip(
        base_rgb.astype(np.float32) * (1 - alpha)
        + coloured.astype(np.float32) * 255 * alpha,
        0, 255,
    ).astype(np.uint8)


# ── single-method comparison ────────────────────────────────────────────


def render_gradcam(
    frames: np.ndarray,
    heatmap: np.ndarray,
    frame_scores: np.ndarray,
    title: str = "GradCAM",
    save_path: Optional[str] = None,
    max_frames: int = 8,
) -> plt.Figure:
    """Render Original | Heatmap | Overlay for GradCAM.

    Parameters
    ----------
    frames : ``(T, H, W)`` or ``(T, H, W, 1)`` grayscale frames.
    heatmap : ``(h, w)`` normalised spatial heatmap.
    frame_scores : ``(T,)`` per-frame importance.
    title : figure suptitle.
    save_path : optional file path to save the figure.
    max_frames : maximum number of frames to display.

    Returns
    -------
    matplotlib Figure.
    """
    _apply_style()

    T = min(len(frame_scores), max_frames)
    top_idx = np.argsort(frame_scores)[::-1][:T]
    top_idx = np.sort(top_idx)

    fig = plt.figure(figsize=(14, 2.6 * T + 1.0))
    gs = GridSpec(T, 3, figure=fig, hspace=0.30, wspace=0.08)
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.99)

    heatmap_coloured = _cm.get_cmap(_CMAPPABLE)(heatmap)[..., :3]

    for row, fi in enumerate(top_idx):
        base = _normalise(frames[fi])
        base_rgb = _to_display(base)

        # Original
        ax_o = fig.add_subplot(gs[row, 0])
        ax_o.imshow(base_rgb)
        ax_o.set_ylabel(f"Frame {fi}\n(score {frame_scores[fi]:.2f})",
                        fontsize=8, rotation=0, labelpad=52, va="center")
        if row == 0:
            ax_o.set_title("Original", fontsize=10, fontweight="bold")
        ax_o.set_xticks([]); ax_o.set_yticks([])

        # Heatmap
        ax_h = fig.add_subplot(gs[row, 1])
        ax_h.imshow(heatmap_coloured)
        if row == 0:
            ax_h.set_title("Heatmap", fontsize=10, fontweight="bold")
        ax_h.set_xticks([]); ax_h.set_yticks([])

        # Overlay
        ax_v = fig.add_subplot(gs[row, 2])
        ax_v.imshow(_heatmap_overlay(base_rgb, heatmap))
        if row == 0:
            ax_v.set_title("Overlay", fontsize=10, fontweight="bold")
        ax_v.set_xticks([]); ax_v.set_yticks([])

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def render_scorecam(
    frames: np.ndarray,
    heatmap: np.ndarray,
    frame_scores: np.ndarray,
    title: str = "ScoreCAM",
    save_path: Optional[str] = None,
    max_frames: int = 8,
) -> plt.Figure:
    """Render Original | Heatmap | Overlay for ScoreCAM.

    Same signature as :func:`render_gradcam`.
    """
    # ScoreCAM uses the same layout; just changes the title.
    return render_gradcam(frames, heatmap, frame_scores,
                          title=title, save_path=save_path, max_frames=max_frames)


# ── feature maps ────────────────────────────────────────────────────────


def render_feature_maps(
    frames: np.ndarray,
    maps: np.ndarray,
    channel_scores: np.ndarray,
    block_name: str = "Block 1",
    save_path: Optional[str] = None,
    max_channels: int = 16,
    max_frames: int = 6,
) -> plt.Figure:
    """Render top-K feature maps from one Conv3D block.

    Layout::

        Row 0: Original frames (one per column)
        Rows 1–K: Feature map grid (channels × selected frames)

    Parameters
    ----------
    frames : ``(T, H, W)`` or ``(T, H, W, 1)`` grayscale.
    maps : ``(K, T, h, w)`` normalised feature maps.
    channel_scores : ``(K,)`` per-channel importance.
    block_name : title label for the block.
    save_path : optional save path.
    max_channels : max channels to display.
    max_frames : max frames to display.

    Returns
    -------
    matplotlib Figure.
    """
    _apply_style()

    K = min(maps.shape[0], max_channels)
    T = min(maps.shape[1], max_frames)

    cmap = _cm.get_cmap(_CMAPPABLE)

    fig = plt.figure(figsize=(3.0 * T + 2.0, 2.0 * K + 2.0))
    # Col 0 is a narrow label column; cols 1..T hold the actual images
    gs = GridSpec(K + 1, T + 1, figure=fig, hspace=0.25, wspace=0.06,
                  width_ratios=[1.4] + [1] * T)
    fig.suptitle(f"{block_name} — Top {K} Feature Maps",
                 fontsize=13, fontweight="bold", y=0.99)

    # Row 0: original frames (col 0 = label, cols 1..T = frames)
    ax_label = fig.add_subplot(gs[0, 0])
    ax_label.text(0.5, 0.5, "Original", transform=ax_label.transAxes,
                  fontsize=9, fontweight="bold", ha="center", va="center")
    ax_label.axis("off")

    for col in range(T):
        ax = fig.add_subplot(gs[0, col + 1])
        ax.imshow(_to_display(_normalise(frames[col])))
        ax.set_title(f"Frame {col}", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])

    # Rows 1–K: feature maps
    for ch_idx in range(K):
        ax_label = fig.add_subplot(gs[ch_idx + 1, 0])
        ax_label.text(0.5, 0.5,
                      f"Ch {ch_idx}\n({channel_scores[ch_idx]:.2f})",
                      transform=ax_label.transAxes,
                      fontsize=7, ha="center", va="center")
        ax_label.axis("off")

        for col in range(T):
            ax = fig.add_subplot(gs[ch_idx + 1, col + 1])
            ax.imshow(cmap(maps[ch_idx, col]))
            ax.set_xticks([]); ax.set_yticks([])

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


# ── combined comparison ─────────────────────────────────────────────────


def render_xai_comparison(
    frames: np.ndarray,
    gradcam_heatmap: np.ndarray,
    gradcam_scores: np.ndarray,
    scorecam_heatmap: np.ndarray,
    scorecam_scores: np.ndarray,
    save_path: Optional[str] = None,
    max_frames: int = 6,
) -> plt.Figure:
    """Publication-quality 3-row comparison: Original / GradCAM / ScoreCAM.

    Each row shows: Original → Heatmap → Overlay for each selected frame.

    Parameters
    ----------
    frames : ``(T, H, W)`` or ``(T, H, W, 1)``.
    gradcam_heatmap, scorecam_heatmap : ``(h, w)`` in [0, 1].
    gradcam_scores, scorecam_scores : ``(T,)`` per-frame importance.
    save_path : optional file path.
    max_frames : frames to display.

    Returns
    -------
    matplotlib Figure.
    """
    _apply_style()

    cmap = _cm.get_cmap(_CMAPPABLE)

    T = min(len(gradcam_scores), max_frames)
    # Pick the T most important frames by averaged importance
    combined = (gradcam_scores + scorecam_scores) / 2.0
    top_idx = np.sort(np.argsort(combined)[::-1][:T])

    fig = plt.figure(figsize=(16, 7.5))
    gs = GridSpec(3, T + 1, figure=fig, hspace=0.30, wspace=0.06,
                  width_ratios=[1.3] + [1] * T)
    fig.suptitle("LipNet Explainable AI — GradCAM vs ScoreCAM",
                 fontsize=15, fontweight="bold", y=0.99)

    row_labels = ["Input", "GradCAM", "ScoreCAM"]
    heatmaps = [None, gradcam_heatmap, scorecam_heatmap]
    scores_list = [combined, gradcam_scores, scorecam_scores]

    for row in range(3):
        # Row label
        ax_label = fig.add_subplot(gs[row, 0])
        ax_label.text(
            0.5, 0.5, row_labels[row], transform=ax_label.transAxes,
            fontsize=12, fontweight="bold", ha="center", va="center",
            color=["#333333", "#E11D48", "#2563EB"][row],
        )
        ax_label.axis("off")

        for col, fi in enumerate(top_idx):
            ax = fig.add_subplot(gs[row, col + 1])
            base = _to_display(_normalise(frames[fi]))

            if row == 0:
                ax.imshow(base)
            else:
                hm = heatmaps[row]
                coloured = cmap(hm)[..., :3]
                overlay = np.clip(
                    base.astype(np.float32) * 0.55
                    + coloured.astype(np.float32) * 255 * 0.45,
                    0, 255,
                ).astype(np.uint8)
                ax.imshow(overlay)

            score_val = scores_list[row][fi]
            ax.set_title(f"f{fi} ({score_val:.2f})", fontsize=8, pad=3)
            ax.set_xticks([]); ax.set_yticks([])

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight",
                    facecolor="white", edgecolor="none")
    return fig


__all__ = [
    "XAIVisualizer",
    "BLOCK_NAMES",
    "render_gradcam",
    "render_scorecam",
    "render_feature_maps",
    "render_xai_comparison",
]
