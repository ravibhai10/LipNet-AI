"""Visualisation utilities for the LipNet training pipeline.

Generates and saves:
- Training history curves (accuracy, loss, learning rate, CER).
- Feature map visualisation from Conv3D layers (middle-frame slices).
- Sample video frame grid with predictions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from training.utils import log

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "figure.dpi": 150,
    "figure.facecolor": "white",
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ---------------------------------------------------------------------------
# Training history curves
# ---------------------------------------------------------------------------

def plot_training_history(
    history: Dict[str, List[float]],
    save_dir: Path,
) -> Dict[str, Path]:
    """Generate accuracy, loss, and learning-rate curves from training history."""
    save_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Path] = {}

    epochs = range(1, len(next(iter(history.values()))) + 1)

    # --- Loss curve ---
    if "loss" in history:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, history["loss"], "b-", label="Training Loss", linewidth=1.5)
        if "val_loss" in history:
            ax.plot(epochs, history["val_loss"], "r-", label="Validation Loss", linewidth=1.5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Training & Validation Loss")
        ax.legend(loc="upper right")
        fig.tight_layout()
        loss_path = save_dir / "loss_curve.png"
        fig.savefig(loss_path, dpi=150)
        plt.close(fig)
        saved["loss"] = loss_path
        log.info("  Loss curve saved: %s", loss_path)

    # --- Learning rate curve ---
    if "lr" in history:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(epochs, history["lr"], "purple", label="Learning Rate", linewidth=1.5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Learning Rate")
        ax.set_title("Learning Rate Schedule")
        ax.legend()
        fig.tight_layout()
        lr_path = save_dir / "lr_curve.png"
        fig.savefig(lr_path, dpi=150)
        plt.close(fig)
        saved["lr"] = lr_path
        log.info("  LR curve saved: %s", lr_path)

    # --- CER curve (if available) ---
    if "cer" in history:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, history["cer"], "b-", label="Training CER", linewidth=1.5)
        if "val_cer" in history:
            ax.plot(epochs, history["val_cer"], "r-", label="Validation CER", linewidth=1.5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Character Error Rate")
        ax.set_title("Training & Validation CER")
        ax.legend(loc="upper right")
        fig.tight_layout()
        cer_path = save_dir / "cer_curve.png"
        fig.savefig(cer_path, dpi=150)
        plt.close(fig)
        saved["cer"] = cer_path
        log.info("  CER curve saved: %s", cer_path)

    # --- Combined overview ---
    has_subplots = [k for k in ["loss", "lr", "cer"] if k in saved]
    n_plots = max(len(has_subplots), 1)
    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 4))
    if n_plots == 1:
        axes = [axes]

    plot_idx = 0
    if "loss" in history:
        ax = axes[plot_idx]
        ax.plot(epochs, history["loss"], "b-", label="Train", linewidth=1.2)
        if "val_loss" in history:
            ax.plot(epochs, history["val_loss"], "r-", label="Val", linewidth=1.2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Loss")
        ax.legend()
        ax.grid(alpha=0.3)
        plot_idx += 1

    if "lr" in history and plot_idx < n_plots:
        ax = axes[plot_idx]
        ax.plot(epochs, history["lr"], "purple", linewidth=1.2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("LR")
        ax.set_title("Learning Rate")
        ax.grid(alpha=0.3)
        plot_idx += 1

    if "cer" in history and plot_idx < n_plots:
        ax = axes[plot_idx]
        ax.plot(epochs, history["cer"], "b-", label="Train", linewidth=1.2)
        if "val_cer" in history:
            ax.plot(epochs, history["val_cer"], "r-", label="Val", linewidth=1.2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("CER")
        ax.set_title("Character Error Rate")
        ax.legend()
        ax.grid(alpha=0.3)
        plot_idx += 1

    fig.tight_layout()
    combined_path = save_dir / "training_overview.png"
    fig.savefig(combined_path, dpi=150)
    plt.close(fig)
    saved["overview"] = combined_path
    log.info("  Training overview saved: %s", combined_path)

    return saved


# ---------------------------------------------------------------------------
# Confusion matrix heatmap
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    matrix: np.ndarray,
    labels: List[str],
    save_path: Path,
    title: str = "Confusion Matrix",
) -> Path:
    """Plot and save a confusion matrix as a colour heatmap."""
    matrix_norm = matrix.astype("float") / matrix.sum(axis=1, keepdims=True).clip(min=1e-8)
    matrix_norm = np.nan_to_num(matrix_norm, 0.0)

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.2), max(7, len(labels) * 1.0)))
    im = ax.imshow(matrix_norm, cmap="Blues", vmin=0.0, vmax=1.0)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Normalised count")

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)

    for i in range(len(labels)):
        for j in range(len(labels)):
            value = matrix[i, j]
            norm_value = matrix_norm[i, j]
            colour = "white" if norm_value > 0.6 else "black"
            ax.text(j, i, str(value), ha="center", va="center", fontsize=8, color=colour)

    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("  Confusion matrix plot saved: %s", save_path)
    return save_path


# ---------------------------------------------------------------------------
# Conv3D feature map visualisation
# ---------------------------------------------------------------------------

def plot_conv3d_feature_maps(
    model: tf.keras.Model,
    sample_video: np.ndarray,
    save_dir: Path,
    layer_names: Optional[List[str]] = None,
    max_filters: int = 16,
) -> Dict[str, Path]:
    """Extract and visualise feature maps from Conv3D layers.

    Shows the middle-frame (frame 37 of 75) feature maps for each layer.
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Path] = {}

    conv_layers = []
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Conv3D):
            if layer_names is None or layer.name in layer_names:
                conv_layers.append(layer)

    if not conv_layers:
        log.warning("No Conv3D layers found for feature-map visualisation.")
        return saved

    input_tensor = model.input
    outputs = [layer.output for layer in conv_layers]
    extractor = tf.keras.Model(inputs=input_tensor, outputs=outputs, name="feature_extractor")

    batch_input = np.expand_dims(sample_video, 0).astype(np.float32)
    feature_maps = extractor.predict(batch_input, verbose=0)

    if not isinstance(feature_maps, list):
        feature_maps = [feature_maps]

    middle_frame = sample_video.shape[0] // 2  # frame 37

    for layer_idx, (layer, fmap) in enumerate(zip(conv_layers, feature_maps)):
        # Extract middle frame from the 5D tensor: (batch, T, H, W, C)
        fmap_frame = fmap[0, middle_frame]  # (H, W, C)
        n_filters = min(fmap_frame.shape[-1], max_filters)

        cols = min(8, n_filters)
        rows = int(np.ceil(n_filters / cols))

        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
        axes = np.array(axes).flatten() if rows * cols > 1 else [axes]

        for i in range(rows * cols):
            if i < n_filters:
                filt = fmap_frame[:, :, i]
                vmin, vmax = filt.min(), filt.max()
                if vmax - vmin > 1e-8:
                    filt = (filt - vmin) / (vmax - vmin)
                axes[i].imshow(filt, cmap="viridis", aspect="auto")
                axes[i].set_title(f"F{i+1}", fontsize=7)
            axes[i].axis("off")

        fig.suptitle(f"Layer: {layer.name}  |  Frame {middle_frame}  |  Shape: {fmap_frame.shape}", fontsize=10)
        fig.tight_layout()
        path = save_dir / f"feature_maps_{layer.name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved[layer.name] = path
        log.info("  Feature maps saved: %s", path)

    return saved


# ---------------------------------------------------------------------------
# Sample video visualisation
# ---------------------------------------------------------------------------

def visualize_sample_pipeline(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    save_dir: Path,
    beam_width: int = 25,
) -> None:
    """Run visualisation on a random sample from the dataset.

    Shows a grid of 75 frames with the model's decoded prediction.
    """
    from training.metrics import decode_ctc

    for batch_video, batch_labels, batch_input_len, batch_label_len in dataset.take(1):
        sample_video = batch_video[0].numpy()  # (75, 46, 140, 1)
        break

    # Run prediction
    pred = model.predict(batch_video[:1], verbose=0)
    decoded_text, confidence = decode_ctc(pred, beam_width=beam_width)

    log.info("")
    log.info("=" * 72)
    log.info("  FEATURE MAP VISUALISATION")
    log.info("  Sample video shape: %s", sample_video.shape)
    log.info("  Prediction: '%s' (confidence: %.4f)", decoded_text, confidence)
    log.info("=" * 72)

    # Feature maps
    plot_conv3d_feature_maps(model, sample_video, save_dir)

    # Save sample frame grid (show 9 evenly-spaced frames)
    n_frames = sample_video.shape[0]
    indices = np.linspace(0, n_frames - 1, 9, dtype=int)

    fig, axes = plt.subplots(1, 9, figsize=(18, 3))
    for i, idx in enumerate(indices):
        frame = sample_video[idx, :, :, 0]
        axes[i].imshow(frame, cmap="gray", vmin=0, vmax=1)
        axes[i].set_title(f"F{idx}", fontsize=8)
        axes[i].axis("off")

    fig.suptitle(f"Prediction: '{decoded_text}' (conf: {confidence:.2%})", fontsize=12)
    fig.tight_layout()
    sample_path = save_dir / "sample_video_frames.png"
    fig.savefig(sample_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("  Sample video frames saved: %s", sample_path)
