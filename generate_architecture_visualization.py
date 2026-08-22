#!/usr/bin/env python3
"""Generate real, layer-by-layer visualizations of the actual LipNet model.

Runs a single forward pass of a REAL recorded sample (from dataset/hello)
through the ACTUAL pretrained LipNet checkpoint, capturing the output of
every major layer.  Each layer gets a folder under ``architecture_visualization/``
containing ``layer_output.png``, ``metadata.json`` and ``description.txt``.
Finally a seminar-ready ``summary.pdf`` is generated.

Usage:
    python generate_architecture_visualization.py
"""

from __future__ import annotations

import json
import sys
import os
from pathlib import Path

# Suppress TF verbosity
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

APP_DIR = PROJECT_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

OUT_ROOT = PROJECT_ROOT / "architecture_visualization"

# Real recorded sample: longest "hello" clip (44 frames already at 46x140)
SAMPLE_DIR = PROJECT_ROOT / "dataset" / "hello"
SAMPLE_PREFIX = "word_20260803_222741_905665"

TARGET_FRAMES = 75
TARGET_SIZE = (46, 140)  # (H, W)

import tensorflow as tf
from app.modelutil import load_model

VOCAB = "abcdefghijklmnopqrstuvwxyz'?!123456789 "
# 41 output units aligned with the trained checkpoint:
# index 0 = <unk>, indexes 1..39 = vocab chars, index 40 = CTC blank
PYCTC_LABELS = ["<unk>"] + list(VOCAB) + [""]

# Sequential layer index (as in modelutil.load_model)
LAYER_INDICES = {
    "input": None,
    "conv3d_block_1": (0, 1),        # Conv3D(128) + ReLU
    "maxpool3d_block_1": (2,),       # MaxPool3D(1,2,2)
    "conv3d_block_2": (3, 4),        # Conv3D(256) + ReLU
    "maxpool3d_block_2": (5,),       # MaxPool3D(1,2,2)
    "conv3d_block_3": (6, 7),        # Conv3D(75) + ReLU
    "maxpool3d_block_3": (8,),       # MaxPool3D(1,2,2)
    "timedist_flatten": (9,),        # TimeDistributed(Flatten)
    "bilstm_1": (10,),               # Bidirectional(LSTM(128))
    "bilstm_2": (12,),               # Bidirectional(LSTM(128))
    "softmax_output": (14,),         # Dense(41, softmax)
}

ORDER = [
    "input",
    "conv3d_block_1",
    "maxpool3d_block_1",
    "conv3d_block_2",
    "maxpool3d_block_2",
    "conv3d_block_3",
    "maxpool3d_block_3",
    "timedist_flatten",
    "bilstm_1",
    "bilstm_2",
    "softmax_output",
]

DISPLAY_NAMES = {
    "input": "Input",
    "conv3d_block_1": "Conv3D Block 1",
    "maxpool3d_block_1": "MaxPool3D Block 1",
    "conv3d_block_2": "Conv3D Block 2",
    "maxpool3d_block_2": "MaxPool3D Block 2",
    "conv3d_block_3": "Conv3D Block 3",
    "maxpool3d_block_3": "MaxPool3D Block 3",
    "timedist_flatten": "TimeDistributed Flatten",
    "bilstm_1": "Bidirectional LSTM 1",
    "bilstm_2": "Bidirectional LSTM 2",
    "softmax_output": "Softmax Output",
}


# ---------------------------------------------------------------------------
# Real sample loading (already preprocessed mouth crops, 46x140 grayscale)
# ---------------------------------------------------------------------------
def load_real_sample(sample_dir: Path, prefix: str) -> np.ndarray:
    """Load the real recorded frames and produce a (75, 46, 140, 1) tensor.

    Frames are flat 46x140 grayscale mouth-crop JPGs named
    ``<prefix>_frame_NN.jpg`` saved during real recording.  Only frames whose
    filename starts with ``prefix`` are selected, then uniformly sampled to 75
    frames (same as training preprocess) and z-score normalized (same as the
    app inference pipeline that uses this exact pretrained checkpoint).
    """
    frame_files = sorted(
        f for f in sample_dir.iterdir()
        if f.is_file()
        and f.name.startswith(prefix)
        and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    if len(frame_files) < 2:
        raise FileNotFoundError(f"No frames with prefix '{prefix}' found in {sample_dir}")

    indices = np.linspace(0, len(frame_files) - 1, TARGET_FRAMES, dtype=int)
    frames = []
    for idx in indices:
        img = cv2.imread(str(frame_files[idx]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError(f"Could not read {frame_files[idx]}")
        img = cv2.resize(img, (TARGET_SIZE[1], TARGET_SIZE[0]), interpolation=cv2.INTER_AREA)
        frames.append(img)

    video = np.stack(frames, axis=0).astype(np.float32)  # (75, 46, 140)
    video = video[..., np.newaxis]                       # (75, 46, 140, 1)

    # z-score normalization (matches app.utils.load_video / run_lipnet_inference)
    mean = video.mean()
    std = video.std()
    if std < 1e-6:
        std = 1.0
    video = (video - mean) / std
    return video


# ---------------------------------------------------------------------------
# Figure helpers
# ---------------------------------------------------------------------------
def normalize_map(arr: np.ndarray) -> np.ndarray:
    """Min-max normalize a 2-D array to [0, 1]."""
    a = arr.astype(np.float32)
    vmin, vmax = float(a.min()), float(a.max())
    if vmax - vmin < 1e-8:
        return np.zeros_like(a)
    return (a - vmin) / (vmax - vmin)


def save_fig(fig, path: Path, dpi: int = 130) -> None:
    fig.tight_layout()
    fig.savefig(str(path), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def pick_mid_slice(arr: np.ndarray, axis: int) -> int:
    """Choose a representative index along an axis (max average activity)."""
    act = np.abs(arr).mean(axis=tuple(i for i in range(arr.ndim) if i != axis))
    return int(np.argmax(act))


def pick_feature_channel(feature_map: np.ndarray) -> int:
    """Choose the channel with the highest spatial variance."""
    variances = feature_map.var(axis=(0, 1, 2))  # over T, H, W
    return int(np.argmax(variances))


# ---------------------------------------------------------------------------
# Per-stage visualizations
# ---------------------------------------------------------------------------
def vis_input(tensor: np.ndarray) -> Path:
    """Montage of real frames from the 75-frame sample."""
    B = tensor.shape[0]
    idxs = np.linspace(0, B - 1, 8, dtype=int)
    fig, axes = plt.subplots(2, 4, figsize=(14, 5))
    for ax, i in zip(axes.flat, idxs):
        frame = tensor[i].squeeze()
        ax.imshow(frame, cmap="gray", vmin=-1, vmax=1)
        ax.set_title(f"Frame {i}")
        ax.axis("off")
    fig.suptitle("Real LipNet Input — 75 grayscale mouth-crop frames (z-scored)",
                 fontsize=13, fontweight="bold")
    path = OUT_ROOT / ORDER[0] / "layer_output.png"
    save_fig(fig, path)
    return path


def vis_conv(output: np.ndarray, stage: str) -> Path:
    out = output[0]  # (T, H, W, C)
    c = pick_feature_channel(out)
    t = pick_mid_slice(out[..., c], axis=0)
    rmap = normalize_map(out[t, :, :, c])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    im1 = axes[0].imshow(rmap, cmap="viridis")
    fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    axes[0].set_title(f"Representative map\nchannel {c} · frame {t}")

    grid_tiles = []
    channels = np.linspace(0, out.shape[-1] - 1, 16, dtype=int)
    for k in range(16):
        grid_tiles.append(normalize_map(out[t, :, :, int(channels[k])]))
    grid_img = np.vstack([np.hstack(grid_tiles[i:i + 4]) for i in range(0, 16, 4)])
    im2 = axes[1].imshow(grid_img, cmap="viridis")
    fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    axes[1].set_title(f"16 channels @ frame {t}")
    axes[1].set_xticks([])
    axes[1].set_yticks([])

    fig.suptitle(f"{stage} — output {tuple(out.shape)}", fontsize=12, fontweight="bold")
    path = OUT_ROOT / f"{stage}" / "layer_output.png"
    save_fig(fig, path)
    return path


def vis_pool(output: np.ndarray, stage: str) -> Path:
    out = output[0]  # (T, H, W, C)
    c = pick_feature_channel(out)
    t = pick_mid_slice(out[..., c], axis=0)
    rmap = normalize_map(out[t, :, :, c])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    im1 = axes[0].imshow(rmap, cmap="plasma")
    fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    axes[0].set_title(f"Pooled map\nchannel {c} · frame {t}")

    grid_tiles = []
    channels = np.linspace(0, out.shape[-1] - 1, 16, dtype=int)
    for k in range(16):
        grid_tiles.append(normalize_map(out[t, :, :, int(channels[k])]))
    grid_img = np.vstack([np.hstack(grid_tiles[i:i + 4]) for i in range(0, 16, 4)])
    im2 = axes[1].imshow(grid_img, cmap="plasma")
    fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    axes[1].set_title(f"16 channels @ frame {t}")
    axes[1].set_xticks([])
    axes[1].set_yticks([])

    fig.suptitle(f"{stage} — output {tuple(out.shape)}", fontsize=12, fontweight="bold")
    path = OUT_ROOT / f"{stage}" / "layer_output.png"
    save_fig(fig, path)
    return path


def vis_flatten(output: np.ndarray) -> Path:
    """Heatmap of one representative flattened vector + full 75x6375 view."""
    out = output[0]  # (T, F) where F = 6375
    T, F = out.shape
    t = pick_mid_slice(out, axis=0)
    vector = out[t]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7),
                                   gridspec_kw={"height_ratios": [1, 3]})

    # Representative flattened vector (single strip)
    strip = vector[np.newaxis, :]
    im1 = ax1.imshow(strip, aspect="auto", cmap="magma",
                     extent=(0.0, float(F), 0.0, 1.0))
    fig.colorbar(im1, ax=ax1, fraction=0.03, pad=0.02)
    ax1.set_yticks([])
    ax1.set_title(f"Representative flattened vector @ frame {t} — {F} features")

    # Full time × features heatmap (downsampled for legibility)
    step = max(1, F // 1600)
    vis = out[:, ::step]
    im2 = ax2.imshow(vis, aspect="auto", cmap="magma",
                     extent=(0.0, float(F), float(T - 1), 0.0))
    fig.colorbar(im2, ax=ax2, fraction=0.03, pad=0.02)
    ax2.set_xlabel("Flattened feature index")
    ax2.set_ylabel("Timestep (frame)")
    ax2.set_title("Full (75 timesteps × 6375 features) activation heatmap")

    fig.suptitle("TimeDistributed Flatten — output (75, 6375)", fontsize=12, fontweight="bold")
    path = OUT_ROOT / "timedist_flatten" / "layer_output.png"
    save_fig(fig, path)
    return path


def vis_bilstm(output: np.ndarray, stage: str) -> Path:
    """Hidden-state activations as a heatmap over time."""
    out = output[0]  # (T, 256)
    T, D = out.shape

    fig, ax = plt.subplots(figsize=(13, 6))
    im = ax.imshow(out.T, aspect="auto", cmap="RdBu_r",
                   extent=(0.0, float(T), 0.0, float(D)))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                 label="hidden activation")
    ax.set_xlabel("Timestep (frame)")
    ax.set_ylabel("Hidden unit")
    ax.set_yticks([])
    ax.set_title(f"{stage} — output ({T}, {D}) — hidden-state activations over time",
                 fontsize=12, fontweight="bold")
    path = OUT_ROOT / f"{stage}" / "layer_output.png"
    save_fig(fig, path)
    return path


def vis_softmax(output: np.ndarray) -> Path:
    """Top-10 probability bar chart + time-probability matrix."""
    probs = output[0]  # (T, 41)
    T = probs.shape[0]

    # Find the timestep with the highest single-class confidence
    flat_idx = np.argmax(probs, axis=None)
    t = flat_idx // probs.shape[1]

    row = probs[t]
    top_idx = np.argsort(row)[::-1][:10]
    top_probs = row[top_idx]
    labels = [f"{PYCTC_LABELS[i]}" if PYCTC_LABELS[i] else "blank" for i in top_idx]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Bar chart
    bars = ax1.barh(range(len(top_probs)), top_probs, color="#1f77b4")
    ax1.set_yticks(range(len(top_probs)))
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("Probability")
    ax1.set_title(f"Top-10 predictions @ frame {t} "
                  f"(confidence {row.max():.3f})")
    for bar, p in zip(bars, top_probs):
        ax1.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                 f"{p:.3f}", va="center", fontsize=8)

    # Time × class matrix
    im2 = ax2.imshow(probs.T, aspect="auto", cmap="Blues",
                     extent=(0.0, float(T), 0.0, 41.0))
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04, label="probability")
    ax2.set_xlabel("Timestep (frame)")
    ax2.set_ylabel("Class index")
    ax2.set_yticks(np.arange(41)[::5])
    ax2.set_title("(75 timesteps × 41 classes) character probabilities")

    fig.suptitle("Softmax Output — per-timestep character probabilities (75, 41)",
                 fontsize=12, fontweight="bold")
    path = OUT_ROOT / "softmax_output" / "layer_output.png"
    save_fig(fig, path)
    return path


# ---------------------------------------------------------------------------
# Metadata / description writers
# ---------------------------------------------------------------------------
PURPOSE = {
    "input": "Raw input video: 75 grayscale mouth-crop frames (z-score normalized).",
    "conv3d_block_1": "Extract low-level spatio-temporal features (lip edges, contours, subtle mouth-motion patterns) using 128 3-D convolution filters.",
    "maxpool3d_block_1": "Downsample the spatial dimensions by 2x while preserving all 75 timesteps, reducing compute for deeper layers.",
    "conv3d_block_2": "Learn mid-level visual features — lip shapes, mouth openings and phonetic articulations — with 256 filters.",
    "maxpool3d_block_2": "Further 2x spatial downsampling; builds translation invariance and reduces the feature-map size.",
    "conv3d_block_3": "Learn high-level visual features that correspond to character-discriminative mouth configurations (75 filters).",
    "maxpool3d_block_3": "Final spatial downsampling before the temporal sequence model.",
    "timedist_flatten": "Flatten each timestep's spatial feature map (5×17×75) into a 6 375-dimensional visual vector per frame.",
    "bilstm_1": "Model the temporal evolution of mouth shapes over 75 frames in both directions (forward + backward), producing 256 hidden units per frame.",
    "bilstm_2": "Second bidirectional LSTM — captures word-level dynamics, co-articulation and longer-range lip-movement context.",
    "softmax_output": "Produce a per-timestep probability distribution over the 41 output classes (40 GRID characters + CTC blank).",
}

CHANGED = {
    "input": "— (first layer).",
    "conv3d_block_1": "Raw pixel values are convolved with 128 learned 3×3×3 filters + ReLU, forming 128 activation maps.",
    "maxpool3d_block_1": "Spatial resolution halves (46→23 rows, 140→70 cols) but the temporal dimension and 128 channels remain.",
    "conv3d_block_2": "Feature depth grows from 128 to 256 channels; spatial resolution is unchanged.",
    "maxpool3d_block_2": "Spatial resolution halves again (23→11 rows, 70→35 cols).",
    "conv3d_block_3": "Feature depth becomes 75 channels with higher-level spatio-temporal patterns.",
    "maxpool3d_block_3": "Spatial map shrinks to 5×17; each timestep now holds a compact 75-channel visual summary.",
    "timedist_flatten": "Spatial map (5×17×75) is flattened per timestep into a single 6 375-length vector.",
    "bilstm_1": "Visual vectors are replaced by a 256-unit bidirectional hidden-state sequence summarising mouth-motion context.",
    "bilstm_2": "A second bidirectional LSTM re-models the 256-unit hidden states, yielding a higher-level temporal representation.",
    "softmax_output": "Hidden states are mapped through a Dense layer + softmax into 41 per-character probabilities per timestep.",
}

IMPORTANCE = {
    "input": "Lip reading starts from raw mouth-crop video; the fixed 75-frame length matches the GRID dataset protocol.",
    "conv3d_block_1": "The first spatio-temporal filters are the foundation — they detect the motions and edges that all later layers build on.",
    "maxpool3d_block_1": "Halving spatial size without touching time keeps enough temporal detail for alignment while cutting memory use.",
    "conv3d_block_2": "Mid-level features encode actual lip gestures, crucial to distinguishing similar words.",
    "maxpool3d_block_2": "Aggressive downsampling reduces parameters and adds robustness to small mouth-position shifts.",
    "conv3d_block_3": "The deepest visual features must be discriminative enough for the LSTM to decode words from.",
    "maxpool3d_block_3": "Leaves a compact spatial summary that the flatten layer can feed efficiently into the LSTM.",
    "timedist_flatten": "Bridges visual (CNN) and temporal (LSTM) modelling — the point where per-frame images become per-frame vectors.",
    "bilstm_1": "The core of LipNet: bidirectional reading of mouth movement is what lets the model exploit both past and future frames.",
    "bilstm_2": "Stacking a second BiLSTM lets the network reason about whole words and co-articulation, directly improving CTC decoding.",
    "softmax_output": "Produces the character probabilities that CTC collapse/blank decoding turns into the final predicted sentence.",
}


def fmt_shape(shape) -> str:
    if isinstance(shape, tf.TensorShape):
        shape = tuple(d if isinstance(d, int) else "?" for d in shape.as_list())
    return str(tuple(shape))


def write_metadata(stage: str, in_shapes, out_shapes, params: int) -> None:
    meta = {
        "layer_name": DISPLAY_NAMES[stage],
        "stage_folder": stage,
        "input_shape": [int(s) if isinstance(s, int) else None for s in in_shapes],
        "output_shape": [int(s) if isinstance(s, int) else None for s in out_shapes],
        "batch_dimension_included": False,
        "num_parameters": int(params),
        "purpose": PURPOSE[stage],
        "change_from_previous_layer": CHANGED[stage],
        "importance_in_lip_reading": IMPORTANCE[stage],
        "source": "Real recorded sample (dataset/hello/word_20260803_222741_905665)",
        "normalization": "z-score (mean 0, std 1) — same as app inference",
    }
    folder = OUT_ROOT / stage
    (folder / "metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def write_description(stage: str, in_shapes, out_shapes, params: int) -> None:
    lines = [
        f"Layer Name: {DISPLAY_NAMES[stage]}",
        f"Input Shape: {fmt_shape(in_shapes)}",
        f"Output Shape: {fmt_shape(out_shapes)}",
        f"Number of Parameters: {int(params):,}",
        "",
        f"Purpose of the Layer:",
        f"  {PURPOSE[stage]}",
        "",
        f"What changed compared to the previous layer:",
        f"  {CHANGED[stage]}",
        "",
        f"Why this layer is important in Lip Reading:",
        f"  {IMPORTANCE[stage]}",
        "",
    ]
    folder = OUT_ROOT / stage
    (folder / "description.txt").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# PDF summary
# ---------------------------------------------------------------------------
def generate_summary_pdf(layer_info: list[dict]) -> Path:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.lib import colors
    from reportlab.pdfgen import canvas
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak,
    )
    from reportlab.lib.enums import TA_CENTER

    pdf_path = OUT_ROOT / "summary.pdf"
    doc = SimpleDocTemplate(
        str(pdf_path), pagesize=A4,
        title="LipNet 3D Architecture — Visual Walkthrough",
        author="LipNet-AI",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleX", parent=styles["Title"], fontSize=22, alignment=TA_CENTER, spaceAfter=6
    )
    sub_style = ParagraphStyle(
        "SubX", parent=styles["Normal"], fontSize=11, alignment=TA_CENTER, textColor=colors.grey
    )
    h2 = ParagraphStyle(
        "H2X", parent=styles["Heading2"], fontSize=15, spaceBefore=8, spaceAfter=4,
        textColor=colors.HexColor("#0b5394"),
    )
    normal = styles["Normal"]
    meta_style = ParagraphStyle(
        "MetaX", parent=normal, fontSize=9.5, leading=13
    )

    story: list = []
    story.append(Paragraph("LipNet 3D Architecture — Visual Walkthrough", title_style))
    story.append(Paragraph(
        "Real intermediate outputs from one forward pass of the actual pretrained "
        "LipNet model on a real recorded sample (dataset/hello).", sub_style))
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph("Model: LipNet 3D — Input(75,46,140,1) → 3× Conv3D+MaxPool3D → "
                           "TimeDistributed Flatten → 2× BiLSTM → Dense(41, softmax)", sub_style))
    story.append(PageBreak())

    for i, info in enumerate(layer_info, start=1):
        story.append(Paragraph(f"{i}. {info['name']}", h2))

        table_data = [
            ["Input Shape", fmt_shape(info["input"])],
            ["Output Shape", fmt_shape(info["output"])],
            ["Parameters", f"{int(info['params']):,}"],
        ]
        t = Table(table_data, colWidths=[42 * mm, 130 * mm])
        t.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9.5),
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#e8f0fe")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(t)
        story.append(Spacer(1, 4 * mm))

        img_path = info["png"]
        if img_path and img_path.exists():
            from PIL import Image as PILImage
            try:
                w, h = PILImage.open(str(img_path)).size
                max_w = 170 * mm
                if w > max_w:
                    scale = max_w / w
                    w, h = max_w, h * scale
                h = min(h, 150 * mm)
                story.append(Image(str(img_path), width=w, height=h))
            except Exception:
                pass
        story.append(Spacer(1, 3 * mm))
        story.append(Paragraph(f"<b>Purpose:</b> {info['purpose']}", meta_style))
        story.append(Paragraph(f"<b>Change from previous:</b> {info['changed']}", meta_style))
        story.append(Paragraph(f"<b>Why it matters:</b> {info['importance']}", meta_style))
        story.append(Spacer(1, 4 * mm))
        if i < len(layer_info):
            story.append(PageBreak())

    doc.build(story)
    return pdf_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    import time
    t0 = time.time()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading real recorded sample ...")
    sample = load_real_sample(SAMPLE_DIR, SAMPLE_PREFIX)
    batch = sample[np.newaxis, ...]  # (1, 75, 46, 140, 1)
    print(f"      Sample tensor shape: {batch.shape}, dtype {batch.dtype}")
    print(f"      Frame range: [{sample.min():.3f}, {sample.max():.3f}]")

    print("[2/4] Loading actual pretrained LipNet checkpoint ...")
    model = load_model()
    print("      Model loaded. Summary:")
    model.summary()

    print("[3/4] One forward pass — capturing all layer outputs ...")
    # Single functional model that reuses the actual trained layers → one pass.
    multi_out = tf.keras.Model(
        inputs=model.inputs,
        outputs=[layer.output for layer in model.layers],
    )
    layer_outputs = multi_out.predict(batch, verbose=0)
    # predict returns a list when there are multiple outputs

    input_info = {
        "name": "Input",
        "input": (TARGET_FRAMES, TARGET_SIZE[0], TARGET_SIZE[1], 1),
        "output": (TARGET_FRAMES, TARGET_SIZE[0], TARGET_SIZE[1], 1),
        "params": 0,
        "purpose": PURPOSE["input"],
        "changed": CHANGED["input"],
        "importance": IMPORTANCE["input"],
        "png": None,
    }

    print("[4/4] Writing per-layer artifacts ...")

    # ── Input stage ────────────────────────────────────────────────
    in_folder = OUT_ROOT / "input"
    in_folder.mkdir(parents=True, exist_ok=True)
    vis_input(sample)
    input_info["png"] = in_folder / "layer_output.png"
    write_metadata("input", input_info["input"], input_info["output"], 0)
    write_description("input", input_info["input"], input_info["output"], 0)

    layer_info = [input_info]

    for idx, stage in enumerate(ORDER[1:], start=1):
        layer_ids = LAYER_INDICES[stage]
        # The output of the last layer in this block is the block's output
        out_tensor = layer_outputs[layer_ids[-1]]
        out_arr = np.asarray(out_tensor)

        # Input shape of this stage = output shape of the previous block
        prev_stage = ORDER[idx - 1]
        prev_ids = LAYER_INDICES[prev_stage]
        if prev_ids is None:
            in_shape = (TARGET_FRAMES, TARGET_SIZE[0], TARGET_SIZE[1], 1)
        else:
            in_shape = tuple(int(d) for d in np.asarray(layer_outputs[prev_ids[-1]]).shape[1:])

        out_shape = tuple(int(d) for d in out_arr.shape[1:])
        # Parameters = sum over the actual layers in this stage
        params = sum(model.layers[li].count_params() for li in layer_ids)

        folder = OUT_ROOT / stage
        folder.mkdir(parents=True, exist_ok=True)

        if "conv" in stage and "timedist" not in stage:
            png = vis_conv(out_arr, stage)
        elif "maxpool" in stage:
            png = vis_pool(out_arr, stage)
        elif stage == "timedist_flatten":
            png = vis_flatten(out_arr)
        elif "bilstm" in stage:
            png = vis_bilstm(out_arr, stage)
        elif stage == "softmax_output":
            png = vis_softmax(out_arr)
        else:
            png = folder / "layer_output.png"

        write_metadata(stage, in_shape, out_shape, params)
        write_description(stage, in_shape, out_shape, params)

        layer_info.append({
            "name": DISPLAY_NAMES[stage],
            "input": in_shape,
            "output": out_shape,
            "params": params,
            "purpose": PURPOSE[stage],
            "changed": CHANGED[stage],
            "importance": IMPORTANCE[stage],
            "png": png,
        })
        print(f"      [{idx:02d}/11] {DISPLAY_NAMES[stage]:<24} "
              f"{fmt_shape(in_shape):<24} -> {fmt_shape(out_shape):<24} "
              f"params {params:>10,}")

    print("Generating summary.pdf ...")
    pdf = generate_summary_pdf(layer_info)
    print(f"      Saved: {pdf}")

    total = model.count_params()
    print()
    print("=" * 72)
    print("  ARCHITECTURE VISUALIZATION COMPLETE")
    print("=" * 72)
    print(f"  Output directory: {OUT_ROOT}")
    print(f"  Total model parameters: {total:,}")
    print(f"  Real sample used: {SAMPLE_DIR} (prefix {SAMPLE_PREFIX})")
    print(f"  Elapsed: {time.time() - t0:.1f}s")
    print("=" * 72)
    print("  Layer folders:")
    for stage in ORDER:
        print(f"    {OUT_ROOT / stage}")
    print(f"    {OUT_ROOT / 'summary.pdf'}")
    print("=" * 72)


if __name__ == "__main__":
    main()