"""Small-label mouth classifier helpers used by the webcam showcase.

This is intentionally separate from LipNet: LipNet decodes a 75-frame sentence,
whereas this model learns the labels collected in ``dataset/<label>`` (letters or
short words) from frame sequences using a 3D CNN.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import tensorflow as tf


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "mouth_label_classifier.keras"
LABELS_PATH = ROOT / "models" / "mouth_label_labels.json"

# 3D CNN input constants (must match training/custom_trainer.py)
SEQ_LEN: int = 32
IMG_H: int = 46
IMG_W: int = 140
IMG_C: int = 1


def preprocess_sequence(crops: List[np.ndarray], seq_len: int = SEQ_LEN) -> np.ndarray:
    """Convert a list of mouth crops into the 3D CNN's sequence input.

    Each crop is resized to (IMG_H, IMG_W), converted to grayscale, normalised
    to [0, 1], and stacked into a ``(seq_len, IMG_H, IMG_W, IMG_C)`` tensor.
    Shorter sequences are zero-padded at the end; longer ones are truncated
    to the most recent ``seq_len`` frames.
    """
    frames: list[np.ndarray] = []
    for crop in crops:
        if crop is None or crop.size == 0:
            continue
        gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if gray.shape != (IMG_H, IMG_W):
            gray = cv2.resize(gray, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
        frames.append(gray.astype(np.float32) / 255.0)

    if not frames:
        return np.zeros((seq_len, IMG_H, IMG_W, IMG_C), dtype=np.float32)

    if len(frames) > seq_len:
        frames = frames[-seq_len:]

    if len(frames) < seq_len:
        pad = np.zeros((seq_len - len(frames), IMG_H, IMG_W, IMG_C), dtype=np.float32)
        frames_arr = np.array(frames, dtype=np.float32)[..., np.newaxis]
        frames_arr = np.concatenate([frames_arr, pad], axis=0)
    else:
        frames_arr = np.array(frames, dtype=np.float32)[..., np.newaxis]

    return frames_arr


def preprocess_crop(crop: np.ndarray) -> np.ndarray:
    """Convert a grayscale/BGR mouth crop to the classifier's 64px RGB input.

    .. deprecated::
        Kept for backward compatibility with older code paths. New code should
        use :func:`preprocess_sequence` for the 3D CNN.
    """
    if crop.ndim == 2:
        crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB)
    else:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    crop = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
    return crop.astype("float32") / 255.0


def load_custom_classifier() -> tuple[Optional[tf.keras.Model], list[str]]:
    """Load the optional locally-trained 3D CNN classifier and its ordered labels."""
    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        return None, []
    return tf.keras.models.load_model(MODEL_PATH), json.loads(LABELS_PATH.read_text(encoding="utf-8"))


def classify_sequence(
    model: tf.keras.Model,
    labels: list[str],
    crops: List[np.ndarray],
) -> tuple[str, float, list[tuple[str, float]]]:
    """Classify a sequence of mouth crops with the 3D CNN.

    Returns ``(top_label, top_confidence, top_5)``.
    """
    sequence = preprocess_sequence(crops)
    probabilities = model.predict(np.expand_dims(sequence, 0), verbose=0)[0]
    indices = np.argsort(probabilities)[::-1][: min(5, len(labels))]
    top = [(labels[int(i)], float(probabilities[int(i)])) for i in indices]
    return top[0][0], top[0][1], top


def classify_crop(model: tf.keras.Model, labels: list[str], crop: np.ndarray) -> tuple[str, float, list[tuple[str, float]]]:
    """Classify a single mouth crop (backward-compatible wrapper).

    Wraps :func:`classify_sequence` with a single-frame list so existing callers
    that pass one crop still work.
    """
    return classify_sequence(model, labels, [crop])
