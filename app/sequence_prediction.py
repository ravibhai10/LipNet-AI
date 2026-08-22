"""True sequence inference for live prediction (Phase 3).

Replaces the old per-frame CNN averaging (``probs.mean(axis=0)`` over 75
independent frame predictions) with a single forward pass of the trained
sequence model over the whole clip:

    75 frames
      -> stack real grayscale crops (no interpolation, no fabricated frames)
      -> right-pad to ``max_len`` with the PAD_VALUE sentinel the model was
         trained on (-1.0) — the BiLSTM's masking ignores those steps
      -> one ``model.predict`` on ``(1, T, 46, 140, 1)``
      -> softmax label + confidence

Only real frames are used.  A clip shorter than ``max_len`` is padded (never
resampled); a clip longer than ``max_len`` keeps the most recent contiguous
frames.  If every frame is padding the model returns low confidence, which the
stabiliser turns into "Processing…" instead of a wrong guess.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
SEQUENCE_MODEL_PATH = ROOT / "models" / "sequence_best_norm.keras"
SEQUENCE_LABELS_PATH = ROOT / "models" / "sequence_labels.json"

MAX_LEN: int = 75
IMG_H: int = 46
IMG_W: int = 140
PAD_VALUE: float = -1.0


def _pad_mask_from_input(inp: tf.Tensor) -> tf.Tensor:
    """The ``pad_mask`` Lambda the sequence model was trained with.

    The saved model archives this function *by name only* (with
    ``module='builtins'`` in the config), so Keras cannot resolve it by itself
    on load. We re-register it under the exact name it was saved with so
    ``load_model`` can rebuild the Lambda layer. ``PAD_VALUE`` matches the
    value ``sequence_input_from_frames`` pads missing frames with.
    """
    return tf.cast(tf.reduce_all(inp == PAD_VALUE, axis=(2, 3, 4)), tf.float32)


def load_sequence_classifier() -> Tuple[Optional[tf.keras.Model], List[str]]:
    """Load the trained sequence classifier + its ordered labels.

    The checkpoint contains two ``Lambda`` layers (``pad_mask`` and
    ``masked_features``) whose functions are not Keras-registered. Loading them
    requires ``safe_mode=False`` to rebuild the inline ``masked_features``
    lambda from marshalled bytecode, plus a ``custom_objects`` entry so the
    named ``_pad_mask_from_input`` function resolves. Without either, Keras 3
    raises a deserialization ``TypeError`` and live prediction silently fails.
    """
    if not SEQUENCE_MODEL_PATH.exists() or not SEQUENCE_LABELS_PATH.exists():
        return None, []
    model = tf.keras.models.load_model(
        str(SEQUENCE_MODEL_PATH),
        safe_mode=False,
        custom_objects={"_pad_mask_from_input": _pad_mask_from_input},
    )
    labels = json.loads(SEQUENCE_LABELS_PATH.read_text(encoding="utf-8"))
    return model, labels


def sequence_input_from_frames(
    frames: Sequence[np.ndarray],
    max_len: int = MAX_LEN,
) -> np.ndarray:
    """Build ``(1, max_len, 46, 140, 1)`` float input from raw mouth crops.

    Real frames are normalized to [0, 1]; missing frames are right-padded with
    ``PAD_VALUE``.  No interpolation, no fabricated frames, no sub-sampling.
    """
    clip = [f for f in frames]
    # Keep the most recent contiguous frames if the buffer is over-long.
    if len(clip) > max_len:
        clip = clip[-max_len:]

    out = np.full((max_len, IMG_H, IMG_W, 1), PAD_VALUE, dtype=np.float32)
    for k, frame in enumerate(clip):
        if frame is None:
            continue
        gray = frame
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        if gray.shape != (IMG_H, IMG_W):
            gray = cv2.resize(gray, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
        out[k] = gray[..., None].astype(np.float32) / 255.0
    return out[None, ...]  # (1, T, H, W, 1)


def predict_sequence(
    model: tf.keras.Model,
    frames: Sequence[np.ndarray],
    labels: List[str],
    max_len: int = MAX_LEN,
) -> Tuple[str, float, List[Tuple[str, float]]]:
    """One forward pass over the whole clip -> (label, confidence, top-5)."""
    x = sequence_input_from_frames(frames, max_len=max_len)
    probs = model.predict(x, verbose=0)[0]  # (num_classes,)
    order = np.argsort(probs)[::-1]
    top = [(labels[int(i)], float(probs[int(i)])) for i in order[:5]]
    return top[0][0], float(probs[order[0]]), top


__all__ = [
    "load_sequence_classifier",
    "sequence_input_from_frames",
    "predict_sequence",
    "SEQUENCE_MODEL_PATH",
    "SEQUENCE_LABELS_PATH",
]
