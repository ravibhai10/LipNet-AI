"""Small-label mouth classifier helpers used by the webcam showcase.

This is intentionally separate from LipNet: LipNet decodes a 75-frame sentence,
whereas this model learns the labels collected in ``dataset/<label>`` (letters or
short words) from individual mouth crops.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import tensorflow as tf


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "mouth_label_classifier.keras"
LABELS_PATH = ROOT / "models" / "mouth_label_labels.json"


def preprocess_crop(crop: np.ndarray) -> np.ndarray:
    """Convert a grayscale/BGR mouth crop to the classifier's 64px RGB input."""
    if crop.ndim == 2:
        crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB)
    else:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    crop = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
    return crop.astype("float32") / 255.0


def load_custom_classifier() -> tuple[Optional[tf.keras.Model], list[str]]:
    """Load the optional locally-trained classifier and its ordered labels."""
    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        return None, []
    return tf.keras.models.load_model(MODEL_PATH), json.loads(LABELS_PATH.read_text(encoding="utf-8"))


def classify_crop(model: tf.keras.Model, labels: list[str], crop: np.ndarray) -> tuple[str, float, list[tuple[str, float]]]:
    """Return the top class and three most likely user-collected labels."""
    probabilities = model.predict(np.expand_dims(preprocess_crop(crop), 0), verbose=0)[0]
    indices = np.argsort(probabilities)[::-1][: min(3, len(labels))]
    top = [(labels[int(i)], float(probabilities[int(i)])) for i in indices]
    return top[0][0], top[0][1], top
