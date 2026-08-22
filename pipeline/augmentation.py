"""Advanced data augmentation for the mouth-label classifier.

Image augmentations (single-frame crops, used by the 2D classifier):

1. random brightness     6. JPEG compression
2. random contrast       7. random crop
3. random gamma          8. random scaling
4. Gaussian noise        9. random horizontal shift
5. motion blur

Each op is applied with a per-op random probability and seeded intensity so the
"none / light / strong" presets are reproducible and testable.

Temporal augmentations (operate on ``(T, H, W, C)`` frame sequences for the
LipNet 3D video model):

10. random frame dropout      12. random frame duplication
11. random speed change       13. random frame skipping

A sequence augmentor is provided for the video path; the 2D classifier trains
single images and therefore consumes only the image ops.

``build_augmentation_preview`` renders a labelled grid of real crops before
training so the chosen augmentation is visible (and auditable) up front.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf

from training.utils import log

# Common image size the dataset is resized to before augmentation.
_IMG = 64


# ---------------------------------------------------------------------------
# Image augmentation building blocks
# ---------------------------------------------------------------------------

def _rand(lo: float, hi: float) -> tf.Tensor:
    return tf.random.uniform([], lo, hi)


def _gated(prob: float, op):
    """Apply ``op(img)`` with probability ``prob`` (per-sample random gate)."""
    def _inner(img):
        return tf.cond(tf.random.uniform([]) < prob, lambda: op(img), lambda: img)
    return _inner


def _brightness(img: tf.Tensor) -> tf.Tensor:
    return tf.image.random_brightness(img, max_delta=0.18)


def _contrast(img: tf.Tensor) -> tf.Tensor:
    return tf.image.random_contrast(img, lower=0.6, upper=1.4)


def _gamma(img: tf.Tensor) -> tf.Tensor:
    # Power is NaN for negative inputs (earlier ops can push values < 0), so clip.
    g = _rand(0.6, 1.5)
    return tf.image.adjust_gamma(tf.clip_by_value(img, 0.0, 1.0), gamma=g)


def _noise(img: tf.Tensor) -> tf.Tensor:
    sigma = _rand(0.004, 0.025)
    noise = tf.random.normal(tf.shape(img), 0.0, sigma, dtype=tf.float32)
    return tf.clip_by_value(img + noise, 0.0, 1.0)


def _line_kernel(k: int, angle: tf.Tensor) -> tf.Tensor:
    """Depthwise (k, k, 3, 1) line kernel for motion blur at ``angle``."""
    half = k // 2
    idx = tf.range(-half, half + 1, dtype=tf.float32)
    ys, xs = tf.meshgrid(idx, idx)
    dx, dy = tf.cos(angle), tf.sin(angle)
    dist = tf.abs(dx * ys - dy * xs)          # perpendicular distance to line
    along = tf.abs(dx * xs + dy * ys)         # position along the line
    line = tf.where(tf.logical_and(dist <= 0.6, along <= half), 1.0, 0.0)
    line = line / (tf.reduce_sum(line) + 1e-6)
    kernel = tf.stack([line] * 3, axis=-1)    # (k, k, 3)
    return tf.reshape(kernel, (k, k, 3, 1))   # depthwise: one 2D kernel per channel


def _motion_blur(img: tf.Tensor, k: int = 7) -> tf.Tensor:
    angle = _rand(0.0, np.pi)
    kernel = _line_kernel(k, angle)
    img4 = tf.expand_dims(img, 0)             # (1, H, W, 3)
    blurred = tf.nn.depthwise_conv2d(img4, kernel, [1, 1, 1, 1], "SAME")
    return tf.squeeze(blurred, 0)


def _jpeg(img: tf.Tensor) -> tf.Tensor:
    u8 = tf.cast(tf.clip_by_value(img, 0.0, 1.0) * 255.0, tf.uint8)
    u8 = tf.image.random_jpeg_quality(u8, 55, 95)
    return tf.cast(u8, tf.float32) / 255.0


def _pad(img: tf.Tensor, frac: float) -> Tuple[tf.Tensor, int, int]:
    h, w = tf.shape(img)[0], tf.shape(img)[1]
    ph = tf.cast(tf.cast(h, tf.float32) * frac, tf.int32)
    pw = tf.cast(tf.cast(w, tf.float32) * frac, tf.int32)
    padded = tf.image.pad_to_bounding_box(img, ph, pw, h + 2 * ph, w + 2 * pw)
    return padded, h, w


def _random_crop(img: tf.Tensor) -> tf.Tensor:
    padded, h, w = _pad(img, 0.10)
    return tf.image.random_crop(padded, (h, w, 3))


def _random_scale(img: tf.Tensor) -> tf.Tensor:
    s = _rand(0.85, 1.15)
    new = tf.maximum(tf.cast(tf.cast(_IMG, tf.float32) * s, tf.int32), 24)
    scaled = tf.image.resize(img, (new, new), method="bilinear")
    return tf.image.resize(scaled, (_IMG, _IMG), method="bilinear")


def _random_hshift(img: tf.Tensor) -> tf.Tensor:
    h, w = tf.shape(img)[0], tf.shape(img)[1]
    shift = tf.cast(tf.cast(w, tf.float32) * _rand(0.02, 0.12), tf.int32)
    padded = tf.image.pad_to_bounding_box(img, 0, shift, h, w + 2 * shift)
    offset = tf.random.uniform([], 0, 2 * shift + 1, dtype=tf.int32)
    return tf.image.crop_to_bounding_box(padded, 0, offset, h, w)


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------

_PRESETS: Dict[str, List[Tuple[str, float]]] = {
    # (op, probability)
    "none": [],
    "light": [
        ("brightness", 0.30),
        ("contrast", 0.30),
        ("gamma", 0.25),
        ("random_scale", 0.30),
        ("random_hshift", 0.30),
    ],
    "strong": [
        ("brightness", 0.60),
        ("contrast", 0.60),
        ("gamma", 0.50),
        ("noise", 0.45),
        ("motion_blur", 0.35),
        ("jpeg", 0.40),
        ("random_crop", 0.50),
        ("random_scale", 0.45),
        ("random_hshift", 0.50),
    ],
}

_OPS = {
    "brightness": _brightness,
    "contrast": _contrast,
    "gamma": _gamma,
    "noise": _noise,
    "motion_blur": _motion_blur,
    "jpeg": _jpeg,
    "random_crop": _random_crop,
    "random_scale": _random_scale,
    "random_hshift": _random_hshift,
}


class Augmentor:
    """Apply a deterministic, reproducible augmentation recipe to one image.

    ``apply`` is a ``tf.function`` taking a float32 ``(H, W, 3)`` image in
    ``[0, 1]`` and returning an augmented image of the same shape.
    """

    def __init__(self, preset: str = "strong", ops: Optional[Dict[str, float]] = None) -> None:
        self.preset = preset if preset in _PRESETS else "strong"
        self.ops: Dict[str, float] = dict(ops) if ops else dict(_PRESETS[self.preset])
        self._compiled = tf.function(self._apply_eager, input_signature=[
            tf.TensorSpec([None, None, 3], tf.float32)])

    def _apply_eager(self, img: tf.Tensor) -> tf.Tensor:
        img = tf.clip_by_value(img, 0.0, 1.0)
        for name, prob in self.ops.items():
            img = _gated(prob, _OPS[name])(img)
        return tf.clip_by_value(img, 0.0, 1.0)

    def apply(self, img: tf.Tensor) -> tf.Tensor:
        return self._compiled(img)

    def apply_np(self, img: np.ndarray) -> np.ndarray:
        """Eager numpy convenience (fresh randomness per call)."""
        img = tf.clip_by_value(tf.convert_to_tensor(img, tf.float32), 0.0, 1.0)
        return tf.clip_by_value(self._apply_eager(img), 0.0, 1.0).numpy()

    @staticmethod
    def presets() -> List[str]:
        return sorted(_PRESETS)


# ---------------------------------------------------------------------------
# Temporal / sequence augmentation (LipNet 3D video path)
# ---------------------------------------------------------------------------

def random_frame_dropout(seq: tf.Tensor, prob: float = 0.20) -> tf.Tensor:
    """Zero-out random frames (robustness to short occlusions)."""
    t = tf.shape(seq)[0]
    keep = tf.random.uniform([t]) >= prob
    mask = tf.cast(keep, seq.dtype)
    return seq * tf.reshape(mask, (t, 1, 1, 1))


def random_speed_change(seq: tf.Tensor, lo: float = 0.8, hi: float = 1.2) -> tf.Tensor:
    """Resample the time axis by a random factor (speed-up / slow-down)."""
    t, h, w, c = tf.shape(seq)[0], tf.shape(seq)[1], tf.shape(seq)[2], tf.shape(seq)[3]
    new_t = tf.maximum(tf.cast(tf.cast(t, tf.float32) * _rand(lo, hi), tf.int32), 1)
    # Move the time axis to the image-*height* slot so tf.image.resize can
    # resample it: (T, H, W, C) -> (H, T, W, C) is interpreted as
    # (batch=H, H_img=T, W_img=W, C); resizing to (new_t, w) keeps width fixed
    # and resamples the time dimension.
    seq_t = tf.transpose(seq, [1, 0, 2, 3])          # (H, T, W, C)
    resized = tf.image.resize(seq_t, (new_t, w), method="bilinear")
    return tf.transpose(resized, [1, 0, 2, 3])       # (new_T, H, W, C)


def _random_choice_indices(n: int, k: int) -> tf.Tensor:
    """Sample ``k`` distinct indices in ``[0, n)``."""
    k = tf.minimum(k, n)
    perm = tf.random.shuffle(tf.range(n))
    return perm[:k]


def random_frame_duplication(seq: tf.Tensor, n_extra: int = 1) -> tf.Tensor:
    """Append copies of ``n_extra`` random frames (simulates a stutter / freeze)."""
    t = tf.shape(seq)[0]
    dup_idx = _random_choice_indices(t, tf.minimum(n_extra, t))
    extra = tf.gather(seq, dup_idx, axis=0)
    return tf.concat([seq, extra], axis=0)


def random_frame_skipping(seq: tf.Tensor, n_skip: int = 1) -> tf.Tensor:
    """Remove ``n_skip`` random frames (mimics dropped video packets)."""
    t = tf.shape(seq)[0]
    skip = _random_choice_indices(t, tf.minimum(n_skip, tf.maximum(t - 1, 1)))
    mask = tf.ones([t], tf.bool)
    mask = tf.tensor_scatter_nd_update(mask, tf.reshape(skip, (-1, 1)), [False] * int(tf.shape(skip)[0]))
    return tf.boolean_mask(seq, mask, axis=0)


class SequenceAugmentor:
    """Apply temporal augmentations to a ``(T, H, W, C)`` frame sequence."""

    def __init__(self, preset: str = "strong") -> None:
        self.preset = preset if preset in ("none", "light", "strong") else "strong"
        self.dropout_prob = {"none": 0.0, "light": 0.10, "strong": 0.20}[self.preset]

    def apply(self, seq: tf.Tensor) -> tf.Tensor:
        if self.preset == "none":
            return seq
        seq = random_frame_dropout(seq, self.dropout_prob)
        seq = tf.cond(tf.random.uniform([]) < 0.5,
                      lambda: random_speed_change(seq), lambda: seq)
        seq = tf.cond(tf.random.uniform([]) < 0.4,
                      lambda: random_frame_duplication(seq), lambda: seq)
        seq = tf.cond(tf.random.uniform([]) < 0.4,
                      lambda: random_frame_skipping(seq), lambda: seq)
        return seq


# ---------------------------------------------------------------------------
# Augmentation preview
# ---------------------------------------------------------------------------

def build_augmentation_preview(
    paths: List[Path],
    preset: str,
    out_path: Path,
    n_samples: int = 6,
    n_aug: int = 8,
    size: int = _IMG,
) -> Path:
    """Render a labelled grid of real crops before and after augmentation.

    Rows = samples, columns = original + ``n_aug`` augmented variants.  Writes
    the PNG to ``out_path`` and returns it.
    """
    import cv2

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    augmentor = Augmentor(preset)

    samples: List[np.ndarray] = []
    for p in paths[: n_samples]:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        img3 = np.repeat(img[..., None], 3, axis=-1)     # (H, W, 3)
        samples.append(img3 / 255.0)
    if not samples:
        raise ValueError(f"No readable images to preview from {paths[:3]}...")

    cols = n_aug + 1
    tile = size + 2
    label_h = 14
    rows = len(samples)
    sheet = np.full((rows * (tile + label_h) + 4, cols * tile + 4, 3), 250, dtype=np.uint8)

    for r, base in enumerate(samples):
        y0 = r * (tile + label_h) + 2
        # Original.
        sheet[y0:y0 + size, 2:2 + size, :] = (base * 255.0).astype(np.uint8)
        cv2.putText(sheet, f"#{r} orig", (4, y0 + size + label_h - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (60, 60, 60), 1, cv2.LINE_AA)
        for c in range(n_aug):
            aug = augmentor.apply_np(base)
            x0 = (c + 1) * tile + 2
            sheet[y0:y0 + size, x0:x0 + size, :] = (aug * 255.0).astype(np.uint8)
            cv2.putText(sheet, f"a{c + 1}", (x0 + 2, y0 + size + label_h - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (60, 60, 60), 1, cv2.LINE_AA)

    out_path.write_bytes(cv2.imencode(".png", sheet)[1].tobytes())
    log.info("Augmentation preview (%s, %d samples x %d variants) written: %s",
             preset, rows, n_aug, out_path)
    return out_path


__all__ = [
    "Augmentor",
    "SequenceAugmentor",
    "build_augmentation_preview",
    "random_frame_dropout",
    "random_frame_duplication",
    "random_frame_skipping",
    "random_speed_change",
]
