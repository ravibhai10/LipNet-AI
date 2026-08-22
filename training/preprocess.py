"""Video preprocessing and data augmentation for the LipNet training pipeline.

Provides a clean functional API for:
- Loading 75-frame video sequences from disk.
- Loading GRID alignment files (character-level transcripts).
- Grayscale conversion, resize to (46, 140), and normalisation to [0, 1].
- Character encoding using the same vocabulary as app/utils.py.
- On-device augmentation (brightness, contrast) applied per-frame.
- Tensor shape verification through the pipeline.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple, List

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.image import random_brightness, random_contrast

from training.config import AugmentationConfig, VideoConfig, VOCAB
from training.utils import TensorShapeVerifier, log

# ---------------------------------------------------------------------------
# Vocabulary (must match app/utils.py exactly)
# ---------------------------------------------------------------------------
char_to_num = tf.keras.layers.StringLookup(
    vocabulary=list(VOCAB), oov_token=""
)
num_to_char = tf.keras.layers.StringLookup(
    vocabulary=char_to_num.get_vocabulary(), oov_token="", invert=True
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_TARGET_SIZE = (46, 140)  # (height, width) — matching original LipNet


# ---------------------------------------------------------------------------
# Video loading
# ---------------------------------------------------------------------------

def load_video_frames(
    video_dir: Path,
    target_frames: int = 75,
    target_size: Tuple[int, int] = _TARGET_SIZE,
) -> Optional[tf.Tensor]:
    """Load and preprocess a sequence of video frames from a directory.

    Expects JPEG/PNG frames named numerically (e.g. 0.jpg, 1.jpg, ...).
    If fewer frames than ``target_frames`` exist, the video is uniformly
    subsampled. If more exist, frames are uniformly sampled to exactly
    ``target_frames``.

    Parameters
    ----------
    video_dir : Path
        Directory containing frame images.
    target_frames : int
        Number of frames to return (default 75).
    target_size : Tuple[int, int]
        (height, width) to resize each frame to.

    Returns
    -------
    tf.Tensor or None
        Float32 tensor of shape (target_frames, H, W, 1) with values in [0, 1],
        or ``None`` if loading fails.
    """
    if not video_dir.exists() or not video_dir.is_dir():
        return None

    # Collect frame files (sorted numerically)
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    frame_files = sorted(
        f for f in video_dir.iterdir()
        if f.is_file() and f.suffix.lower() in extensions
    )

    if len(frame_files) < 2:
        return None

    # Uniformly sample to exactly target_frames
    indices = np.linspace(0, len(frame_files) - 1, target_frames, dtype=int)
    selected = [frame_files[i] for i in indices]

    frames = []
    for fpath in selected:
        img = cv2.imread(str(fpath), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        img = cv2.resize(img, (target_size[1], target_size[0]), interpolation=cv2.INTER_AREA)
        frames.append(img)

    if len(frames) != target_frames:
        return None

    # Stack and normalise: (T, H, W) -> (T, H, W, 1) float32 [0, 1]
    video = np.stack(frames, axis=0)  # (T, H, W)
    video = video.astype(np.float32) / 255.0
    video = video[..., np.newaxis]  # (T, H, W, 1)
    return tf.constant(video)


def load_video_from_file(
    video_path: Path,
    target_frames: int = 75,
    target_size: Tuple[int, int] = _TARGET_SIZE,
) -> Optional[tf.Tensor]:
    """Load and preprocess a video from a file (mpg, avi, mp4, etc.).

    Extracts all frames, then uniformly samples to ``target_frames``.
    """
    if not video_path.exists() or not video_path.is_file():
        return None

    cap = cv2.VideoCapture(str(video_path))
    all_frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (target_size[1], target_size[0]), interpolation=cv2.INTER_AREA)
            all_frames.append(resized)
    finally:
        cap.release()

    if len(all_frames) < 2:
        return None

    indices = np.linspace(0, len(all_frames) - 1, target_frames, dtype=int)
    selected = [all_frames[i] for i in indices]

    video = np.stack(selected, axis=0).astype(np.float32) / 255.0
    video = video[..., np.newaxis]
    return tf.constant(video)


# ---------------------------------------------------------------------------
# Alignment loading
# ---------------------------------------------------------------------------

def load_alignment(alignment_path: Path) -> Optional[tf.Tensor]:
    """Load a GRID alignment file and convert to character token indices.

    Format (one word per line):
        START END token
        0 23750 sil
        23750 35875 bin

    Returns
    -------
    tf.Tensor or None
        1-D int64 tensor of character indices (skipping 'sil' and 'sp'),
        or ``None`` on error.
    """
    if not alignment_path.exists():
        return None

    try:
        lines = alignment_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return None

    tokens: List[str] = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 3 and parts[2] not in ("sil", "sp", ""):
            tokens.extend([" ", parts[2]])

    if not tokens:
        return None

    characters = tf.reshape(tf.strings.unicode_split(tokens, input_encoding="UTF-8"), (-1,))
    encoded = char_to_num(characters)
    # Remove the first token (leading space maps to OOV/0)
    if tf.shape(encoded)[0] > 1:
        encoded = encoded[1:]
    return encoded


# ---------------------------------------------------------------------------
# Alignment loading from text
# ---------------------------------------------------------------------------

def load_text_label(text: str) -> Optional[tf.Tensor]:
    """Convert a plain-text transcript to character token indices.

    Used when labels are stored as plain text instead of .align files.
    """
    if not text or not text.strip():
        return None

    text = text.strip().lower()
    characters = tf.strings.unicode_split(list(text), input_encoding="UTF-8")
    encoded = char_to_num(tf.constant(characters))
    return encoded


# ---------------------------------------------------------------------------
# Preprocessing pipeline (pure TensorFlow ops for tf.data)
# ---------------------------------------------------------------------------

def _tf_load_video_and_alignment(
    video_path: tf.Tensor,
    alignment_path: tf.Tensor,
    target_frames: int,
    target_size: Tuple[int, int],
    verifier: Optional[TensorShapeVerifier] = None,
) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
    """TensorFlow graph-compatible video loading and preprocessing.

    Parameters
    ----------
    video_path : tf.Tensor
        Scalar string tensor — path to video directory or file.
    alignment_path : tf.Tensor
        Scalar string tensor — path to alignment file.
    target_frames : int
        Number of frames.
    target_size : Tuple[int, int]
        (H, W) after resize.
    verifier : TensorShapeVerifier, optional

    Returns
    -------
    Tuple of (video, label, input_length, label_length) tensors.
    """
    # Load video
    raw_video_path = tf.py_function(
        _load_video_from_tensor, [video_path, target_frames, target_size], tf.float32
    )
    raw_video_path.set_shape([target_frames, target_size[0], target_size[1], 1])

    # Load alignment
    raw_label = tf.py_function(
        _load_alignment_from_tensor, [alignment_path], tf.int64
    )
    raw_label.set_shape([None])

    label_length = tf.shape(raw_label)[0]
    input_length = tf.constant(target_frames, dtype=tf.int64)

    if verifier is not None:
        verifier.record("video_load", raw_video_path)
        verifier.record("alignment_load", raw_label)

    return raw_video_path, raw_label, input_length, label_length


def _load_video_from_tensor(
    path: tf.Tensor, target_frames: int, target_size: Tuple[int, int]
) -> tf.Tensor:
    """Python function to load video from a tf.py_function call."""
    raw = path.numpy().decode("utf-8")
    p = Path(raw)

    if p.is_dir():
        video = load_video_frames(p, target_frames, target_size)
    elif p.is_file():
        video = load_video_from_file(p, target_frames, target_size)
    else:
        video = tf.zeros([target_frames, target_size[0], target_size[1], 1], dtype=tf.float32)

    if video is None:
        video = tf.zeros([target_frames, target_size[0], target_size[1], 1], dtype=tf.float32)
    return video


def _load_alignment_from_tensor(path: tf.Tensor) -> tf.Tensor:
    """Python function to load alignment from a tf.py_function call."""
    raw = path.numpy().decode("utf-8")
    result = load_alignment(Path(raw))
    if result is None:
        return tf.constant([0], dtype=tf.int64)
    return result


# ---------------------------------------------------------------------------
# Data augmentation (training only, per-frame)
# ---------------------------------------------------------------------------

def augment_video(
    video: tf.Tensor,
    label: tf.Tensor,
    input_length: tf.Tensor,
    label_length: tf.Tensor,
    config: AugmentationConfig,
) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
    """Apply on-device augmentation to a single training video.

    Augmentations are applied per-frame to preserve temporal structure.

    Parameters
    ----------
    video : tf.Tensor
        Float32 tensor of shape (T, H, W, 1) with values in [0, 1].
    label : tf.Tensor
        1-D int64 character indices.
    input_length : tf.Tensor
        Scalar int64 — number of timesteps.
    label_length : tf.Tensor
        Scalar int64 — label sequence length.
    config : AugmentationConfig

    Returns
    -------
    Tuple of (augmented_video, label, input_length, label_length).
    """
    # Random brightness (per-frame)
    video = random_brightness(video, max_delta=config.random_brightness_max_delta)

    # Random contrast (per-frame)
    video = random_contrast(
        video,
        lower=config.random_contrast_lower,
        upper=config.random_contrast_upper,
    )

    # Clamp to [0, 1]
    video = tf.clip_by_value(video, 0.0, 1.0)

    return video, label, input_length, label_length


def augment_video_np(
    video: np.ndarray,
    config: AugmentationConfig,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """NumPy-based augmentation (used outside tf.data for verification)."""
    if rng is None:
        rng = np.random.default_rng()

    T, H, W, C = video.shape
    result = video.copy()

    for t in range(T):
        frame = result[t].astype(np.float32)

        # Brightness
        delta = rng.uniform(-config.random_brightness_max_delta,
                            config.random_brightness_max_delta)
        frame = np.clip(frame + delta, 0.0, 1.0)

        # Contrast
        factor = rng.uniform(config.random_contrast_lower, config.random_contrast_upper)
        mean = frame.mean()
        frame = np.clip((frame - mean) * factor + mean, 0.0, 1.0)

        result[t] = frame

    return result


# ---------------------------------------------------------------------------
# Public pipeline builders
# ---------------------------------------------------------------------------

def create_video_preprocess_fn(
    target_frames: int,
    target_size: Tuple[int, int],
    augment: bool = False,
    augment_config: Optional[AugmentationConfig] = None,
    verifier: Optional[TensorShapeVerifier] = None,
):
    """Return a ``map``-compatible preprocessing function for video data.

    Parameters
    ----------
    target_frames : int
        Number of frames per sample.
    target_size : Tuple[int, int]
        (H, W) target frame size.
    augment : bool
        If ``True``, apply data augmentation.
    augment_config : AugmentationConfig, optional
        Required when ``augment=True``.
    verifier : TensorShapeVerifier, optional

    Returns
    -------
    Callable
        ``(video_path, alignment_path) -> (video, label, input_length, label_length)``
    """

    def preprocess_fn(
        video_path: tf.Tensor, alignment_path: tf.Tensor
    ) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
        video, label, input_length, label_length = _tf_load_video_and_alignment(
            video_path, alignment_path, target_frames, target_size, verifier
        )
        if augment:
            if augment_config is None:
                raise ValueError("augment_config required when augment=True")
            video, label, input_length, label_length = augment_video(
                video, label, input_length, label_length, augment_config
            )
        return video, label, input_length, label_length

    return preprocess_fn
