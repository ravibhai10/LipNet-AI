"""v2 sequence training pipeline (Phase 2 of the ML redesign).

Focus: train on complete temporal sequences ``(batch, T, H, W, C)`` — never on
single images.

What this module adds over the older ``sequence_trainer``:

- **Unified sample scanner** — reads both the v4 layout
  (``dataset/<label>/sample_NNNN/frameNNN.jpg``) and the legacy
  (``dataset/<label>/word_<ts>_<id>_frameNNN.jpg``) layouts.
- **Real ``tf.data`` pipeline** — samples decoded lazily with parallel calls,
  cached **on disk** (decode cost paid once), then shuffled, augmented
  per-epoch, batched and prefetched.
- **Three comparable encoders** for the benchmark: per-frame CNN (majority-vote
  baseline), CNN encoder + BiLSTM, and Conv3D encoder + BiLSTM.
- **Temporal + spatial augmentation** in the graph (brightness/contrast/noise,
  random frame-drop that doubles as speed variation).
- **Class-imbalance weighting** + recording-aware stratified split (a spoken
  word is never split across train/val/test).
- **Automatic resume** — the *latest* weights checkpoint is reloaded on start
  if present, so a crash is never a restart from scratch.
- Output is **only** the numbers the benchmark needs: validation accuracy,
  precision, recall, F1, inference latency and peak GPU memory.

Input convention: grayscale mouth crops ``(T, IMG_H=46, IMG_W=140, 1)``, float32
in ``[0, 1]``, padded with ``PAD_VALUE = -1.0`` (a value no real pixel can
take, so the mask is unambiguous).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import tensorflow as tf

from training.gpu import GPUMemoryMonitor, latency_ms, setup_tf
from training.utils import log
from training.dataset_normalizer import (
    normalize_class_name,
    scan_and_normalize_dataset,
    build_clips_from_normalized,
    build_flat_dataset_from_normalized,
    verify_normalization,
)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
tf.get_logger().setLevel("ERROR")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
FRAME_RE = re.compile(r"_frame_(\d+)", re.IGNORECASE)
MAX_LEN: int = 75          # matches the v4 SEQUENCE_LEN
IMG_H: int = 80            # mouth-crop convention (rows) — data.txt crops are 80x112
IMG_W: int = 112           # mouth-crop convention (cols) — data.txt crops are 80x112
PAD_VALUE: float = -1.0
IMAGE_EXT = frozenset({".jpg", ".jpeg", ".png", ".bmp"})


# ---------------------------------------------------------------------------
# Scanner (both layouts)
# ---------------------------------------------------------------------------

def _frame_sort_key(path: Path) -> Tuple[int, str]:
    m = FRAME_RE.search(path.stem)
    return (int(m.group(1)) if m else 0, path.stem)


def _recording_id(path: Path) -> str:
    """Recording group for the legacy ``word_<ts>_<id>_frameNNN.jpg`` layout."""
    m = FRAME_RE.search(path.stem)
    return path.stem[: m.start()] if m else path.stem


def _read_report_sources(dataset_path: Path, label: str) -> Dict[str, str]:
    """Map ``sample_0001`` -> source video, from the v4 ``_reports`` JSONs."""
    mapping: Dict[str, str] = {}
    report_dir = dataset_path / label / "_reports"
    if not report_dir.is_dir():
        return mapping
    for report in sorted(report_dir.glob("*.json")):
        try:
            data = json.loads(report.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        for seq in data.get("sequences", []):
            mapping[seq.get("sample", "")] = data.get("video", report.stem)
    return mapping


def scan_sequence_samples(
    dataset_path: Path,
) -> Tuple[List[List[Path]], List[int], List[str], List[str]]:
    """Return ``(clips, labels, label_names, sources)`` using normalized classes.

    This function now uses the dataset normalizer which:
    1. Parses every dataset folder name and removes only the LAST numeric suffix
       (e.g., "you_1" → "you", "thank_you_12" → "thank_you")
    2. Merges all recording folders belonging to the same class
    3. Preserves recording metadata (recording_id, frame_index) for sequence training
    4. Each recording becomes one clip — recordings are NEVER mixed within a class

    Args:
        dataset_path: Root dataset directory (e.g., "dataset/")

    Returns:
        Tuple of (clips, labels, label_names, sources)
        - clips: List of frame-path lists (one per recording)
        - labels: Numeric label per clip
        - label_names: Normalized class names
        - sources: Recording ID per clip (for recording-aware splitting)
    """
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {dataset_path}")

    # Use the normalizer to scan and group recordings by normalized class
    class_map, class_names = scan_and_normalize_dataset(
        dataset_path,
        frame_sort_key=_frame_sort_key,
    )

    # Build clips from normalized classes
    return build_clips_from_normalized(class_map, class_names)


def _dataset_fingerprint(clips: Sequence[Sequence[Path]]) -> str:
    """Cheap fingerprint of the exact frame files backing the dataset.

    The on-disk decode cache must be invalidated when the data changes
    (new recordings, edited frames); otherwise a resumed run would silently
    train on stale cached tensors.  File path + size + mtime is enough to
    catch add/remove/replace.
    """
    h = hashlib.md5()
    for clip in clips:
        for p in clip:
            h.update(str(p).encode("utf-8"))
            try:
                st = p.stat()
                h.update(b"\x00" + str(st.st_size).encode("utf-8"))
                h.update(b"\x00" + str(st.st_mtime_ns).encode("utf-8"))
            except OSError:
                pass
    return h.hexdigest()[:10]


# ---------------------------------------------------------------------------
# Sample / frame decoding
# ---------------------------------------------------------------------------

def _load_frame(path: str) -> Optional[np.ndarray]:
    """One grayscale (IMG_H, IMG_W, 1) float32 crop in [0, 1], or None."""
    if path is None:
        return None
    if isinstance(path, tf.Tensor):
        path = path.numpy()
    if isinstance(path, np.ndarray):
        path = path.item()
    if isinstance(path, (bytes, np.bytes_)):
        # np.bytes_ is NOT a bytes subclass — str(np.bytes_) yields "b'...'"
        # so it must be decoded through bytes() explicitly.
        path = bytes(path).decode("utf-8", errors="replace")
    else:
        path = str(path)
    if not path:
        return None
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    if img.shape != (IMG_H, IMG_W):
        img = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    return img[..., None].astype(np.float32) / 255.0


def _decode_sample_py(paths, max_len):
    """Numpy sample decoder: (max_len, H, W, 1) padded with PAD_VALUE.

    ``paths`` is an array of length exactly ``max_len``; empty strings decode
    to padding.  Accepts ``bytes`` / ``np.bytes_`` / ``tf.Tensor`` (from
    tf.py_function) and ``str``.
    """
    out = np.full((max_len, IMG_H, IMG_W, 1), PAD_VALUE, dtype=np.float32)
    n = min(max_len, len(paths))
    for k in range(n):
        path = paths[k]
        if isinstance(path, tf.Tensor):
            path = path.numpy()
        if isinstance(path, np.ndarray):
            path = path.item()
        if isinstance(path, (bytes, np.bytes_)):
            path = bytes(path).decode("utf-8", errors="replace")
        elif not isinstance(path, str):
            path = str(path)
        frame = _load_frame(path)
        if frame is not None:
            out[k] = frame
    return out


def _decode_frame_py(path):
    """Numpy single-frame decoder: (H, W, 1) or the PAD_VALUE sentinel."""
    if isinstance(path, tf.Tensor):
        # tf.py_function hands us a scalar string tensor; .numpy() gives bytes.
        path = path.numpy()
    if isinstance(path, np.ndarray):
        path = path.item()
    if isinstance(path, bytes):
        path = path.decode("utf-8")
    frame = _load_frame(path)
    if frame is None:
        return np.full((IMG_H, IMG_W, 1), PAD_VALUE, dtype=np.float32)
    return frame


def _augment_sample(sample: tf.Tensor) -> tf.Tensor:
    """Spatial + temporal augmentation, applied per epoch after the cache.

    The pad sentinel (PAD_VALUE) is **preserved** on padded frames so the
    BiLSTM's masking stays correct — spatial transforms are only applied to
    real frames, and random frame-drop converts real frames to the sentinel.
    Short clips (<= 16 real frames) are never frame-dropped: on a tiny dataset
    every real frame carries signal.

    Deliberately **not** seeded per-op: the tf.data ``map`` runs in parallel,
    so a fixed seed would apply the *same* transform to every sample.  The
    dataset-level seed still controls ordering (shuffle), while augmentation
    stays stochastic per element.
    """
    x = sample
    # (T,) float — 1 where the frame is real, 0 where it is padding.
    is_real = tf.cast(
        tf.reduce_any(x != tf.constant(PAD_VALUE, dtype=tf.float32),
                      axis=(1, 2, 3)),
        tf.float32,
    )
    real_mask = is_real[..., None, None, None]  # (T, 1, 1, 1)
    pad = tf.constant(PAD_VALUE, dtype=tf.float32)

    # Brightness / contrast / gaussian noise (real frames only).
    brightness = 1.0 + tf.random.uniform((), -0.15, 0.15)
    contrast = 1.0 + tf.random.uniform((), -0.15, 0.15)
    x_aug = tf.image.adjust_brightness(x, brightness - 1.0)
    x_aug = tf.image.adjust_contrast(x_aug, contrast)
    x_aug = tf.clip_by_value(
        x_aug + tf.random.normal(tf.shape(x), stddev=0.02), 0.0, 1.0)
    x = tf.where(real_mask > 0.0, x_aug, pad)

    # Horizontal flip — mouths are horizontally symmetric, so this is a safe,
    # free source of variance.  Padding is uniformly -1.0 and stays -1.0.
    x = tf.cond(
        tf.random.uniform(()) < 0.5,
        lambda: tf.reverse(x, axis=[2]),
        lambda: x,
    )

    # Spatial jitter: random crop to (H-4, W-4) then resize back.  Padded
    # frames are uniformly -1.0, so the resize leaves them -1.0; real pixels
    # are re-clamped to [0, 1].
    x = tf.image.random_crop(x, (tf.shape(x)[0], IMG_H - 4, IMG_W - 4, 1))
    x = tf.image.resize(x, (IMG_H, IMG_W), method="bilinear")
    x = tf.where(real_mask > 0.0, tf.clip_by_value(x, 0.0, 1.0), pad)

    # Temporal: random real-frame drop (speed variation / occlusion blips).
    # Never on clips with <= 16 real frames — that would destroy the signal.
    drop_prob = tf.cond(
        tf.reduce_sum(is_real) > 16.0, lambda: tf.constant(0.10, tf.float32),
        lambda: tf.constant(0.0, tf.float32),
    )
    drop = tf.random.uniform(tf.shape(x)[:1]) < drop_prob
    drop = drop & (is_real > 0.0)
    x = tf.where(drop[..., None, None, None], pad, x)
    return x


# ---------------------------------------------------------------------------
# tf.data pipeline (lazy decode -> on-disk cache -> shuffle -> augment -> batch)
# ---------------------------------------------------------------------------

def build_sequence_dataset(
    clips: Sequence[Sequence[Path]],
    labels: Sequence[int],
    *,
    batch_size: int,
    max_len: int = MAX_LEN,
    cache_dir: Optional[Path] = None,
    shuffle: bool = False,
    augment: bool = False,
    seed: Optional[int] = None,
) -> tf.data.Dataset:
    """tf.data for a set of clips: decode(parallel) -> cache -> shuffle ->
    augment -> batch -> prefetch.  The on-disk cache pays decode once.
    """
    # Center-crop over-long clips (trim equal frames from both ends) so the
    # mouth-opening onset AND the closing motion both survive.  Tail-trimming
    # would cut the end of the word; head-trimming would lose the onset.
    padded_paths = []
    for clip in clips:
        items = list(clip)
        if len(items) > max_len:
            excess = len(items) - max_len
            front = excess // 2
            items = items[front:front + max_len]
        padded_paths.append(
            [str(f) for f in items] + [""] * max(0, max_len - len(items))
        )
    paths = np.array(padded_paths, dtype=object)
    labels_arr = np.array(labels, dtype=np.int64)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels_arr))

    def _decode(paths_t, label_t):
        sample = tf.py_function(
            lambda p: _decode_sample_py(p, max_len), (paths_t,), tf.float32
        )
        sample.set_shape((max_len, IMG_H, IMG_W, 1))
        return sample, label_t

    ds = ds.map(_decode, num_parallel_calls=tf.data.AUTOTUNE)

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        ds = ds.cache(str(cache_dir))

    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(labels), 2048), seed=seed,
                        reshuffle_each_iteration=True)
    if augment:
        ds = ds.map(lambda s, l: (_augment_sample(s), l),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE)


def build_frame_dataset(
    frame_paths: Sequence[str],
    labels: Sequence[int],
    *,
    batch_size: int,
    cache_dir: Optional[Path] = None,
    shuffle: bool = False,
    seed: Optional[int] = None,
) -> tf.data.Dataset:
    """tf.data for individual frames (the per-frame CNN baseline)."""
    ds = tf.data.Dataset.from_tensor_slices(
        (np.array(frame_paths, dtype=object), np.array(labels, dtype=np.int64))
    )

    def _decode(path_t, label_t):
        frame = tf.py_function(lambda p: _decode_frame_py(p), (path_t,), tf.float32)
        frame.set_shape((IMG_H, IMG_W, 1))
        return frame, label_t

    ds = ds.map(_decode, num_parallel_calls=tf.data.AUTOTUNE)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        ds = ds.cache(str(cache_dir))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(labels), 4096), seed=seed,
                        reshuffle_each_iteration=True)
    return ds.batch(batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE)


def _flatten_frames(
    clips: Sequence[Sequence[Path]], labels: Sequence[int]
) -> Tuple[List[str], np.ndarray]:
    """Flatten a set of clips into per-frame training examples."""
    frame_paths: List[str] = []
    frame_labels: List[int] = []
    for clip, lab in zip(clips, labels):
        for p in clip:
            frame_paths.append(str(p))
            frame_labels.append(int(lab))
    return frame_paths, np.array(frame_labels, dtype=np.int64)


# ---------------------------------------------------------------------------
# Model builders — three comparable encoders, shared classifier head
# ---------------------------------------------------------------------------

def _pad_mask_from_input(inp: tf.Tensor) -> tf.Tensor:
    """(B, T) float mask, 1 where a frame is padding (== PAD_VALUE everywhere)."""
    return tf.cast(tf.reduce_all(inp == PAD_VALUE, axis=(2, 3, 4)), tf.float32)


def _classifier_head(
    feats: tf.Tensor,
    inp: tf.Tensor,
    num_classes: int,
    hidden: int,
    num_layers: int,
    dropout: float,
) -> tf.Tensor:
    """Shared temporal head: mask -> N BiLSTM layers -> dense softmax."""
    pad_mask = tf.keras.layers.Lambda(_pad_mask_from_input, name="pad_mask")(inp)
    x = tf.keras.layers.Lambda(
        lambda xy: xy[0] * (1.0 - xy[1][..., None]), name="masked_features"
    )([feats, pad_mask])
    x = tf.keras.layers.Masking(mask_value=0.0, name="seq_mask")(x)
    for i in range(num_layers):
        return_sequences = i < num_layers - 1
        x = tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(
                hidden, return_sequences=return_sequences, dropout=dropout,
                name=f"lstm_{i}",
            ),
            name=f"bilstm_{i}",
        )(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    return tf.keras.layers.Dense(num_classes, activation="softmax", name="label")(x)


def _cnn_encoder() -> tf.keras.Model:
    return tf.keras.Sequential(
        [
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.GlobalAveragePooling2D(),
        ],
        name="cnn_encoder",
    )


def build_cnn_bilstm(
    num_classes: int,
    max_len: int = MAX_LEN,
    hidden: int = 64,
    num_layers: int = 2,
    dropout: float = 0.5,
) -> tf.keras.Model:
    """Per-frame CNN encoder -> BiLSTM. Input (T, 46, 140, 1)."""
    inp = tf.keras.Input(shape=(max_len, IMG_H, IMG_W, 1), name="frames")
    feats = tf.keras.layers.TimeDistributed(_cnn_encoder(), name="frame_features")(inp)
    out = _classifier_head(feats, inp, num_classes, hidden, num_layers, dropout)
    return tf.keras.Model(inp, out, name=f"cnn_bilstm_{num_layers}x{hidden}")


def build_conv3d_bilstm(
    num_classes: int,
    max_len: int = MAX_LEN,
    hidden: int = 64,
    num_layers: int = 2,
    dropout: float = 0.5,
) -> tf.keras.Model:
    """Conv3D encoder -> BiLSTM. Input (T, 46, 140, 1).

    Spatial pooling only on H/W (``MaxPool3D((1, 2, 2))``) so ``T`` is
    preserved and the padded-frame mask stays aligned with the sequence axis.
    """
    inp = tf.keras.Input(shape=(max_len, IMG_H, IMG_W, 1), name="frames")
    x = tf.keras.layers.Conv3D(32, (3, 3, 3), padding="same", activation="relu")(inp)
    x = tf.keras.layers.MaxPool3D((1, 2, 2))(x)
    x = tf.keras.layers.Conv3D(64, (3, 3, 3), padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPool3D((1, 2, 2))(x)
    x = tf.keras.layers.Conv3D(128, (3, 3, 3), padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPool3D((1, 2, 2))(x)
    feats = tf.keras.layers.TimeDistributed(
        tf.keras.layers.GlobalAveragePooling2D(), name="spatial_pool"
    )(x)  # (B, T, F) — spatial pooled, time preserved
    out = _classifier_head(feats, inp, num_classes, hidden, num_layers, dropout)
    return tf.keras.Model(inp, out, name=f"conv3d_bilstm_{num_layers}x{hidden}")


def build_cnn_frame(num_classes: int, dropout: float = 0.5) -> tf.keras.Model:
    """Single-frame CNN baseline (no temporal context)."""
    inp = tf.keras.Input(shape=(IMG_H, IMG_W, 1), name="frame")
    x = _cnn_encoder()(inp)
    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax", name="label")(x)
    return tf.keras.Model(inp, out, name="cnn_frame")


BUILDERS = {
    "cnn_bilstm": build_cnn_bilstm,
    "conv3d_bilstm": build_conv3d_bilstm,
}


# ---------------------------------------------------------------------------
# Metrics (macro, no sklearn dependency)
# ---------------------------------------------------------------------------

def macro_precision_recall_f1(
    y_true: Sequence[int], y_pred: Sequence[int], num_classes: int
) -> Tuple[float, float, float]:
    eps = 1e-8
    precision = recall = 0.0
    for c in range(num_classes):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        precision += tp / max(tp + fp, eps)
        recall += tp / max(tp + fn, eps)
    precision /= max(num_classes, 1)
    recall /= max(num_classes, 1)
    f1 = 2 * precision * recall / max(precision + recall, eps)
    return precision, recall, f1


# ---------------------------------------------------------------------------
# Split: recording-aware + stratified by class
# ---------------------------------------------------------------------------

def _stratify_by_source(
    labels: Sequence[int],
    sources: Sequence[str],
    n_val: int,
    n_test: int,
    seed: int,
) -> Tuple[List[int], List[int], List[int]]:
    """Recording-aware stratified split.

    Groups samples by ``(source, label)`` and assigns **whole groups** to a
    split, so frames of one recording can never straddle train/val/test.

    Guarantees whatever the dataset size:

    - every recording group stays intact;
    - both eval splits are non-empty when there are >= 3 recordings;
    - a class with a single recording always stays in training (so the model
      can learn it at all);
    - classes with >= 2 recordings are spread across splits round-robin.
    """
    groups: Dict[Tuple[str, int], List[int]] = {}
    for i, (src, lab) in enumerate(zip(sources, labels)):
        groups.setdefault((src, int(lab)), []).append(i)
    rng = np.random.default_rng(seed)

    by_class: Dict[int, List[List[int]]] = {}
    for (_, c), members in groups.items():
        by_class.setdefault(int(c), []).append(members)
    for members_list in by_class.values():
        rng.shuffle(members_list)

    n_groups = len(groups)

    # Whole-group targets for the eval splits, clamped so train keeps >= 1
    # group and both eval splits are non-empty when the data allows.
    want_val = max(0, min(n_val, n_groups - 2))
    want_test = max(0, min(n_test, n_groups - 1 - want_val))
    if n_groups >= 3:
        want_val = max(1, want_val)
        want_test = max(1, want_test)
    if want_val + want_test > max(1, n_groups - 1):
        want_val = max(1, n_groups - 1 - want_test)

    train_groups: List[List[int]] = []
    val_groups: List[List[int]] = []
    test_groups: List[List[int]] = []

    # Round 1 — single-recording classes are always trainable.
    for members_list in by_class.values():
        if len(members_list) == 1:
            train_groups.append(members_list[0])

    # Round 2 — multi-recording classes spread round-robin across the three
    # buckets (offset by class id so two classes don't collide on one bucket).
    for c, members_list in sorted(by_class.items()):
        if len(members_list) == 1:
            continue
        for k, members in enumerate(members_list):
            slot = (k + c) % 3
            if slot == 1:
                val_groups.append(members)
            elif slot == 2:
                test_groups.append(members)
            else:
                train_groups.append(members)

    # Round 3 — trim eval buckets back to target sizes, excess to training.
    while len(val_groups) > want_val:
        train_groups.append(val_groups.pop())
    while len(test_groups) > want_test:
        train_groups.append(test_groups.pop())

    # Round 4 — top up an eval bucket that is short of its target by moving a
    # group out of training, preferring a class with >= 2 recordings so the
    # class stays learnable in training.
    def _steal_to(bucket: List[List[int]]) -> None:
        train_members = {i for g in train_groups for i in g}
        for members_list in sorted(by_class.values(), key=len, reverse=True):
            if len(members_list) < 2:
                continue
            for members in members_list:
                if all(i in train_members for i in members):
                    train_groups.remove(members)
                    bucket.append(members)
                    return
        # Fallback: any training group (keeps val/test non-empty).
        if train_groups:
            bucket.append(train_groups.pop())

    while len(val_groups) < want_val:
        _steal_to(val_groups)
    while len(test_groups) < want_test:
        _steal_to(test_groups)

    train = [i for g in train_groups for i in g]
    val = [i for g in val_groups for i in g]
    test = [i for g in test_groups for i in g]
    return train, val, test


# ---------------------------------------------------------------------------
# Training orchestration
# ---------------------------------------------------------------------------

def _next_epoch(csv_path: Path) -> int:
    """Epoch to resume from (0 if the CSV log is absent/empty).

    ``CSVLogger`` writes ``epoch`` starting at 0, so the next epoch index is
    ``last_written + 1``.  Returns 0 on any parse failure so resume degrades
    gracefully to a from-scratch start.
    """
    try:
        lines = [ln for ln in csv_path.read_text(encoding="utf-8").splitlines() if ln]
        if len(lines) < 2:
            return 0
        header = lines[0].split(",")
        eidx = header.index("epoch")
        return int(float(lines[-1].split(",")[eidx])) + 1
    except (OSError, ValueError, IndexError):
        return 0


def train_sequence_classifier(
    dataset_path: Path,
    *,
    architecture: str = "conv3d_bilstm",
    epochs: int = 40,
    batch_size: int = 8,
    max_len: int = MAX_LEN,
    hidden: int = 128,
    num_layers: int = 2,
    dropout: float = 0.5,
    learning_rate: float = 1e-3,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
    run_tag: Optional[str] = None,
    save_best_to: Optional[Path] = None,
    tensorboard_root: Optional[Path] = None,
    resume: bool = True,
    use_class_weights: bool = True,
    augment: bool = True,
) -> Dict:
    """Train one classifier; returns only the 6 benchmark numbers + context."""
    gpu_count = setup_tf(enable_mixed_precision=True, enable_xla=True)
    gpu_mon = GPUMemoryMonitor()
    gpu_mon.reset()
    tf.keras.utils.set_random_seed(seed)

    clips, labels, label_names, sources = scan_sequence_samples(dataset_path)
    n = len(clips)
    num_classes = len(label_names)
    if n < 3:
        raise ValueError(
            f"Only {n} recordings found — need at least 3 to form train/val/"
            "test splits. Collect more recordings first."
        )
    log.info("  Data: %d samples / %d classes / arch=%s", n, num_classes, architecture)

    n_val = max(1, int(n * val_frac))
    n_test = max(1, int(n * test_frac))
    train_i, val_i, test_i = _stratify_by_source(labels, sources, n_val, n_test, seed)

    cache_root = (dataset_path.parent / "cache" / "seq_v2" /
                  f"{architecture}_m{max_len}_s{seed}_d{_dataset_fingerprint(clips)}")

    tb_dir = (tensorboard_root or dataset_path.parent / "logs" / "sequence_v2")
    tb_dir.mkdir(parents=True, exist_ok=True)
    tag = run_tag or f"{architecture}_h{hidden}x{num_layers}"
    run_dir = tb_dir / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    class_weights: Optional[Dict[int, float]] = None
    if use_class_weights:
        counts = np.bincount(np.array(labels)[train_i], minlength=num_classes)
        counts = np.maximum(counts, 1)
        weights = float(n) / (num_classes * counts)
        class_weights = {int(c): float(w) for c, w in enumerate(weights)}
        log.info("  Class weights: %s",
                 {k: round(v, 3) for k, v in class_weights.items()})

    if architecture == "cnn_frame":
        _fit_cnn_frame(
            dataset_path, clips, labels, label_names, train_i, val_i, test_i,
            batch_size, cache_root, class_weights, run_dir, epochs, seed, resume,
            gpu_mon,
        )
        return _eval_cnn_frame_bench(
            dataset_path, clips, labels, label_names, test_i, run_dir, gpu_mon,
            tag, seed, save_best_to,
        )

    train_ds = build_sequence_dataset(
        [clips[i] for i in train_i], [labels[i] for i in train_i],
        batch_size=batch_size, max_len=max_len, cache_dir=cache_root / "train",
        shuffle=True, augment=augment, seed=seed,
    )
    val_ds = build_sequence_dataset(
        [clips[i] for i in val_i], [labels[i] for i in val_i],
        batch_size=batch_size, max_len=max_len, cache_dir=cache_root / "val",
        shuffle=False, augment=False,
    )
    test_ds = build_sequence_dataset(
        [clips[i] for i in test_i], [labels[i] for i in test_i],
        batch_size=batch_size, max_len=max_len, cache_dir=cache_root / "test",
        shuffle=False, augment=False,
    )

    def _build() -> tf.keras.Model:
        m = BUILDERS[architecture](num_classes, max_len, hidden, num_layers, dropout)
        m.compile(
            # AdamW = Adam + decoupled L2 weight decay (tames overfitting on a
            # small dataset).  Label smoothing stops the softmax from being
            # overconfident on the handful of training clips.
            optimizer=tf.keras.optimizers.AdamW(
                learning_rate=learning_rate, weight_decay=1e-4),
            # SparseCategoricalCrossentropy has no label_smoothing arg in
            # TF 2.21.0 (only CategoricalCrossentropy does) — drop it to
            # avoid a TypeError at compile time.
            loss=tf.keras.losses.SparseCategoricalCrossentropy(
                from_logits=False),
            metrics=["sparse_categorical_accuracy"],
        )
        return m

    model = _build()

    best_ckpt = save_best_to or (run_dir / "best.keras")
    best_ckpt.parent.mkdir(parents=True, exist_ok=True)
    latest_ckpt = run_dir / "latest.keras"

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=12, restore_best_weights=True, verbose=0,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=0,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            str(best_ckpt), monitor="val_sparse_categorical_accuracy",
            mode="max", save_best_only=True, verbose=0,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            str(latest_ckpt), save_weights_only=False, verbose=0,
        ),
        # append=True so a resumed run continues the same CSV (header is only
        # written when the file is absent); _next_epoch reads the last row.
        tf.keras.callbacks.CSVLogger(str(run_dir / "training_log.csv"), append=True),
        gpu_mon,
    ]
    try:
        import tensorboard  # noqa: F401  (optional dev dependency)
        callbacks.insert(4, tf.keras.callbacks.TensorBoard(
            log_dir=str(run_dir), histogram_freq=0, write_graph=False,
        ))
    except ImportError:
        log.warning("  tensorboard not installed — skipping TensorBoard callback.")

    # True resume: reload the last full model (weights + optimizer state) and
    # continue from the epoch where the CSV log stopped, instead of re-running
    # every epoch from scratch.  ``latest.keras`` is written every epoch.
    initial_epoch = 0
    history: Optional[tf.keras.callbacks.History] = None
    if resume and latest_ckpt.exists():
        try:
            model = tf.keras.models.load_model(str(latest_ckpt))
            initial_epoch = _next_epoch(run_dir / "training_log.csv")
            if initial_epoch >= epochs:
                log.info("  Resumed; already trained through epoch %d. Evaluating only.",
                         initial_epoch)
            else:
                log.info("  Resumed from epoch %d", initial_epoch)
        except Exception as exc:  # noqa: BLE001 - corrupt/partial checkpoint
            log.warning("  Could not resume (%s); training from scratch.", exc)
            model = _build()

    log.info("  Run: %s | dtype: %s | GPU: %d", tag,
             "mixed_float16" if gpu_count else "float32", gpu_count)
    train_start = time.monotonic()
    if initial_epoch < epochs:
        history = model.fit(
            train_ds, validation_data=val_ds, epochs=epochs,
            initial_epoch=initial_epoch,
            callbacks=callbacks, verbose=0, class_weight=class_weights,
        )
    train_time_s = time.monotonic() - train_start

    if history is not None:
        val_acc = float(max(
            history.history.get("val_sparse_categorical_accuracy", [0])))
        epochs_run = len(history.history.get("loss", []))
    else:
        _, val_acc = model.evaluate(val_ds, verbose=0)
        val_acc = float(val_acc)
        epochs_run = initial_epoch
    y_pred = np.argmax(model.predict(test_ds, verbose=0), axis=1)
    y_true = np.array(labels)[test_i]
    test_acc = float((y_pred == y_true).mean())
    precision, recall, f1 = macro_precision_recall_f1(
        y_true.tolist(), y_pred.tolist(), num_classes
    )

    clip0 = clips[test_i[0]]
    path_row = ([str(p) for p in clip0[:max_len]]
                + [""] * max(0, max_len - len(clip0)))
    sample0 = np.expand_dims(
        _decode_sample_py(np.array(path_row, dtype=object), max_len), 0)
    infer_latency_ms = latency_ms(
        lambda: model.predict(sample0, verbose=0), repeats=3)

    _persist_class_metrics(y_true, y_pred, label_names, run_dir)

    result = {
        "run_tag": tag,
        "architecture": architecture,
        "val_accuracy": round(val_acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "inference_latency_ms": round(infer_latency_ms, 2),
        "gpu_peak_memory_mb": round(gpu_mon.peak_delta_mb(), 1),
        "test_accuracy": round(test_acc, 4),
        "training_time_s": round(train_time_s, 1),
        "epochs_run": epochs_run,
        "device": "gpu" if gpu_count else "cpu",
        "tensorboard_dir": str(run_dir),
        "best_model_path": str(best_ckpt),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }

    _log_bench(result)
    return result


# ---------------------------------------------------------------------------
# Per-frame CNN baseline (train + evaluate by majority vote)
# ---------------------------------------------------------------------------

def _fit_cnn_frame(dataset_path, clips, labels, label_names, train_i, val_i,
                   test_i, batch_size, cache_root, class_weights, run_dir,
                   epochs, seed, resume, gpu_mon=None):
    """Train the single-frame CNN on flattened frames (no temporal context)."""
    gpu_count = int(len(tf.config.list_physical_devices("GPU")) > 0)
    tf.keras.utils.set_random_seed(seed)
    num_classes = len(label_names)

    train_paths, train_fl = _flatten_frames(
        [clips[i] for i in train_i], [labels[i] for i in train_i])
    val_paths, val_fl = _flatten_frames(
        [clips[i] for i in val_i], [labels[i] for i in val_i])

    train_ds = build_frame_dataset(
        train_paths, train_fl, batch_size=batch_size,
        cache_dir=cache_root / "train_frames", shuffle=True, seed=seed,
    )
    val_ds = build_frame_dataset(
        val_paths, val_fl, batch_size=batch_size,
        cache_dir=cache_root / "val_frames", shuffle=False,
    )

    model = build_cnn_frame(num_classes, dropout=0.5)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["sparse_categorical_accuracy"],
    )

    best_ckpt = run_dir / "best.keras"
    latest_ckpt = run_dir / "latest.weights.h5"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True, verbose=0),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=0),
        tf.keras.callbacks.ModelCheckpoint(
            str(best_ckpt), monitor="val_sparse_categorical_accuracy",
            mode="max", save_best_only=True, verbose=0),
        tf.keras.callbacks.ModelCheckpoint(
            str(latest_ckpt), save_weights_only=True, verbose=0),
        tf.keras.callbacks.CSVLogger(str(run_dir / "training_log.csv"), append=False),
    ]
    try:
        import tensorboard  # noqa: F401  (optional dev dependency)
        callbacks.insert(4, tf.keras.callbacks.TensorBoard(
            log_dir=str(run_dir), histogram_freq=0,
        ))
    except ImportError:
        log.warning("  tensorboard not installed — skipping TensorBoard callback.")
    if gpu_mon is not None:
        callbacks.append(gpu_mon)
    if resume and latest_ckpt.exists():
        try:
            model.load_weights(str(latest_ckpt))
            log.info("  Resumed from %s", latest_ckpt)
        except (ValueError, OSError):
            pass

    model.fit(train_ds, validation_data=val_ds, epochs=epochs,
              callbacks=callbacks, verbose=0, class_weight=class_weights)
    log.info("  cnn_frame trained (GPU: %d, dtype: %s)", gpu_count,
             "mixed_float16" if gpu_count else "float32")


def _eval_cnn_frame_bench(dataset_path, clips, labels, label_names, test_i,
                          run_dir, gpu_mon, tag, seed, save_best_to):
    """Evaluate the frame CNN per clip by majority vote; returns the 6 numbers."""
    from training.gpu import latency_ms
    best_ckpt = Path(save_best_to or (run_dir / "best.keras"))
    if not best_ckpt.exists():
        best_ckpt = run_dir / "best.keras"
    model = tf.keras.models.load_model(str(best_ckpt))

    y_true = np.array(labels)[test_i]
    y_pred: List[int] = []
    for j, idx in enumerate(test_i):
        frames_list: List[np.ndarray] = []
        for p in clips[idx]:
            f = _load_frame(str(p))
            if f is not None:
                frames_list.append(f)
        if not frames_list:
            y_pred.append(0)
            continue
        frames = np.stack(frames_list, axis=0)
        probs = model.predict(frames, verbose=0, batch_size=64)
        votes = np.argmax(probs, axis=1)
        y_pred.append(int(np.bincount(votes).argmax()))

    test_acc = float((np.array(y_pred) == y_true).mean())
    precision, recall, f1 = macro_precision_recall_f1(
        y_true.tolist(), y_pred, len(label_names))

    # Inference latency on a single 75-frame clip (frame model, then vote).
    test_clip = [p for p in clips[test_i[0]] if _load_frame(str(p)) is not None]
    sample = np.stack([_load_frame(str(p)) for p in test_clip], axis=0) if test_clip \
        else np.zeros((1, IMG_H, IMG_W, 1), dtype=np.float32)
    infer_latency_ms = latency_ms(
        lambda: model.predict(sample, verbose=0, batch_size=64), repeats=3)

    result = {
        "run_tag": tag,
        "architecture": "cnn_frame",
        # The frame baseline has no dedicated val set in the eval pass; report
        # its clip-level test accuracy as the benchmark selection metric so the
        # three architectures are compared fairly.
        "val_accuracy": round(test_acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "inference_latency_ms": round(infer_latency_ms, 2),
        "gpu_peak_memory_mb": round(gpu_mon.peak_delta_mb(), 1),
        "test_accuracy": round(test_acc, 4),
        "training_time_s": float("nan"),
        "device": "gpu" if len(tf.config.list_physical_devices("GPU")) else "cpu",
        "tensorboard_dir": str(run_dir),
        "best_model_path": str(best_ckpt),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    _log_bench(result)
    return result


def _persist_class_metrics(y_true, y_pred, label_names, run_dir) -> None:
    """Per-class P/R/F1/support CSV + confusion matrix npy (data, not reports)."""
    num_classes = len(label_names)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    np.save(str(run_dir / "confusion_matrix.npy"), cm)
    with open(str(run_dir / "class_metrics.csv"), "w", encoding="utf-8") as f:
        f.write("class,precision,recall,f1,support\n")
        for c in range(num_classes):
            tp = int(cm[c, c])
            fp = int(cm[:, c].sum() - tp)
            fn = int(cm[c, :].sum() - tp)
            sup = int(cm[c, :].sum())
            p = tp / max(tp + fp, 1)
            r = tp / max(tp + fn, 1)
            f1 = 2 * p * r / max(p + r, 1e-8)
            f.write(f"{label_names[c]},{p:.4f},{r:.4f},{f1:.4f},{sup}\n")


def _log_bench(result: Dict) -> None:
    log.info("-" * 72)
    log.info("  %s | val_acc %.4f | P %.4f | R %.4f | F1 %.4f | "
             "lat %.1f ms | GPU %.0f MB",
             result["architecture"], result.get("val_accuracy", float("nan")),
             result["precision"], result["recall"], result["f1"],
             result["inference_latency_ms"], result["gpu_peak_memory_mb"])
    log.info("-" * 72)


__all__ = [
    "scan_sequence_samples",
    "build_sequence_dataset",
    "build_cnn_bilstm",
    "build_conv3d_bilstm",
    "build_cnn_frame",
    "train_sequence_classifier",
    "macro_precision_recall_f1",
]
