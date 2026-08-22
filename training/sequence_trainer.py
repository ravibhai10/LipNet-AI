"""BiLSTM word-sequence classifier for user-collected lip labels.

This is the **sequence** counterpart to ``custom_trainer``.  Where the 2D CNN
classifies one mouth image in isolation, this model learns from a short clip of
mouth frames (the ``word_<recording>_frame_NN`` bursts the live recorder saves)
so the LSTM can exploit lip *movement over time* — which a single frame cannot.

Pipeline
--------
1. Scan ``dataset/<label>/*.jpg`` and group frames by ``recording_id`` into
   clips (each clip = one spoken word).  Non-``word_`` files are single-frame
   clips.
2. Preprocess every clip to ``(MAX_LEN, 64, 64, 3)`` once (shared across
   experiments) and pad short clips with a ``-1.0`` sentinel.
3. ``tf.data``: parallel decode -> in-memory ``cache`` -> shuffle -> batch ->
   ``prefetch(AUTOTUNE)``.
4. Model: per-frame CNN encoder -> ``N`` bidirectional LSTMs (configurable
   layers / hidden / dropout) -> softmax over labels.  A ``Masking`` layer
   tells the LSTM to ignore padded frames.
5. Production callbacks: mixed precision + XLA (via ``training.gpu``),
   EarlyStopping, ReduceLROnPlateau, best-only checkpoint, TensorBoard,
   CSVLogger, GPU-memory monitor.
6. Test-set evaluation with macro precision / recall / F1, a confusion matrix,
   and a misclassified-clip gallery.
"""

from __future__ import annotations

import json
import os
import re
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import tensorflow as tf

from training.utils import log, save_json
from training.gpu import GPUMemoryMonitor, is_gpu_available, latency_ms, setup_tf

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
tf.get_logger().setLevel("ERROR")
warnings.filterwarnings("ignore", category=UserWarning, module="tensorflow")

FRAME_RE = re.compile(r"_frame_(\d+)", re.IGNORECASE)

# Defaults for the sequence model.
# 44-frame clips were truncated to 24 (losing the mouth-opening onset), so the
# sequence length now covers the full recoded burst plus headroom.
MAX_LEN: int = 64
IMG_SIZE: int = 64
PAD_VALUE: float = -1.0


# ---------------------------------------------------------------------------
# Clip scanning
# ---------------------------------------------------------------------------

def _frame_sort_key(path: Path) -> Tuple[int, str]:
    m = FRAME_RE.search(path.stem)
    return (int(m.group(1)) if m else 0, path.stem)


def _recording_id(path: Path) -> str:
    """Group ``word_<ts>_<id>_frame_NN.jpg`` under ``word_<ts>_<id>``."""
    m = FRAME_RE.search(path.stem)
    return path.stem[: m.start()] if m else path.stem


def scan_word_clips(dataset_path: Path) -> Tuple[List[List[Path]], List[int], List[str]]:
    """Return ``(clips, labels, label_names)`` where each clip is an ordered
    list of frame paths belonging to one recording (one spoken word)."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset folder not found: {dataset_path}")

    label_names: List[str] = []
    clips: List[List[Path]] = []
    labels: List[int] = []

    for label_dir in sorted(p for p in dataset_path.iterdir() if p.is_dir()):
        if label_dir.name.startswith("_") or label_dir.name == "rejected":
            continue
        images = sorted(
            [p for p in label_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}],
            key=_frame_sort_key,
        )
        if not images:
            continue
        idx = len(label_names)
        label_names.append(label_dir.name)

        by_recording: Dict[str, List[Path]] = {}
        for img in images:
            by_recording.setdefault(_recording_id(img), []).append(img)
        for rec in by_recording.values():
            rec.sort(key=_frame_sort_key)
            clips.append(rec)
            labels.append(idx)

    if not clips:
        raise ValueError(
            f"No word clips found under {dataset_path}. Record words with the "
            "live recorder or add video clips first."
        )
    return clips, labels, label_names


# ---------------------------------------------------------------------------
# Preprocessing (shared, so grid-search experiments reuse the same tensors)
# ---------------------------------------------------------------------------

def _load_frame(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        return np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype("float32") / 255.0


def clip_to_array(frames: Sequence[Path], max_len: int = MAX_LEN) -> np.ndarray:
    """Preprocess one clip into ``(max_len, IMG, IMG, 3)`` float32.

    Short clips are right-padded with ``PAD_VALUE`` frames so the LSTM's
    ``Masking`` layer can ignore them.  Longer clips are center-cropped
    (trim equal frames from both ends) so the mouth-opening onset AND the
    closing motion both survive — tail-truncation lost the onset.
    """
    out = np.full((max_len, IMG_SIZE, IMG_SIZE, 3), PAD_VALUE, dtype=np.float32)
    frames = list(frames)
    if len(frames) > max_len:
        excess = len(frames) - max_len
        front = excess // 2
        frames = frames[front:front + max_len]
    for i, path in enumerate(frames):
        out[i] = _load_frame(str(path))
    return out


# ---------------------------------------------------------------------------
# tf.data pipeline
# ---------------------------------------------------------------------------

def _to_tf_dataset(
    arrays: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    augment: bool,
) -> tf.data.Dataset:
    dataset = tf.data.Dataset.from_tensor_slices((arrays, labels))
    if augment:
        dataset = dataset.shuffle(buffer_size=min(len(labels), 2048))
    dataset = dataset.batch(batch_size, drop_remainder=False)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_sequence_model(
    num_classes: int,
    num_layers: int = 2,
    hidden: int = 128,
    dropout: float = 0.5,
    max_len: int = MAX_LEN,
) -> tf.keras.Model:
    """CNN encoder -> N bidirectional LSTMs -> softmax classifier.

    ``num_layers`` / ``hidden`` / ``dropout`` are the knobs the experiment
    manager sweeps (1-4 layers, 128/256, 0.3/0.5).
    """
    inp = tf.keras.Input(shape=(max_len, IMG_SIZE, IMG_SIZE, 3), name="frames")

    cnn = tf.keras.Sequential(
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
    # Per-frame CNN features: (B, T, 128).  Conv2D drops any Keras mask, so we
    # rebuild the padded-frame mask manually from the input and zero those
    # steps' features — a plain Masking(mask_value=0) then tells the BiLSTM to
    # ignore exactly the padded timesteps.
    feats = tf.keras.layers.TimeDistributed(cnn, name="frame_features")(inp)  # (B, T, F)
    pad_mask = tf.keras.layers.Lambda(
        lambda t: tf.cast(tf.reduce_all(t == PAD_VALUE, axis=(2, 3, 4)), tf.float32),
        name="pad_mask",
    )(inp)  # (B, T)  — 1 where the frame is padding
    x = tf.keras.layers.Lambda(
        lambda xy: xy[0] * (1.0 - xy[1][..., None]),
        name="masked_features",
    )([feats, pad_mask])
    x = tf.keras.layers.Masking(mask_value=0.0, name="seq_mask")(x)

    for i in range(num_layers):
        return_sequences = i < num_layers - 1
        x = tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(
                hidden,
                return_sequences=return_sequences,
                dropout=dropout,
                name=f"lstm_{i}",
            ),
            name=f"bilstm_{i}",
        )(x)

    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax", name="label")(x)

    model = tf.keras.Model(inp, out, name=f"bilstm_{num_layers}x{hidden}_d{dropout}")
    return model


# ---------------------------------------------------------------------------
# Metrics (macro-averaged, no sklearn dependency)
# ---------------------------------------------------------------------------

def macro_precision_recall_f1(
    y_true: Sequence[int], y_pred: Sequence[int], num_classes: int
) -> Tuple[float, float, float]:
    """Macro-averaged precision / recall / F1."""
    eps = 1e-8
    precision, recall = 0.0, 0.0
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
# Training entry point
# ---------------------------------------------------------------------------

def train_sequence_model(
    dataset_path: Path,
    *,
    num_layers: int = 2,
    hidden: int = 128,
    dropout: float = 0.5,
    epochs: int = 40,
    batch_size: int = 16,
    max_len: int = MAX_LEN,
    learning_rate: float = 1e-3,
    seed: int = 42,
    run_tag: Optional[str] = None,
    save_best_to: Optional[Path] = None,
    tensorboard_root: Optional[Path] = None,
) -> Dict:
    """Train one BiLSTM sequence classifier and return full metrics.

    Returns a dict with train/val/test accuracy, macro P/R/F1, confusion
    matrix, training time, peak GPU memory and inference latency — exactly the
    record the experiment manager stores per run.
    """
    gpu_count = setup_tf(enable_mixed_precision=True, enable_xla=True)
    gpu_mon = GPUMemoryMonitor()
    gpu_mon.reset()
    tf.keras.utils.set_random_seed(seed)

    clips, labels, label_names = scan_word_clips(dataset_path)
    num_classes = len(label_names)
    log.info("  Sequence data: %d clips / %d classes", len(clips), num_classes)

    # Preprocess all clips once.
    arrays = np.stack([clip_to_array(c, max_len=max_len) for c in clips], axis=0)
    labels_arr = np.array(labels, dtype=np.int64)

    # Session-aware split (same recording never straddles train/val/test).
    n = len(clips)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(1, int(n * 0.15))
    n_test = max(1, int(n * 0.15))
    n_train = n - n_val - n_test
    train_i = perm[:n_train]
    val_i = perm[n_train:n_train + n_val]
    test_i = perm[n_train + n_val:]

    train_ds = _to_tf_dataset(arrays[train_i], labels_arr[train_i], batch_size, augment=True)
    val_ds = _to_tf_dataset(arrays[val_i], labels_arr[val_i], batch_size, augment=False)
    test_ds = _to_tf_dataset(arrays[test_i], labels_arr[test_i], batch_size, augment=False)

    tag = run_tag or f"bilstm_{num_layers}x{hidden}_d{dropout}"
    log.info("  Run: %s | dtype: %s | GPU: %d", tag,
             "mixed_float16" if gpu_count else "float32", gpu_count)

    model = build_sequence_model(num_classes, num_layers, hidden, dropout, max_len)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["sparse_categorical_accuracy"],
    )

    tb_dir = (tensorboard_root or dataset_path.parent / "logs" / "sequence") / tag
    tb_dir.mkdir(parents=True, exist_ok=True)

    best_ckpt = save_best_to or (tb_dir / "best.keras")
    best_ckpt.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True, verbose=0,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=0,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            str(best_ckpt), monitor="val_sparse_categorical_accuracy",
            mode="max", save_best_only=True, verbose=0,
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=str(tb_dir), histogram_freq=0, write_graph=False,
        ),
        tf.keras.callbacks.CSVLogger(str(tb_dir / "training_log.csv"), append=False),
        gpu_mon,
    ]

    train_start = time.monotonic()
    history = model.fit(
        train_ds, validation_data=val_ds,
        epochs=epochs, callbacks=callbacks, verbose=0,
    )
    train_time_s = time.monotonic() - train_start

    hist = history.history
    train_acc = float(max(hist.get("sparse_categorical_accuracy", [0])))
    val_acc = float(max(hist.get("val_sparse_categorical_accuracy", [0])))
    best_epoch = int(np.argmax(hist.get("val_sparse_categorical_accuracy", [0]))) + 1

    # Test evaluation
    test_pred_labels = np.argmax(model.predict(test_ds, verbose=0), axis=1)
    test_true_labels = labels_arr[test_i]
    test_acc = float((test_pred_labels == test_true_labels).mean())
    precision, recall, f1 = macro_precision_recall_f1(
        test_true_labels.tolist(), test_pred_labels.tolist(), num_classes
    )

    # Inference latency: single clip, mean over repeats (incl. XLA warm-up).
    single = np.expand_dims(arrays[test_i[0]], 0)
    infer_latency_ms = latency_ms(lambda: model.predict(single, verbose=0), repeats=3)

    # Misclassified-clip gallery
    mis_dir = tb_dir / "misclassified"
    mis_dir.mkdir(parents=True, exist_ok=True)
    misclist: List[Dict] = []
    for j in range(len(test_i)):
        if int(test_pred_labels[j]) == int(test_true_labels[j]):
            continue
        mid = arrays[test_i[j]][len(arrays[test_i[j]]) // 2]
        mid_img = np.clip((mid + 1.0) * 127.5, 0, 255).astype(np.uint8) if mid.min() < 0 else (mid * 255).astype(np.uint8)
        fname = f"{label_names[int(test_true_labels[j])]}_as_{label_names[int(test_pred_labels[j])]}_{j}.jpg"
        cv2.imwrite(str(mis_dir / fname), cv2.cvtColor(mid_img, cv2.COLOR_RGB2BGR))
        misclist.append({
            "file": fname,
            "true": label_names[int(test_true_labels[j])],
            "predicted": label_names[int(test_pred_labels[j])],
        })
    save_json(misclist, tb_dir / "misclassified.json")

    # Confusion matrix + labels (saved alongside the run)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(test_true_labels, test_pred_labels):
        cm[int(t), int(p)] += 1
    np.save(str(tb_dir / "confusion_matrix.npy"), cm)
    save_json(label_names, tb_dir / "labels.json")

    result = {
        "run_tag": tag,
        "num_layers": num_layers,
        "hidden": hidden,
        "dropout": dropout,
        "epochs_run": len(hist.get("loss", [])),
        "best_epoch": best_epoch,
        "train_accuracy": round(train_acc, 4),
        "val_accuracy": round(val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "training_time_s": round(train_time_s, 1),
        "gpu_peak_memory_mb": round(gpu_mon.peak_delta_mb(), 1),
        "inference_latency_ms": round(infer_latency_ms, 2),
        "tensorboard_dir": str(tb_dir),
        "best_model_path": str(best_ckpt),
        "device": "gpu" if gpu_count else "cpu",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }

    log.info("-" * 72)
    log.info("  Run %s complete", tag)
    log.info("  Train acc: %.4f | Val acc: %.4f | Test acc: %.4f",
             train_acc, val_acc, test_acc)
    log.info("  Precision: %.4f | Recall: %.4f | F1: %.4f", precision, recall, f1)
    log.info("  Time: %s | GPU peak: %.0f MB | Latency: %.2f ms",
             str(timedelta(seconds=int(train_time_s))),
             gpu_mon.peak_delta_mb(), infer_latency_ms)
    log.info("-" * 72)

    return result


__all__ = [
    "scan_word_clips",
    "clip_to_array",
    "build_sequence_model",
    "train_sequence_model",
    "macro_precision_recall_f1",
]
