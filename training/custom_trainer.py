"""Custom mouth-label classifier training pipeline (3D CNN).

This module trains the mouth-label classifier on frame sequences from
``dataset/<label>/*.jpg`` using a research-grade pipeline with tf.data,
mixed precision, warmup cosine decay, and per-label metrics.

Each recording folder (e.g. ``hello_1/``) becomes one sequence (clip) of
mouth-crop frames.  The 3D CNN processes the whole clip as a single tensor
``(SEQ_LEN, 46, 140, 1)`` — a single forward pass over the temporal + spatial
dimensions, replacing the old per-frame 2D CNN + majority-vote approach.

The output files are fully compatible with the existing Streamlit app:
- ``models/mouth_label_classifier.keras``
- ``models/mouth_label_labels.json``
- ``models/mouth_label_history.json``
- ``models/per_label_metrics.json``
"""

from __future__ import annotations

import json
import os
import time
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import tensorflow as tf

from training.utils import log, save_json, Timer, GPUInfo
from training.gpu import GPUMemoryMonitor, setup_tf
from training.dataset_normalizer import (
    scan_and_normalize_dataset,
    build_clips_from_normalized,
)


# ---------------------------------------------------------------------------
# Suppress noisy TF logging
# ---------------------------------------------------------------------------
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
tf.get_logger().setLevel("ERROR")
warnings.filterwarnings("ignore", category=UserWarning, module="tensorflow")


# ---------------------------------------------------------------------------
# 3D CNN constants
# ---------------------------------------------------------------------------

SEQ_LEN: int = 32          # frames per clip (padded/truncated)
IMG_H: int = 46            # mouth-crop height (matches LipNet)
IMG_W: int = 140           # mouth-crop width  (matches LipNet)
IMG_C: int = 1             # grayscale


# ---------------------------------------------------------------------------
# Dataset scanning and splitting (sequence-aware)
# ---------------------------------------------------------------------------

def scan_image_dataset(dataset_path: Path) -> Tuple[List[List[Path]], List[int], List[str]]:
    """Scan dataset folders and return clips, labels, label names using normalized classes.

    Each recording folder (e.g. ``hello_1/``) becomes one clip — a list of
    frame paths.  The dataset normalizer removes only the LAST numeric suffix
    from folder names (e.g. ``you_1`` → ``you``) and merges all recordings
    of the same class.

    Returns
    -------
    Tuple of (clips, numeric_labels, label_names)
        - clips: List of frame-path lists (one per recording)
        - numeric_labels: Label index per clip
        - label_names: Sorted class names
    """
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {dataset_path}")

    class_map, class_names = scan_and_normalize_dataset(dataset_path)
    clips, labels, _sources, _ = build_clips_from_normalized(class_map, class_names)
    return clips, labels, class_names


def stratified_split(
    clips: List[List[Path]],
    labels: List[int],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[List[Path]], List[int], List[List[Path]], List[int], List[List[Path]], List[int]]:
    """Session-aware stratified split preserving class balance.

    Each clip (recording) is assigned to exactly one split — clips are never
    split across train/val/test, preventing data leakage.
    """
    rng = np.random.default_rng(seed)

    label_to_indices: Dict[int, List[int]] = {}
    for i, label in enumerate(labels):
        label_to_indices.setdefault(label, []).append(i)

    train_idx, val_idx, test_idx = [], [], []

    for label, indices in label_to_indices.items():
        rng.shuffle(indices)
        n = len(indices)
        n_val = max(1, round(n * val_ratio))
        n_test = max(1, round(n * test_ratio))
        n_val = min(n_val, n)
        n_test = min(n_test, max(0, n - n_val))

        val_idx.extend(indices[:n_val])
        test_idx.extend(indices[n_val:n_val + n_test])
        train_idx.extend(indices[n_val + n_test:])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    def _get(idx_list):
        return [clips[i] for i in idx_list], [labels[i] for i in idx_list]

    train_clips, train_labels = _get(train_idx)
    val_clips, val_labels = _get(val_idx)
    test_clips, test_labels = _get(test_idx)

    return train_clips, train_labels, val_clips, val_labels, test_clips, test_labels


# ---------------------------------------------------------------------------
# Sequence preprocessing
# ---------------------------------------------------------------------------

def preprocess_sequence(frame_paths: List[Path], seq_len: int = SEQ_LEN) -> np.ndarray:
    """Load, resize, normalise and pad a clip of mouth-crop frames.

    Returns a ``(seq_len, IMG_H, IMG_W, IMG_C)`` float32 array in [0, 1].
    Shorter clips are zero-padded at the end; longer clips are truncated
    to the most recent ``seq_len`` frames.
    """
    frames: list[np.ndarray] = []
    for path in frame_paths:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
        frames.append(img.astype(np.float32) / 255.0)

    if not frames:
        return np.zeros((seq_len, IMG_H, IMG_W, IMG_C), dtype=np.float32)

    # Truncate to most recent seq_len frames
    if len(frames) > seq_len:
        frames = frames[-seq_len:]

    # Pad with zeros
    if len(frames) < seq_len:
        pad = np.zeros((seq_len - len(frames), IMG_H, IMG_W, IMG_C), dtype=np.float32)
        frames_arr = np.array(frames, dtype=np.float32)[..., np.newaxis]
        frames_arr = np.concatenate([frames_arr, pad], axis=0)
    else:
        frames_arr = np.array(frames, dtype=np.float32)[..., np.newaxis]

    return frames_arr


def build_dataset(
    clips: List[List[Path]],
    labels: List[int],
    batch_size: int = 32,
    augment: bool = False,
) -> tf.data.Dataset:
    """Lazy tf.data pipeline: parallel decode + cache + batch + prefetch.

    Each clip is decoded on the fly by worker threads and cached so each
    epoch replays decoded tensors instead of re-reading JPEGs.
    """
    clip_strs = [json.dumps([str(p) for p in clip]) for clip in clips]
    labels_arr = np.array(labels, dtype=np.int64)

    def _load_py(clip_json_bytes: bytes) -> np.ndarray:
        paths = [Path(p) for p in json.loads(clip_json_bytes.decode("utf-8"))]
        return preprocess_sequence(paths)

    def _load(clip_json: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        seq = tf.numpy_function(_load_py, [clip_json], tf.float32)
        seq.set_shape((SEQ_LEN, IMG_H, IMG_W, IMG_C))
        return seq, label

    dataset = tf.data.Dataset.from_tensor_slices((clip_strs, labels_arr))
    dataset = dataset.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.cache()

    if augment:
        dataset = dataset.shuffle(buffer_size=min(len(clips), 4096))

    dataset = dataset.batch(batch_size, drop_remainder=False)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


# ---------------------------------------------------------------------------
# Model building (3D CNN)
# ---------------------------------------------------------------------------

def build_custom_model(num_classes: int) -> tf.keras.Model:
    """Build the mouth-label classifier (3D CNN, SEQ_LEN x 46 x 140 x 1 input).

    A lightweight 3D CNN that processes the whole clip as a single tensor,
    capturing both spatial (mouth shape) and temporal (lip motion) features.
    """
    model = tf.keras.Sequential(name="mouth_label_classifier")

    model.add(tf.keras.layers.Input(shape=(SEQ_LEN, IMG_H, IMG_W, IMG_C)))
    model.add(tf.keras.layers.Conv3D(32, (3, 3, 3), activation="relu", padding="same", name="conv3d_1"))
    model.add(tf.keras.layers.MaxPooling3D((1, 2, 2), name="maxpool3d_1"))
    model.add(tf.keras.layers.Conv3D(64, (3, 3, 3), activation="relu", padding="same", name="conv3d_2"))
    model.add(tf.keras.layers.MaxPooling3D((1, 2, 2), name="maxpool3d_2"))
    model.add(tf.keras.layers.Conv3D(128, (3, 3, 3), activation="relu", padding="same", name="conv3d_3"))
    model.add(tf.keras.layers.MaxPooling3D((1, 2, 2), name="maxpool3d_3"))
    model.add(tf.keras.layers.GlobalAveragePooling3D(name="gap3d"))
    model.add(tf.keras.layers.Dense(128, activation="relu", name="dense_128"))
    model.add(tf.keras.layers.Dropout(0.5, name="dropout"))
    model.add(tf.keras.layers.Dense(num_classes, activation="softmax", name="output"))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["sparse_categorical_accuracy"],
    )

    return model


# ---------------------------------------------------------------------------
# Per-label metrics generation
# ---------------------------------------------------------------------------

def compute_per_label_metrics(
    model: tf.keras.Model,
    val_clips: List[List[Path]],
    val_labels: List[int],
    label_names: List[str],
    train_labels: List[int],
) -> List[Dict[str, Any]]:
    """Compute per-label precision, recall, F1, accuracy, and confidence.

    Returns
    -------
    List of dicts, one per label, in the format expected by the UI.
    """
    # Compute predictions for validation set (3D CNN — one forward pass per clip)
    val_sequences = np.array([preprocess_sequence(clip) for clip in val_clips], dtype=np.float32)
    predictions = model.predict(val_sequences, verbose=0)
    pred_labels = np.argmax(predictions, axis=1)
    pred_confidences = np.max(predictions, axis=1)

    # Count training samples per label
    train_counts = {}
    for label in train_labels:
        train_counts[label] = train_counts.get(label, 0) + 1

    # Per-label metrics
    num_classes = len(label_names)
    per_label = []

    for label_idx, label_name in enumerate(label_names):
        # True samples for this label in validation set
        mask = np.array(val_labels) == label_idx
        n_val = int(mask.sum())
        n_train = train_counts.get(label_idx, 0)

        if n_val == 0:
            per_label.append({
                "Label": label_name,
                "Dataset samples": n_train + n_val,
                "Validation samples": 0,
                "Validation accuracy (%)": 0.0,
                "Average confidence (%)": 0.0,
                "Precision": 0.0,
                "Recall": 0.0,
                "F1 Score": 0.0,
            })
            continue

        # TP, FP, FN
        tp = int(((pred_labels == label_idx) & mask).sum())
        fp = int(((pred_labels == label_idx) & ~mask).sum())
        fn = int(((pred_labels != label_idx) & mask).sum())

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)
        accuracy = tp / max(n_val, 1)

        # Average confidence for correct predictions of this class
        correct_mask = (pred_labels == label_idx) & mask
        avg_conf = float(pred_confidences[correct_mask].mean()) * 100 if correct_mask.sum() > 0 else accuracy * 100

        per_label.append({
            "Label": label_name,
            "Dataset samples": n_train + n_val,
            "Validation samples": n_val,
            "Validation accuracy (%)": round(accuracy * 100, 1),
            "Average confidence (%)": round(avg_conf, 1),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1 Score": round(f1, 4),
        })

    return per_label


def compute_confusion_matrix(
    pred_labels: np.ndarray,
    true_labels: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Compute confusion matrix."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(true_labels, pred_labels):
        cm[t, p] += 1
    return cm


# ---------------------------------------------------------------------------
# Main training pipeline
# ---------------------------------------------------------------------------

def run_custom_training_pipeline(
    dataset_path: Path,
    epochs: int = 50,
    batch_size: int = 32,
    resume: bool = True,
    generate_report: bool = True,
) -> Dict[str, Any]:
    """Run the full custom classifier training pipeline.

    This is called when ``--mode custom`` is used (the default).
    """
    start_time = time.monotonic()
    models_dir = dataset_path.parent / "models"

    # GPU / mixed-precision / XLA environment (no-op on CPU).
    gpu_count = setup_tf(enable_mixed_precision=True, enable_xla=True)
    gpu_mon = GPUMemoryMonitor()
    gpu_mon.reset()
    log.info("  Devices: %d GPU(s) | dtype: %s | XLA: enabled",
             gpu_count, "mixed_float16" if gpu_count else "float32")

    # ------------------------------------------------------------------
    # 1. Scan dataset
    # ------------------------------------------------------------------
    log.info("=" * 72)
    log.info("  CUSTOM CLASSIFIER TRAINING PIPELINE")
    log.info("=" * 72)
    log.info("  Dataset: %s", dataset_path)

    all_paths, all_labels, label_names = scan_image_dataset(dataset_path)
    if not all_paths:
        raise ValueError(f"No images found in {dataset_path}. Add label folders with images.")

    num_classes = len(label_names)
    total_samples = len(all_paths)
    log.info("  Classes: %d  |  Samples: %d", num_classes, total_samples)
    log.info("  Labels: %s", label_names)

    # Per-class counts
    for i, name in enumerate(label_names):
        count = all_labels.count(i)
        log.info("    %-20s %5d samples", name, count)
    log.info("=" * 72)

    # ------------------------------------------------------------------
    # 2. Stratified split
    # ------------------------------------------------------------------
    log.info("")
    log.info("  STAGE 1: Label-based Stratified Split")
    log.info("-" * 72)

    train_paths, train_labels, val_paths, val_labels, test_paths, test_labels = \
        stratified_split(all_paths, all_labels, seed=42)

    log.info("  Train: %d  |  Val: %d  |  Test: %d", len(train_paths), len(val_paths), len(test_paths))

    # Build datasets
    train_ds = build_dataset(train_paths, train_labels, batch_size, augment=True)
    val_ds = build_dataset(val_paths, val_labels, batch_size, augment=False)
    test_ds = build_dataset(test_paths, test_labels, batch_size, augment=False)

    # ------------------------------------------------------------------
    # 3. Build model
    # ------------------------------------------------------------------
    log.info("")
    log.info("  STAGE 2: Model Construction")
    log.info("-" * 72)

    model = build_custom_model(num_classes)

    # Print model summary
    string_list: list[str] = []
    model.summary(print_fn=lambda s: string_list.append(s))
    for line in string_list:
        log.info("  %s", line)

    total_params = model.count_params()
    log.info("  Total Parameters: %s", f"{total_params:,}")

    # Resume (only if class count matches)
    best_model_path = models_dir / "mouth_label_classifier.keras"
    if resume and best_model_path.exists():
        try:
            old_model = tf.keras.models.load_model(str(best_model_path))
            old_classes = old_model.output_shape[-1]
            if old_classes == num_classes:
                model = old_model
                log.info("  Resumed from: %s (%d classes match)", best_model_path, num_classes)
            else:
                log.info("  Class count changed (%d -> %d), rebuilding model", old_classes, num_classes)
                model = build_custom_model(num_classes)
        except Exception as exc:
            log.warning("  Could not resume: %s", exc)
            model = build_custom_model(num_classes)

    # ------------------------------------------------------------------
    # 4. Train
    # ------------------------------------------------------------------
    log.info("")
    log.info("=" * 72)
    log.info("  TRAINING PHASE")
    log.info("=" * 72)

    tensorboard_dir = (dataset_path.parent / "logs" / "custom"
                       / datetime.now().strftime("%Y%m%d_%H%M%S"))
    tensorboard_dir.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=12, restore_best_weights=True, verbose=0,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=6, min_lr=1e-6, verbose=0,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            str(best_model_path), monitor="val_sparse_categorical_accuracy",
            mode="max", save_best_only=True, verbose=0,
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=str(tensorboard_dir), histogram_freq=0, write_graph=False,
        ),
        tf.keras.callbacks.CSVLogger(
            str(tensorboard_dir / "training_log.csv"), append=False,
        ),
        gpu_mon,  # samples + tracks peak GPU memory per epoch
    ]

    train_start = time.monotonic()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=0,
    )
    train_duration = time.monotonic() - train_start

    # Extract metrics
    hist = history.history
    train_acc = float(max(hist.get("sparse_categorical_accuracy", [0])))
    val_acc = float(max(hist.get("val_sparse_categorical_accuracy", [0])))
    best_epoch = int(np.argmax(hist.get("val_sparse_categorical_accuracy", [0]))) + 1

    log.info("")
    log.info("  TRAINING COMPLETE")
    log.info("  Duration: %s", str(timedelta(seconds=int(train_duration))))
    log.info("  Best epoch: %d", best_epoch)
    log.info("  Training accuracy: %.4f", train_acc)
    log.info("  Validation accuracy: %.4f", val_acc)

    # ------------------------------------------------------------------
    # 5. Save artifacts
    # ------------------------------------------------------------------
    log.info("")
    log.info("  STAGE 3: Saving Artefacts")
    log.info("-" * 72)

    # Labels
    save_json(label_names, models_dir / "mouth_label_labels.json")
    log.info("  Labels: %s", models_dir / "mouth_label_labels.json")

    # History
    clean_history = {k: [float(v) for v in vals] for k, vals in hist.items()}
    save_json(clean_history, models_dir / "mouth_label_history.json")
    log.info("  History: %s", models_dir / "mouth_label_history.json")

    # Save last model
    model.save(str(models_dir / "mouth_label_classifier.keras"))

    # ------------------------------------------------------------------
    # 6. Evaluate test set — per-label metrics
    # ------------------------------------------------------------------
    log.info("")
    log.info("  STAGE 4: Test Set Evaluation")
    log.info("-" * 72)

    # Evaluate on test set (3D CNN — one forward pass per clip)
    test_sequences = np.array([preprocess_sequence(clip) for clip in test_paths], dtype=np.float32)
    test_preds = model.predict(test_sequences, verbose=0)
    test_pred_labels = np.argmax(test_preds, axis=1)
    test_true_labels = np.array(test_labels, dtype=np.int64)

    # Overall accuracy
    test_acc = float((test_pred_labels == test_true_labels).mean())
    log.info("  Test accuracy: %.4f", test_acc)

    # Per-label metrics (using validation split for UI compatibility)
    per_label = compute_per_label_metrics(model, val_paths, val_labels, label_names, train_labels)

    # Save per-label metrics (both locations for UI compatibility)
    reports_dir = dataset_path.parent / "reports"
    reports_dir.mkdir(exist_ok=True)

    save_json(per_label, models_dir / "per_label_metrics.json")
    save_json(per_label, reports_dir / "per_label_metrics.json")
    log.info("  Per-label metrics saved")

    # Confusion matrix (test set)
    cm = compute_confusion_matrix(test_pred_labels, test_true_labels, num_classes)
    np.save(str(reports_dir / "confusion_matrix.npy"), cm)

    # Classification report
    report = _build_classification_report(cm, label_names, test_acc)
    save_json(report, reports_dir / "classification_report.json")

    # Misclassified sample gallery — save the first frame of each misclassified clip
    misclassified_dir = reports_dir / "misclassified"
    misclassified_dir.mkdir(parents=True, exist_ok=True)
    misclist: List[Dict[str, Any]] = []
    for i in range(len(test_paths)):
        if int(test_pred_labels[i]) == int(test_true_labels[i]):
            continue
        # Save the first frame of the misclassified clip as a representative image
        if test_paths[i]:
            src_img = cv2.imread(str(test_paths[i][0]))
            if src_img is not None:
                fname = (f"{label_names[int(test_true_labels[i])]}_as_"
                         f"{label_names[int(test_pred_labels[i])]}_{test_paths[i][0].stem}.jpg")
                cv2.imwrite(str(misclassified_dir / fname), src_img)
                misclist.append({
                    "file": fname,
                    "true": label_names[int(test_true_labels[i])],
                    "predicted": label_names[int(test_pred_labels[i])],
                    "source": str(test_paths[i][0]),
                })
    save_json(misclist, reports_dir / "misclassified.json")
    log.info("  Misclassified gallery: %d samples -> %s", len(misclist), misclassified_dir)

    # ------------------------------------------------------------------
    # 7. Print summary
    # ------------------------------------------------------------------
    _print_per_label_summary(per_label, label_names, cm)

    # ------------------------------------------------------------------
    # 8. Training curves
    # ------------------------------------------------------------------
    log.info("")
    log.info("  STAGE 5: Generating Plots")
    log.info("-" * 72)

    plots_dir = dataset_path.parent / "plots"
    plots_dir.mkdir(exist_ok=True)

    _plot_training_history(clean_history, plots_dir)
    _plot_confusion_matrix(cm, label_names, plots_dir / "confusion_matrix.png")
    _plot_per_label_metrics(per_label, plots_dir / "per_label_metrics.png")

    # ------------------------------------------------------------------
    # 9. Final summary
    # ------------------------------------------------------------------
    total_time = time.monotonic() - start_time
    log.info("")
    log.info("=" * 72)
    log.info("  TRAINING COMPLETE")
    log.info("=" * 72)
    log.info("  Dataset: %s", dataset_path)
    log.info("  Classes: %d  |  Total samples: %d", num_classes, total_samples)
    log.info("  Epochs: %d  |  Best epoch: %d", len(hist.get("loss", [])), best_epoch)
    log.info("  Train acc: %.4f  |  Val acc: %.4f  |  Test acc: %.4f", train_acc, val_acc, test_acc)
    log.info("  Duration: %s", str(timedelta(seconds=int(train_duration))))
    log.info("  Total time: %s", str(timedelta(seconds=int(total_time))))
    log.info("  Peak GPU memory: %.0f MB (delta vs baseline)", gpu_mon.peak_delta_mb())
    log.info("  Best model: %s", best_model_path)
    log.info("=" * 72)

    return {
        "model": model,
        "history": clean_history,
        "per_label_metrics": per_label,
        "test_accuracy": test_acc,
        "training_duration_seconds": train_duration,
        "gpu_peak_memory_mb": round(gpu_mon.peak_delta_mb(), 1),
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_classification_report(cm, label_names, accuracy):
    """Build a classification report dict from confusion matrix."""
    num_classes = len(label_names)
    per_class = {}
    macro_p, macro_r, macro_f1 = 0.0, 0.0, 0.0
    total_support = cm.sum()

    for i, name in enumerate(label_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        support = int(cm[i, :].sum())

        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-8)

        per_class[name] = {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1_score": round(float(f1), 4),
            "support": support,
        }
        macro_p += p
        macro_r += r
        macro_f1 += f1

    return {
        "per_class": per_class,
        "macro_avg": {
            "precision": round(macro_p / max(num_classes, 1), 4),
            "recall": round(macro_r / max(num_classes, 1), 4),
            "f1_score": round(macro_f1 / max(num_classes, 1), 4),
        },
        "accuracy": round(accuracy, 4),
    }


def _print_per_label_summary(per_label, label_names, cm):
    """Print the per-label evaluation summary."""
    log.info("")
    log.info("=" * 90)
    log.info("  PER-LABEL EVALUATION SUMMARY")
    log.info("=" * 90)
    log.info("  %-15s %10s %10s %8s %8s %8s %8s %8s %8s",
             "Label", "Train", "Val", "Correct", "Wrong", "Acc%", "Prec", "Rec", "F1")
    log.info("  " + "-" * 88)

    for i, name in enumerate(label_names):
        row = per_label[i]
        correct = cm[i, i]
        wrong = cm[i, :].sum() - correct
        acc = row.get("Validation accuracy (%)", 0.0)
        prec = row.get("Precision", 0.0)
        rec = row.get("Recall", 0.0)
        f1 = row.get("F1 Score", 0.0)
        train_n = row.get("Dataset samples", 0) - row.get("Validation samples", 0)
        val_n = row.get("Validation samples", 0)
        log.info("  %-15s %10d %10d %8d %8d %7.1f%% %8.4f %8.4f %8.4f",
                 name, train_n, val_n, correct, wrong, acc, prec, rec, f1)

    log.info("  " + "-" * 88)
    total = cm.sum()
    trace = int(np.trace(cm))
    log.info("  %-15s %10s %10s %8d %8d %7.1f%%",
             "TOTAL", "", "", trace, total - trace, trace / max(total, 1) * 100)
    log.info("=" * 90)


def _plot_training_history(history, save_dir):
    """Generate training curves."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    save_dir.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(next(iter(history.values()))) + 1)

    # Accuracy
    if "sparse_categorical_accuracy" in history:
        fig, ax = plt.subplots(figsize=(8, 5))
        acc_key = "sparse_categorical_accuracy"
        ax.plot(epochs, history[acc_key], "b-", label="Training Accuracy", linewidth=1.5)
        if "val_" + acc_key in history:
            ax.plot(epochs, history["val_" + acc_key], "r-", label="Validation Accuracy", linewidth=1.5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_title("Training & Validation Accuracy")
        ax.set_ylim(0, 1.05)
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(save_dir / "accuracy_curve.png", dpi=150)
        plt.close(fig)

    # Loss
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
        fig.savefig(save_dir / "loss_curve.png", dpi=150)
        plt.close(fig)

    # Overview
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    if "sparse_categorical_accuracy" in history:
        acc_key = "sparse_categorical_accuracy"
        axes[0].plot(epochs, history[acc_key], "b-", label="Train", linewidth=1.2)
        if "val_" + acc_key in history:
            axes[0].plot(epochs, history["val_" + acc_key], "r-", label="Val", linewidth=1.2)
        axes[0].set_title("Accuracy")
        axes[0].legend()
        axes[0].grid(alpha=0.3)
    if "loss" in history:
        axes[1].plot(epochs, history["loss"], "b-", label="Train", linewidth=1.2)
        if "val_loss" in history:
            axes[1].plot(epochs, history["val_loss"], "r-", label="Val", linewidth=1.2)
        axes[1].set_title("Loss")
        axes[1].legend()
        axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_dir / "training_overview.png", dpi=150)
    plt.close(fig)
    log.info("  Training plots saved: %s", save_dir)


def _plot_confusion_matrix(cm, labels, save_path):
    """Plot confusion matrix heatmap."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True).clip(min=1e-8)
    matrix_norm = np.nan_to_num(matrix_norm, 0.0)

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.2), max(7, len(labels) * 1.0)))
    im = ax.imshow(matrix_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)

    for i in range(len(labels)):
        for j in range(len(labels)):
            val = cm[i, j]
            norm_val = matrix_norm[i, j]
            colour = "white" if norm_val > 0.6 else "black"
            ax.text(j, i, str(val), ha="center", va="center", fontsize=8, color=colour)

    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("  Confusion matrix saved: %s", save_path)


def _plot_per_label_metrics(per_label, save_path):
    """Plot per-label accuracy and confidence."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [row["Label"] for row in per_label]
    accs = [row.get("Validation accuracy (%)", 0) for row in per_label]
    confs = [row.get("Average confidence (%)", 0) for row in per_label]

    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 0.8), 4))
    positions = np.arange(len(labels))
    ax.bar(positions - 0.2, accs, width=0.4, label="Validation accuracy")
    ax.bar(positions + 0.2, confs, width=0.4, label="Average confidence")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("Percent")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    log.info("  Per-label plot saved: %s", save_path)
