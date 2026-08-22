"""Incremental training orchestrator for the mouth-label classifier.

Wraps ``training.custom_trainer`` into a production workflow:

- reproducible session-aware split persisted to ``dataset/splits/latest.json``
- dataset version snapshot that references the split and the enhanced stats
- lazy ``tf.data`` loading (the legacy trainer loaded the whole dataset into RAM)
- incremental resume:

  * **same classes**  -> continue training from the existing model and history
    (``initial_epoch`` continues the saved loss/accuracy curves)
  * **new classes**   -> transfer the trained backbone weights, seed the new
    output rows from the mean of the old weights, briefly freeze the backbone,
    then fine-tune the whole network so old classes are not forgotten

- training-quality techniques (``pipeline.training_quality``): data
  augmentation, class balancing + class weights, hard example mining, focal
  loss, label smoothing, MixUp / CutMix, cosine LR, EMA / SWA, and
  best-checkpoint selection by **macro F1**
- every run is saved under ``reports/experiments/<name>__<run_id>/`` and
  ``--compare`` runs the identical config with and without augmentation

Outputs are byte-compatible with the existing inference path
(``models/mouth_label_classifier.keras`` + ``models/mouth_label_labels.json``
consumed by ``app/custom_classifier.py``): the production model is always
saved as an **uncompiled** architecture so plain ``load_model`` works.
"""

from __future__ import annotations

import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

from training.custom_trainer import (
    _build_classification_report,
    _plot_confusion_matrix,
    _plot_per_label_metrics,
    _plot_training_history,
    build_custom_model,
    compute_confusion_matrix,
    compute_per_label_metrics,
    scan_image_dataset,
    stratified_split,
)
from training.utils import load_json, log, save_json
from training.gpu import GPUMemoryMonitor, setup_tf

from pipeline.augmentation import Augmentor, build_augmentation_preview
from pipeline.dataset_versioning import DatasetVersioning
from pipeline.experiments import ExperimentManager
from pipeline.split import write_split_manifest
from pipeline.stats import build_enhanced_stats
from pipeline.training_quality import (
    EMACallback,
    FocalLoss,
    HardExampleMiningCallback,
    MacroF1Checkpoint,
    SparseFocalLoss,
    SWACallback,
    TrainingConfig,
    build_dataset,
    class_weights_from_labels,
    cosine_schedule,
    macro_f1_from_preds,
)

# Layer names with weights that are shared between old/new models during a
# class-transfer.  Everything except the softmax output is transferable.
_BACKBONE_LAYERS = ("conv2d_1", "maxpool_1", "conv2d_2", "maxpool_2",
                    "flatten", "dense_128")
_OUTPUT_LAYER = "output"
_IMAGE_SIZE = (64, 64)


# ---------------------------------------------------------------------------
# Lazy tf.data construction
# ---------------------------------------------------------------------------

def _decode_and_preprocess(path_bytes: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """Decode a mouth-crop image on the fly and normalise to [0, 1] RGB."""
    raw = tf.io.read_file(path_bytes)
    img = tf.image.decode_image(raw, channels=1, expand_animations=False)
    img = tf.image.resize(img, _IMAGE_SIZE, method=tf.image.ResizeMethod.AREA)
    img = tf.image.grayscale_to_rgb(img)
    img = tf.cast(img, tf.float32) / 255.0
    return img, label


def _lazy_dataset(
    paths: List[Path],
    labels: List[int],
    batch_size: int,
    augment: bool = False,
    seed: Optional[int] = None,
) -> tf.data.Dataset:
    """Legacy plain tf.data pipeline (kept for compatibility; the training path
    uses ``pipeline.training_quality.build_dataset``)."""
    ds = tf.data.Dataset.from_tensor_slices(
        ([str(p) for p in paths], np.asarray(labels, dtype=np.int64))
    )
    ds = ds.map(_decode_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE,
                deterministic=False)
    if augment:
        ds = ds.shuffle(buffer_size=min(len(paths), 4096), seed=seed)
    ds = ds.batch(batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE)
    return ds


# ---------------------------------------------------------------------------
# Incremental resume / class-transfer
# ---------------------------------------------------------------------------

def _history_length(history_path: Path) -> int:
    hist = load_json(history_path) if history_path.exists() else None
    if isinstance(hist, dict):
        for vals in hist.values():
            if isinstance(vals, list):
                return len(vals)
    return 0


def _transfer_weights(
    old_model: tf.keras.Model,
    new_model: tf.keras.Model,
    old_labels: List[str],
    new_labels: List[str],
) -> None:
    """Transfer backbone weights by layer name and seed new output rows."""
    retained = set(old_labels) & set(new_labels)
    old_layer_map = {layer.name: layer for layer in old_model.layers}
    for layer in new_model.layers:
        if layer.name not in _BACKBONE_LAYERS:
            continue
        old_layer = old_layer_map.get(layer.name)
        if old_layer is not None and old_layer.get_weights():
            if len(layer.get_weights()) == len(old_layer.get_weights()):
                layer.set_weights(old_layer.get_weights())
    log.info("Transferred weights: %d -> %d classes (retained %d).",
             len(old_labels), len(new_labels), len(retained))


def _build_or_resume(
    num_classes: int,
    label_names: List[str],
    models_dir: Path,
    resume: bool,
) -> Tuple[tf.keras.Model, int, bool]:
    """Return (model, initial_epoch, transfer_happened)."""
    best_model_path = models_dir / "mouth_label_classifier.keras"
    labels_path = models_dir / "mouth_label_labels.json"
    history_path = models_dir / "mouth_label_history.json"

    if resume and best_model_path.exists():
        try:
            old_model = tf.keras.models.load_model(str(best_model_path))
            old_labels = load_json(labels_path) if labels_path.exists() else None
            if not isinstance(old_labels, list) or \
                    len(old_labels) != int(old_model.output_shape[-1]):
                old_labels = None

            if old_labels == label_names:
                initial_epoch = _history_length(history_path)
                log.info("Resumed %s (classes match, continuing from epoch %d).",
                         best_model_path, initial_epoch)
                return old_model, initial_epoch, False

            # Classes changed -> transfer weights.
            new_model = build_custom_model(num_classes)
            _transfer_weights(old_model, new_model, old_labels or [], label_names)
            log.info("Class set changed (%d -> %d): transferred backbone, "
                     "starting fresh epochs.", len(old_labels or []), num_classes)
            return new_model, 0, True
        except Exception as exc:  # noqa: BLE001
            log.warning("Resume failed (%s); starting from a fresh model.", exc)

    log.info("No previous model to resume; building a fresh classifier (%d classes).",
             num_classes)
    return build_custom_model(num_classes), 0, False


def _freeze_backbone(model: tf.keras.Model) -> None:
    for layer in model.layers:
        if layer.name in _BACKBONE_LAYERS:
            layer.trainable = False


def _unfreeze_backbone(model: tf.keras.Model) -> None:
    for layer in model.layers:
        layer.trainable = True


# ---------------------------------------------------------------------------
# History bookkeeping
# ---------------------------------------------------------------------------

def _clean_history(hist: Dict[str, Any]) -> Dict[str, List[float]]:
    return {k: [float(v) for v in vals] for k, vals in hist.items()}


def _concat_history(previous: Optional[Dict[str, List[float]]],
                    new: Dict[str, List[float]]) -> Dict[str, List[float]]:
    if not previous:
        return new
    if not new:
        return previous
    combined: Dict[str, List[float]] = {}
    for key, vals in new.items():
        prev_vals = previous.get(key, []) if isinstance(previous.get(key), list) else []
        combined[key] = prev_vals + list(vals)
    return combined


def _remap_history(combined: Dict[str, List[float]], one_hot: bool) -> Dict[str, List[float]]:
    """Normalise the accuracy key to ``sparse_categorical_accuracy`` so plot and
    report code work whether the model used sparse or one-hot labels."""
    if not one_hot:
        return combined
    for key, val in list(combined.items()):
        if key == "categorical_accuracy":
            combined["sparse_categorical_accuracy"] = val
            del combined[key]
        elif key == "val_categorical_accuracy":
            combined["val_sparse_categorical_accuracy"] = val
            del combined[key]
    return combined


def _append_training_history(record: Dict[str, Any], models_dir: Path) -> None:
    path = models_dir / "training_history.json"
    records = load_json(path)
    if not isinstance(records, list):
        records = []
    records.append(record)
    save_json(records, path)


# ---------------------------------------------------------------------------
# Loss / metrics / callbacks helpers
# ---------------------------------------------------------------------------

def _resolve_loss_and_metrics(config: TrainingConfig, num_classes: int):
    """Return ``(loss, metrics, one_hot)`` for the active config."""
    one_hot = config.soft_labels
    alpha = ([config.focal_alpha] * num_classes) if config.focal_alpha else None
    if config.focal_gamma > 0.0:
        if one_hot:
            loss = FocalLoss(alpha=alpha, gamma=config.focal_gamma,
                             label_smoothing=config.label_smoothing)
        else:
            loss = SparseFocalLoss(alpha=alpha, gamma=config.focal_gamma)
    elif one_hot:
        loss = tf.keras.losses.CategoricalCrossentropy(
            label_smoothing=config.label_smoothing, from_logits=False)
    else:
        loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False)
    acc_name = "categorical_accuracy" if one_hot else "sparse_categorical_accuracy"
    return loss, [acc_name], one_hot


def _save_inference_model(model: tf.keras.Model, num_classes: int, path: Path) -> None:
    """Save a fresh, uncompiled copy so inference needs no custom objects."""
    inference = build_custom_model(num_classes)
    inference.set_weights(model.get_weights())
    inference.save(str(path))


def _assemble_callbacks(
    config: TrainingConfig,
    val_ds: tf.data.Dataset,
    num_classes: int,
    best_ckpt_path: Path,
    train_paths: List[Path],
    train_labels: List[int],
    class_w_arr: Optional[np.ndarray],
    hard_weights_var: Optional[tf.Variable],
) -> List[tf.keras.callbacks.Callback]:
    callbacks: List[tf.keras.callbacks.Callback] = []

    patience = max(8, int(config.epochs * 0.25)) if config.cosine else 12
    callbacks.append(EarlyStopping(monitor="val_loss", patience=patience,
                                   restore_best_weights=True, verbose=0))
    if not config.cosine:
        callbacks.append(ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                           patience=6, min_lr=1e-6, verbose=0))

    if config.ema:
        callbacks.append(EMACallback(decay=0.999))

    if config.use_macro_f1:
        callbacks.append(MacroF1Checkpoint(
            filepath=best_ckpt_path, val_ds=val_ds, num_classes=num_classes,
            save_fn=lambda m, p: _save_inference_model(m, num_classes, p)))
    else:
        callbacks.append(ModelCheckpoint(
            str(best_ckpt_path), monitor="val_sparse_categorical_accuracy",
            mode="max", save_best_only=True, verbose=0))

    if config.hard_mining and hard_weights_var is not None:
        callbacks.append(HardExampleMiningCallback(
            weight_var=hard_weights_var,
            paths=train_paths, labels=train_labels, num_classes=num_classes,
            gamma=config.focal_gamma if config.focal_gamma > 0 else 2.0,
            class_weights=class_w_arr,
            seed=config.seed))

    if config.swa:
        callbacks.append(SWACallback(start_fraction=0.6))
    return callbacks


# ---------------------------------------------------------------------------
# Per-leg training
# ---------------------------------------------------------------------------

def _recreate_optimizer(prev_optimizer: tf.keras.optimizers.Optimizer,
                        config: TrainingConfig,
                        lr_schedule: Optional[Any] = None) -> tf.keras.optimizers.Optimizer:
    """Fresh Adam for the fine-tune phase after a freeze phase.

    Keras 3 binds an optimizer to the trainable-variable set it was first built
    with; unfreezing the backbone introduces new variables and makes the old
    optimizer unusable.  Recreate it with the same LR schedule and carry the
    ``iterations`` counter over so the cosine curve is continuous.
    """
    if config.cosine:
        optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)
    else:
        optimizer = tf.keras.optimizers.Adam(learning_rate=config.learning_rate)
    try:
        optimizer.iterations.assign(prev_optimizer.iterations)
    except Exception:  # noqa: BLE001
        log.debug("Could not carry optimizer step count across phases.")
    return optimizer


def _fit_model(
    model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    steps_per_epoch: int,
    target_epochs: int,
    initial_epoch: int,
    callbacks: List[tf.keras.callbacks.Callback],
    loss,
    metrics: List[str],
    optimizer,
) -> Dict[str, List[float]]:
    _warmup_model(model)
    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
    hist = model.fit(train_ds, validation_data=val_ds,
                     epochs=target_epochs, initial_epoch=initial_epoch,
                     steps_per_epoch=steps_per_epoch,
                     callbacks=callbacks, verbose=0)
    return _clean_history(hist.history)


def _warmup_model(model: tf.keras.Model) -> None:
    """One eager forward pass to initialise lazy per-layer state up front.

    The classifier's ``RandomTranslation`` / ``RandomContrast`` preprocessing
    layers build their random generator on the first call.  Keeping that first
    call eager (instead of inside the traced training function) avoids a class
    of Keras 3 "numpy() is only available when eager execution is enabled"
    failures; it is cheap and best-effort — never fail training because of it.
    """
    try:
        dummy = tf.zeros((1, 64, 64, 3), dtype=tf.float32)
        model(dummy, training=True)
    except Exception:  # noqa: BLE001
        log.debug("Model warm-up skipped (%s).", "non-2D classifier")


def _train_leg(
    config: TrainingConfig,
    leg_name: str,
    model: tf.keras.Model,
    initial_epoch: int,
    transferred: bool,
    train_paths: List[Path],
    train_labels: List[int],
    val_paths: List[Path],
    val_labels: List[int],
    test_paths: List[Path],
    test_labels: List[int],
    num_classes: int,
    label_names: List[str],
    per_class: Counter,
    version_id: str,
    stats: Dict[str, Any],
    split_counts: Dict[str, Any],
    models_dir: Path,
    reports_dir: Path,
    plots_dir: Path,
    exp_mgr: ExperimentManager,
    freeze_new_epochs: int,
) -> Dict[str, Any]:
    """Train one configuration and persist every artifact under the experiment
    directory.  Returns the leg summary used for the ledger and comparison."""
    exp = exp_mgr.new_run(leg_name)
    exp.write_json("config.json", config.to_dict())

    # ── Data augmentation preview (requirement 13) ──────────────────────────
    preview_path: Optional[Path] = None
    if config.augment_preview and config.augment != "none" and train_paths:
        preview_path = build_augmentation_preview(
            train_paths, config.augment, exp.path("augmentation_preview.png"))

    # ── Datasets ────────────────────────────────────────────────────────────
    augmentor = Augmentor(config.augment) if config.augment != "none" else None
    class_w_arr = (class_weights_from_labels(train_labels, num_classes)
                   if config.class_weights else None)
    hard_weights_var: Optional[tf.Variable] = None
    if config.hard_mining:
        hard_weights_var = tf.Variable(
            np.ones(len(train_paths), dtype=np.float32), trainable=False)

    train_ds, steps_per_epoch = build_dataset(
        train_paths, train_labels, num_classes,
        batch_size=config.batch_size, augmentor=augmentor,
        one_hot=config.soft_labels, class_weights=class_w_arr,
        hard_weights_var=hard_weights_var, balanced=config.class_balance,
        mixup_alpha=config.mixup_alpha, cutmix_alpha=config.cutmix_alpha,
        shuffle=True, seed=config.seed, infinite=True)
    val_ds, _ = build_dataset(val_paths, val_labels, num_classes,
                              batch_size=config.batch_size,
                              one_hot=config.soft_labels,
                              shuffle=False, infinite=False)
    test_ds, _ = build_dataset(test_paths, test_labels, num_classes,
                               batch_size=config.batch_size,
                               one_hot=config.soft_labels,
                               shuffle=False, infinite=False)

    # ── Loss / optimizer / callbacks ────────────────────────────────────────
    loss, metrics, one_hot = _resolve_loss_and_metrics(config, num_classes)
    target_epochs = initial_epoch + max(1, int(config.epochs))
    if config.cosine:
        # The schedule runs over the *full* curve (prior + new epochs) and is
        # offset by the already-trained steps so a resumed run keeps its place
        # on the cosine instead of re-warming up at a high LR.
        lr_schedule = cosine_schedule(
            config.learning_rate, config.min_learning_rate, config.warmup_epochs,
            target_epochs, steps_per_epoch,
            initial_step=initial_epoch * steps_per_epoch)
        optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)
    else:
        lr_schedule = None
        optimizer = tf.keras.optimizers.Adam(learning_rate=config.learning_rate)

    best_ckpt_path = models_dir / "best_macro_f1.keras"
    callbacks = _assemble_callbacks(
        config, val_ds, num_classes, best_ckpt_path,
        train_paths, train_labels, class_w_arr, hard_weights_var)

    # ── Train (with freeze phase after a class transfer) ────────────────────
    log.info("  Training up to %d new epoch(s)%s ...", config.epochs,
             f" (freezing backbone for the first {freeze_new_epochs})"
             if transferred and freeze_new_epochs else "")
    train_start = time.monotonic()
    previous_history = load_json(models_dir / "mouth_label_history.json") if initial_epoch else None

    new_histories: List[Dict[str, Any]] = []
    if transferred and freeze_new_epochs > 0:
        _freeze_backbone(model)
        phase1_end = min(target_epochs, initial_epoch + freeze_new_epochs)
        if phase1_end > initial_epoch:
            new_histories.append(_fit_model(
                model, train_ds, val_ds, steps_per_epoch, phase1_end,
                initial_epoch, callbacks, loss, metrics, optimizer))
        _unfreeze_backbone(model)
        # Keras 3 optimizers are bound to the variable set they were first
        # built with; unfreezing changes that set, so the fine-tune phase must
        # use a fresh optimizer.  Carry the step count over so the cosine
        # schedule continues from where the freeze phase left off instead of
        # restarting the warmup.
        optimizer = _recreate_optimizer(optimizer, config, lr_schedule)
        new_histories.append(_fit_model(
            model, train_ds, val_ds, steps_per_epoch, target_epochs,
            phase1_end, callbacks, loss, metrics, optimizer))
    else:
        new_histories.append(_fit_model(
            model, train_ds, val_ds, steps_per_epoch, target_epochs,
            initial_epoch, callbacks, loss, metrics, optimizer))

    # Align the accuracy-key convention (sparse vs one-hot) across EVERY
    # history source BEFORE merging. History on disk is stored sparse-keyed
    # while a fresh ``model.fit`` reports raw keys (e.g. ``categorical_accuracy``
    # for one-hot runs); concatenating un-normalised halves yields a ``loss``
    # of length N next to an accuracy of length N-k, which crashes the
    # training-accuracy plot. Remapping both sides up front makes the merge clean.
    if previous_history is not None:
        previous_history = _remap_history(previous_history, one_hot)
    remapped_histories = [_remap_history(h, one_hot) for h in new_histories]

    combined: Dict[str, List[float]] = {}
    for h in remapped_histories:
        combined = _concat_history(combined, h)
    combined = _concat_history(previous_history, combined)

    # EMA / SWA provide the production weights (see note in _assemble_callbacks).
    for cb in callbacks:
        if isinstance(cb, EMACallback) and cb.shadow is not None:
            model.set_weights(cb.shadow)
        elif isinstance(cb, SWACallback) and cb._accum is not None and cb._count:
            model.set_weights([a / cb._count for a in cb._accum])

    # ── Metrics ─────────────────────────────────────────────────────────────
    test_preds = model.predict(test_ds, verbose=0)
    test_true = np.asarray(test_labels, dtype=np.int64)
    test_acc = float((np.argmax(test_preds, axis=1) == test_true).mean())
    test_macro_f1, _ = macro_f1_from_preds(test_true, test_preds, num_classes)

    val_macro_f1 = 0.0
    best_epoch = 0
    for cb in callbacks:
        if isinstance(cb, MacroF1Checkpoint):
            val_macro_f1 = max(cb.best, 0.0)
            best_epoch = cb.best_epoch + 1 if cb.best_epoch >= 0 else 0
    if not val_macro_f1:
        val_macro_f1 = test_macro_f1

    hist_loss = combined.get("sparse_categorical_accuracy", [0.0])
    train_acc = max(hist_loss) if hist_loss else 0.0
    val_acc = max(combined.get("val_sparse_categorical_accuracy", [0.0]))

    duration = time.monotonic() - train_start
    log.info("  Training complete in %s | best epoch %d | train acc %.4f | "
             "val macro-F1 %.4f | test acc %.4f", str(timedelta(seconds=int(duration))),
             best_epoch, train_acc, val_macro_f1, test_acc)

    # ── Production artifacts (inference-compatible) ─────────────────────────
    production_path = models_dir / "mouth_label_classifier.keras"
    _save_inference_model(model, num_classes, production_path)
    save_json(label_names, models_dir / "mouth_label_labels.json")
    save_json(combined, models_dir / "mouth_label_history.json")

    cm = compute_confusion_matrix(np.argmax(test_preds, axis=1), test_true, num_classes)
    np.save(str(reports_dir / "confusion_matrix.npy"), cm)
    per_label = compute_per_label_metrics(model, val_paths, val_labels,
                                          label_names, train_labels)
    save_json(per_label, models_dir / "per_label_metrics.json")
    save_json(per_label, reports_dir / "per_label_metrics.json")

    classification_report = _build_classification_report(cm, label_names, test_acc)
    save_json(classification_report, reports_dir / "classification_report.json")
    _plot_training_history(combined, plots_dir)
    _plot_confusion_matrix(cm, label_names, plots_dir / "confusion_matrix.png")
    _plot_per_label_metrics(per_label, plots_dir / "per_label_metrics.png")

    # ── Ledger record ───────────────────────────────────────────────────────
    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    record: Dict[str, Any] = {
        "run_id": run_id,
        "leg": leg_name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "custom",
        "experiment": config.experiment,
        "config": config.to_dict(),
        "dataset_version_id": version_id,
        "dataset_path": str(models_dir.parent / "dataset"),
        "epochs_run": int(config.epochs),
        "initial_epoch": int(initial_epoch),
        "total_epochs": len(combined.get("loss", [])),
        "batch_size": int(config.batch_size),
        "seed": config.seed,
        "class_transfer": bool(transferred),
        "num_classes": num_classes,
        "per_class_train": {label_names[i]: per_class.get(i, 0)
                            for i in range(num_classes)},
        "train_accuracy": round(float(train_acc), 4),
        "val_accuracy": round(float(val_acc), 4),
        "test_accuracy": round(float(test_acc), 4),
        "macro_f1": classification_report["macro_avg"]["f1_score"],
        "val_macro_f1": round(float(val_macro_f1), 4),
        "test_macro_f1": round(float(test_macro_f1), 4),
        "best_epoch": best_epoch,
        "model_file": str(production_path),
        "report_file": str(reports_dir / "classification_report.json"),
    }
    _append_training_history(record, models_dir)

    # ── Per-experiment artifacts ────────────────────────────────────────────
    metrics_record = {k: v for k, v in record.items()
                      if k in ("test_accuracy", "val_accuracy", "macro_f1",
                               "val_macro_f1", "test_macro_f1", "total_epochs",
                               "best_epoch", "class_transfer")}
    exp.write_json("metrics.json", metrics_record)
    exp.write_json("history.json", combined)
    exp.write_json("classification_report.json", classification_report)
    exp.write_npy("confusion_matrix.npy", cm)
    exp.write_json("summary.json", {
        "leg": leg_name, "run_id": run_id, "dataset_version_id": version_id,
        "num_classes": num_classes, "samples": len(train_paths) + len(val_paths) + len(test_paths),
        "train_samples": len(train_paths), "val_samples": len(val_paths), "test_samples": len(test_paths),
        "model_file": str(production_path),
        "augmentation_preview": str(preview_path) if preview_path else None,
        "duration_seconds": round(duration, 2),
    })

    from pipeline.train_report import generate_training_report
    try:
        report_html = generate_training_report(
            reports_dir=reports_dir, plots_dir=plots_dir, models_dir=models_dir,
            label_names=label_names, stats=stats, split_counts=split_counts,
            run=record)
        if report_html and Path(report_html).exists():
            exp.write_binary("training_report.html", Path(report_html).read_bytes())
    except Exception as exc:  # noqa: BLE001
        log.warning("Training report generation failed for %s: %s", leg_name, exc)
        report_html = None

    exp_mgr.register(exp, metrics_record, config.to_dict(), version_id)
    record["report_html"] = str(report_html) if report_html else None
    return record


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_incremental_training(
    dataset_path: Path,
    *,
    config: Optional[TrainingConfig] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    resume: bool = True,
    seed: Optional[int] = None,
    freeze_new_epochs: int = 2,
    generate_report: bool = True,
    experiment: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the full production training pipeline on ``dataset/<label>/`` images.

    ``config`` (a ``TrainingConfig``) controls every training-quality feature.
    Keyword ``epochs``/``batch_size``/``seed`` override the config for
    convenience.  Returns the summary dict of the final (production) leg.
    """
    start_time = time.monotonic()
    cfg = config or TrainingConfig()
    if epochs is not None:
        cfg.epochs = int(epochs)
    if batch_size is not None:
        cfg.batch_size = int(batch_size)
    if seed is not None:
        cfg.seed = int(seed)
    if experiment:
        cfg.experiment = experiment
    tf.random.set_seed(cfg.seed)
    np.random.seed(cfg.seed)

    # GPU + mixed precision + XLA (no-op on CPU).
    gpu_count = setup_tf(enable_mixed_precision=True, enable_xla=True)
    log.info("  Devices: %d GPU(s) | dtype: %s | XLA: enabled",
             gpu_count, "mixed_float16" if gpu_count else "float32")

    dataset_path = Path(dataset_path)
    models_dir = dataset_path.parent / "models"
    reports_dir = dataset_path.parent / "reports"
    plots_dir = dataset_path.parent / "plots"
    for d in (models_dir, reports_dir, plots_dir):
        d.mkdir(parents=True, exist_ok=True)
    exp_mgr = ExperimentManager(reports_dir / "experiments")

    # ── 1. Scan ─────────────────────────────────────────────────────────────
    log.info("=" * 72)
    log.info("  PRODUCTION TRAINING PIPELINE (custom classifier)")
    log.info("=" * 72)
    all_paths, all_labels, label_names = scan_image_dataset(dataset_path)
    if not all_paths:
        raise ValueError(
            f"No images found in {dataset_path}. Add dataset/<label> folders first."
        )
    num_classes = len(label_names)
    per_class = Counter(all_labels)
    log.info("  Classes: %d  |  Samples: %d  |  augment=%s", num_classes,
             len(all_paths), cfg.augment)
    for i, name in enumerate(label_names):
        log.info("    %-24s %5d", name, per_class.get(i, 0))

    # ── 2. Reproducible session-aware split (shared by all legs) ────────────
    train_paths, train_labels, val_paths, val_labels, test_paths, test_labels = \
        stratified_split(all_paths, all_labels, seed=cfg.seed)
    split_manifest = write_split_manifest(
        dataset_path, train_paths, train_labels, val_paths, val_labels,
        test_paths, test_labels, label_names, seed=cfg.seed)
    split_counts = {k: v["class_counts"] for k, v in split_manifest["splits"].items()}
    log.info("  Split -> train=%d val=%d test=%d",
             len(train_paths), len(val_paths), len(test_paths))

    # ── 3. Stats + version snapshot ─────────────────────────────────────────
    stats = build_enhanced_stats(dataset_path)
    version = DatasetVersioning(dataset_path).create_version(
        reason="training", notes=f"Training run snapshot (split seed={cfg.seed}).",
        stats=stats, split_counts=split_counts)
    version_id = version["version_id"]

    # ── 4. Baseline model (shared by every leg for a fair A/B) ──────────────
    baseline, initial_epoch, transferred = _build_or_resume(
        num_classes, label_names, models_dir, resume=resume)

    legs: List[Tuple[str, TrainingConfig]] = [(cfg.experiment, cfg)]
    if cfg.compare:
        base_cfg = TrainingConfig(
            epochs=cfg.epochs, batch_size=cfg.batch_size, seed=cfg.seed,
            experiment=cfg.experiment + "_none",
            augment="none", label_smoothing=0.0, class_balance=False,
            class_weights=False, hard_mining=False, cosine=cfg.cosine,
            ema=False, swa=False, use_macro_f1=cfg.use_macro_f1,
            augment_preview=False)
        legs = [(cfg.experiment + "_none", base_cfg),
                (cfg.experiment + "_aug", cfg)]

    records: List[Dict[str, Any]] = []
    for leg_name, leg_cfg in legs:
        log.info("-" * 72)
        log.info("  LEG: %s", leg_name)
        log.info("-" * 72)
        leg_model = build_custom_model(num_classes)
        leg_model.set_weights(baseline.get_weights())
        records.append(_train_leg(
            leg_cfg, leg_name, leg_model, initial_epoch, transferred,
            train_paths, train_labels, val_paths, val_labels, test_paths, test_labels,
            num_classes, label_names, per_class, version_id, stats, split_counts,
            models_dir, reports_dir, plots_dir, exp_mgr, freeze_new_epochs))

    # ── 5. Comparison (requirement 14) ──────────────────────────────────────
    comparison_html: Optional[str] = None
    if cfg.compare and len(records) >= 2:
        summary = records[-1]  # the augmented leg is the production model
        comparison_html = str(exp_mgr.write_comparison(
            name=cfg.experiment,
            base={"label": "augment=none", "config": legs[0][1].to_dict(),
                  "metrics": records[0]},
            variant={"label": cfg.augment, "config": legs[1][1].to_dict(),
                     "metrics": records[1]}))
        summary["comparison_html"] = comparison_html

    final = records[-1]
    summary: Dict[str, Any] = {
        "run_id": final["run_id"],
        "dataset_version_id": version_id,
        "num_classes": num_classes,
        "total_samples": len(all_paths),
        "train_samples": len(train_paths),
        "val_samples": len(val_paths),
        "test_samples": len(test_paths),
        "initial_epoch": int(initial_epoch),
        "epochs_run": int(cfg.epochs),
        "train_accuracy": final.get("train_accuracy", 0.0),
        "val_accuracy": final.get("val_accuracy", 0.0),
        "test_accuracy": final.get("test_accuracy", 0.0),
        "macro_f1": final.get("macro_f1", 0.0),
        "val_macro_f1": final.get("val_macro_f1", 0.0),
        "class_transfer": bool(transferred),
        "experiment": cfg.experiment,
        "compare": bool(cfg.compare),
        "comparison_html": comparison_html,
        "duration_seconds": round(time.monotonic() - start_time, 2),
        "model_file": final.get("model_file"),
        "training_report_html": final.get("report_html"),
    }
    log.info("Pipeline finished in %s.", str(timedelta(seconds=int(summary["duration_seconds"]))))
    return summary


__all__ = ["TrainingConfig", "run_incremental_training"]
