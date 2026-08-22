"""Training-quality building blocks for the mouth-label classifier.

Implements the techniques that improve generalization when different words share
similar mouth shapes and the data comes from a single speaker / environment:

- class balancing + automatic class weights
- hard example mining (loss-proportional resampling weights)
- focal loss, label smoothing
- MixUp / CutMix (soft labels)
- cosine learning-rate schedule (with warmup)
- exponential moving average (EMA) and stochastic weight averaging (SWA)
- best-checkpoint selection by macro F1 (not accuracy)
- a canonical ``TrainingConfig`` record so every run is reproducible

The inference contract is untouched: the production model is always saved as an
**uncompiled** architecture so ``tf.keras.models.load_model`` works without any
custom objects.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import tensorflow as tf

from training.utils import log

_IMAGE_SIZE = (64, 64)


# ---------------------------------------------------------------------------
# Decode helper (shared by all datasets)
# ---------------------------------------------------------------------------

def decode_crop_image(path_bytes: tf.Tensor) -> tf.Tensor:
    """Decode a mouth-crop file into a float32 RGB tensor in [0, 1] (64x64)."""
    raw = tf.io.read_file(path_bytes)
    img = tf.image.decode_image(raw, channels=1, expand_animations=False)
    img = tf.image.resize(img, _IMAGE_SIZE, method=tf.image.ResizeMethod.AREA)
    img = tf.image.grayscale_to_rgb(img)
    return tf.cast(img, tf.float32) / 255.0


# ---------------------------------------------------------------------------
# Class weighting (requirement 4)
# ---------------------------------------------------------------------------

def class_weights_from_labels(labels: Sequence[int], num_classes: int) -> np.ndarray:
    """Balanced per-class weights ``N / (C * count_c)`` normalised to mean 1.

    Minority classes get a higher weight; empty classes get 1.0.
    """
    labels = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.where(counts == 0, 1.0, counts)
    weights = len(labels) / (float(num_classes) * counts)
    weights = weights / weights.mean()
    return weights.astype(np.float32)


# ---------------------------------------------------------------------------
# Focal loss (requirement 5)
# ---------------------------------------------------------------------------

class FocalLoss(tf.keras.losses.Loss):
    """Focal loss for one-hot / soft (MixUp, CutMix) targets.

    ``loss = -alpha_t * (1 - p_t)^gamma * log(p_t)`` down-weights easy examples
    and focuses training on hard / confusing classes.
    """

    def __init__(
        self,
        alpha: Optional[Sequence[float]] = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
        from_logits: bool = False,
        name: str = "focal_loss",
    ) -> None:
        super().__init__(name=name)
        self.alpha = list(alpha) if alpha is not None else None
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        self.from_logits = from_logits

    def get_config(self) -> Dict[str, Any]:
        return {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "label_smoothing": self.label_smoothing,
            "from_logits": self.from_logits,
            "name": self.name,
        }

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        if self.from_logits:
            y_pred = tf.nn.softmax(y_pred)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        y_true = tf.cast(y_true, y_pred.dtype)
        if self.label_smoothing > 0.0:
            k = tf.cast(tf.shape(y_true)[-1], y_pred.dtype)
            y_true = y_true * (1.0 - self.label_smoothing) + self.label_smoothing / k
        p_t = tf.reduce_sum(y_true * y_pred, axis=-1)
        focal = tf.pow(1.0 - p_t, self.gamma)
        ce = -tf.reduce_sum(y_true * tf.math.log(y_pred), axis=-1)
        loss = focal * ce
        if self.alpha is not None:
            alpha_t = tf.reduce_sum(y_true * tf.constant(self.alpha, y_pred.dtype), axis=-1)
            loss = alpha_t * loss
        return loss


class SparseFocalLoss(tf.keras.losses.Loss):
    """Focal loss for integer (sparse) targets."""

    def __init__(
        self,
        alpha: Optional[Sequence[float]] = None,
        gamma: float = 2.0,
        from_logits: bool = False,
        name: str = "sparse_focal_loss",
    ) -> None:
        super().__init__(name=name)
        self.alpha = list(alpha) if alpha is not None else None
        self.gamma = float(gamma)
        self.from_logits = from_logits

    def get_config(self) -> Dict[str, Any]:
        return {"alpha": self.alpha, "gamma": self.gamma,
                "from_logits": self.from_logits, "name": self.name}

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        if self.from_logits:
            y_pred = tf.nn.softmax(y_pred)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        y_true = tf.cast(y_true, tf.int32)
        n_classes = tf.shape(y_pred)[-1]
        one_hot = tf.one_hot(y_true, n_classes)
        p_t = tf.reduce_sum(one_hot * y_pred, axis=-1)
        focal = tf.pow(1.0 - p_t, self.gamma)
        ce = -tf.reduce_sum(one_hot * tf.math.log(y_pred), axis=-1)
        loss = focal * ce
        if self.alpha is not None:
            loss = tf.gather(tf.constant(self.alpha, y_pred.dtype), y_true) * loss
        return loss


# ---------------------------------------------------------------------------
# MixUp / CutMix (requirements 7, 8)
# ---------------------------------------------------------------------------

def _beta_sample(alpha: float) -> tf.Tensor:
    g1 = tf.random.gamma([], alpha, 1.0)
    g2 = tf.random.gamma([], alpha, 1.0)
    return g1 / (g1 + g2)


def mixup_batch(images: tf.Tensor, labels: tf.Tensor, alpha: float) -> Tuple[tf.Tensor, tf.Tensor]:
    """Interpolate a batch of images and soft labels with a Beta(alpha, alpha) ratio."""
    lam = _beta_sample(max(alpha, 1e-3))
    batch = tf.shape(images)[0]
    perm = tf.random.shuffle(tf.range(batch))
    mixed = lam * images + (1.0 - lam) * tf.gather(images, perm)
    mixed_labels = lam * labels + (1.0 - lam) * tf.gather(labels, perm)
    return mixed, mixed_labels


def cutmix_batch(images: tf.Tensor, labels: tf.Tensor, alpha: float) -> Tuple[tf.Tensor, tf.Tensor]:
    """Cut a random box from one image into another; mix labels by area fraction."""
    lam = _beta_sample(max(alpha, 1e-3))
    batch, h, w, c = (tf.shape(images)[0], tf.shape(images)[1],
                      tf.shape(images)[2], tf.shape(images)[3])
    perm = tf.random.shuffle(tf.range(batch))
    images2 = tf.gather(images, perm)
    labels2 = tf.gather(labels, perm)

    cut_ratio = tf.sqrt(1.0 - lam)
    cw = tf.cast(tf.cast(w, tf.float32) * cut_ratio, tf.int32)
    ch = tf.cast(tf.cast(h, tf.float32) * cut_ratio, tf.int32)
    cx = tf.random.uniform([], 0, w, dtype=tf.int32)
    cy = tf.random.uniform([], 0, h, dtype=tf.int32)
    x1 = tf.clip_by_value(cx - cw // 2, 0, w - 1)
    x2 = tf.clip_by_value(cx + cw // 2, x1 + 1, w)
    y1 = tf.clip_by_value(cy - ch // 2, 0, h - 1)
    y2 = tf.clip_by_value(cy + ch // 2, y1 + 1, h)

    rows = tf.range(h)
    cols = tf.range(w)
    region = tf.logical_and(
        tf.logical_and(rows >= y1, rows < y2)[:, None],
        tf.logical_and(cols >= x1, cols < x2)[None, :],
    )                                        # (h, w) True inside the cut box
    mask = tf.cast(tf.logical_not(region), images.dtype)
    mask3 = tf.tile(mask[:, :, None], [1, 1, c])   # (h, w, c)
    mixed = images * mask3[None] + images2 * (1.0 - mask3)[None]

    patch_area = tf.cast((y2 - y1) * (x2 - x1), labels.dtype)
    total_area = tf.cast(h * w, labels.dtype)
    lam_real = 1.0 - patch_area / total_area
    mixed_labels = lam_real * labels + (1.0 - lam_real) * labels2
    return mixed, mixed_labels


# ---------------------------------------------------------------------------
# Macro F1 (requirement 12)
# ---------------------------------------------------------------------------

def macro_f1_from_preds(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int
) -> Tuple[float, List[float]]:
    """Macro-averaged F1 from batched predictions.

    Accepts sparse or one-hot ``y_true``; ``y_pred`` is a probability matrix.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    # One-hot / soft label matrices (shape (N, C)) must be collapsed to sparse
    # indices; a `max() > 1` test never fires for one-hot (max == 1.0), which
    # previously made the loop below compare a whole row and crash.
    if y_true.ndim > 1 and y_true.size > 0:
        if y_true.shape[-1] == num_classes:
            y_true = np.argmax(y_true, axis=-1)
        else:
            y_true = np.ravel(y_true)
    pred = np.argmax(y_pred, axis=-1)
    conf = np.zeros((num_classes, num_classes), dtype=np.float64)
    for t, p in zip(y_true, pred):
        if 0 <= t < num_classes:
            conf[t, p] += 1
    tp = np.diag(conf)
    fp = conf.sum(axis=0) - tp
    fn = conf.sum(axis=1) - tp
    prec = tp / np.maximum(tp + fp, 1.0)
    rec = tp / np.maximum(tp + fn, 1.0)
    f1 = 2.0 * prec * rec / np.maximum(prec + rec, 1e-9)
    return float(f1.mean()), f1.tolist()


# ---------------------------------------------------------------------------
# Cosine learning-rate schedule (requirement 9)
# ---------------------------------------------------------------------------

class _CosineWithWarmup(tf.keras.optimizers.schedules.LearningRateSchedule):
    """Linear warmup then cosine decay to ``min_lr``.

    ``initial_step`` is a *global* step offset: the schedule treats the
    optimizer's step counter as ``step + initial_step``, so a resumed run
    continues on the same curve from where the previous session stopped
    instead of restarting the warmup (which would spike the LR and can
    destabilise a fine-tuned model).
    """

    def __init__(
        self,
        base_lr: float,
        min_lr: float,
        warmup_steps: int,
        total_steps: int,
        initial_step: int = 0,
    ) -> None:
        super().__init__()
        self.base_lr = float(base_lr)
        self.min_lr = float(min_lr)
        self.warmup_steps = int(warmup_steps)
        self.total_steps = int(max(total_steps, 1))
        self.initial_step = int(initial_step)

    def __call__(self, step: tf.Tensor) -> tf.Tensor:
        s = tf.cast(step, tf.float32) + tf.cast(self.initial_step, tf.float32)
        if self.warmup_steps > 0:
            warmup = (s / float(self.warmup_steps)) * self.base_lr
            warmup = tf.minimum(warmup, self.base_lr)
        else:
            warmup = self.base_lr
        decay_steps = tf.maximum(
            tf.cast(self.total_steps - self.warmup_steps, tf.float32), 1.0)
        cos = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (
            1.0 + tf.cos(np.pi * (s - self.warmup_steps) / decay_steps))
        return tf.where(s < self.warmup_steps, warmup, cos)

    def get_config(self) -> Dict[str, Any]:
        return {"base_lr": self.base_lr, "min_lr": self.min_lr,
                "warmup_steps": self.warmup_steps, "total_steps": self.total_steps,
                "initial_step": self.initial_step}


def cosine_schedule(
    base_lr: float,
    min_lr: float,
    warmup_epochs: int,
    total_epochs: int,
    steps_per_epoch: int,
    initial_step: int = 0,
) -> _CosineWithWarmup:
    return _CosineWithWarmup(
        base_lr=base_lr,
        min_lr=min_lr,
        warmup_steps=warmup_epochs * steps_per_epoch,
        total_steps=total_epochs * steps_per_epoch,
        initial_step=initial_step,
    )


# ---------------------------------------------------------------------------
# Dataset builders (requirements 2, 3, 7, 8)
# ---------------------------------------------------------------------------

def build_dataset(
    paths: Sequence[Path],
    labels: Sequence[int],
    num_classes: int,
    batch_size: int,
    augmentor: Optional[Any] = None,
    one_hot: bool = False,
    class_weights: Optional[np.ndarray] = None,
    hard_weights_var: Optional[tf.Variable] = None,
    balanced: bool = False,
    mixup_alpha: float = 0.0,
    cutmix_alpha: float = 0.0,
    shuffle: bool = True,
    seed: Optional[int] = None,
    infinite: bool = True,
) -> Tuple[tf.data.Dataset, int]:
    """Build a tf.data pipeline over mouth-crop files.

    Returns ``(dataset, steps_per_epoch)``.  When ``infinite`` the dataset
    repeats forever (for ``model.fit`` with ``steps_per_epoch``); the
    validation set passes ``infinite=False``.
    """
    paths_str = [str(p) for p in paths]
    labels_arr = np.asarray(labels, dtype=np.int64)
    sample_idx = np.arange(len(labels_arr))
    n = len(labels_arr)
    steps_per_epoch = max(1, math.ceil(n / batch_size))
    buffer = min(n, 4096)

    mixing = mixup_alpha > 0.0 or cutmix_alpha > 0.0
    attach_weights = (class_weights is not None or hard_weights_var is not None) \
        and not mixing
    if mixing and attach_weights:
        log.warning("MixUp/CutMix uses soft labels; per-sample class/hard weights "
                    "are disabled for this dataset.")
        attach_weights = False

    def _decode(path_bytes: tf.Tensor, label: tf.Tensor, idx: tf.Tensor):
        img = decode_crop_image(path_bytes)
        if augmentor is not None:
            img = augmentor.apply(img)
        return img, label, idx

    class_w_const = tf.constant(class_weights, tf.float32) if class_weights is not None else None

    if balanced:
        sub_datasets: List[tf.data.Dataset] = []
        for c in range(num_classes):
            m = labels_arr == c
            if not m.any():
                continue
            sub = tf.data.Dataset.from_tensor_slices(
                (np.asarray(paths_str)[m], labels_arr[m], sample_idx[m]))
            sub = sub.map(_decode, num_parallel_calls=tf.data.AUTOTUNE,
                          deterministic=False).repeat()
            sub_datasets.append(sub)
        if not sub_datasets:
            raise ValueError("No samples available for any class.")
        ds = tf.data.experimental.sample_from_datasets(sub_datasets, seed=seed)
        if shuffle:
            ds = ds.shuffle(buffer_size=min(buffer, 1024), seed=seed)
    else:
        ds = tf.data.Dataset.from_tensor_slices((paths_str, labels_arr, sample_idx))
        ds = ds.map(_decode, num_parallel_calls=tf.data.AUTOTUNE, deterministic=False)
        if shuffle:
            ds = ds.shuffle(buffer_size=buffer, seed=seed)
        if infinite:
            ds = ds.repeat()

    if attach_weights:
        def _attach(img: tf.Tensor, label: tf.Tensor, idx: tf.Tensor):
            w = tf.ones([], tf.float32)
            if class_w_const is not None:
                w = w * tf.gather(class_w_const, label)
            if hard_weights_var is not None:
                w = w * hard_weights_var[idx]
            if one_hot:
                label = tf.one_hot(label, num_classes)
            return img, label, w
        ds = ds.map(_attach, num_parallel_calls=tf.data.AUTOTUNE, deterministic=False)
    elif one_hot:
        def _onehot(img: tf.Tensor, label: tf.Tensor, idx: tf.Tensor):
            return img, tf.one_hot(label, num_classes)
        ds = ds.map(_onehot, num_parallel_calls=tf.data.AUTOTUNE, deterministic=False)
    else:
        def _drop_idx(img: tf.Tensor, label: tf.Tensor, idx: tf.Tensor):
            return img, label
        ds = ds.map(_drop_idx, num_parallel_calls=tf.data.AUTOTUNE, deterministic=False)

    ds = ds.batch(batch_size, drop_remainder=False)
    if mixup_alpha > 0.0:
        ds = ds.map(lambda x, y: mixup_batch(x, y, mixup_alpha), num_parallel_calls=1)
    elif cutmix_alpha > 0.0:
        ds = ds.map(lambda x, y: cutmix_batch(x, y, cutmix_alpha), num_parallel_calls=1)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds, steps_per_epoch


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

class EMACallback(tf.keras.callbacks.Callback):
    """Exponential moving average of model weights (requirement 10).

    The shadow weights are swapped in before ``on_epoch_end`` (so checkpointing
    and macro-F1 selection see the smoothed model) and restored before the next
    epoch; the shadow is left in place for the final save.
    """

    def __init__(self, decay: float = 0.999) -> None:
        super().__init__()
        self.decay = float(decay)
        self.shadow: Optional[List[np.ndarray]] = None
        self._online: Optional[List[np.ndarray]] = None

    def on_train_begin(self, logs: Optional[Dict[str, Any]] = None) -> None:
        self.shadow = [w.copy() for w in self.model.get_weights()]

    def on_train_batch_end(self, batch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        if self.shadow is None:
            return
        ws = self.model.get_weights()
        for i, w in enumerate(ws):
            self.shadow[i] = self.decay * self.shadow[i] + (1.0 - self.decay) * w

    def on_epoch_begin(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        if self._online is not None:
            self.model.set_weights(self._online)

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        if self.shadow is None:
            return
        self._online = [w.copy() for w in self.model.get_weights()]
        self.model.set_weights(self.shadow)


class SWACallback(tf.keras.callbacks.Callback):
    """Stochastic weight averaging (requirement 11).

    Averages the weights over the tail of training (from ``start_fraction``).
    The average is installed by the orchestrator **once**, after the final
    ``model.fit`` call — never in ``on_train_end``, because class-transfer
    training runs two fit phases and a mid-training install would replace
    phase-2's starting weights with an average of phase-1's.
    """

    def __init__(self, start_fraction: float = 0.6) -> None:
        super().__init__()
        self.start_fraction = float(start_fraction)
        self._accum: Optional[List[np.ndarray]] = None
        self._count = 0
        self._start_epoch = 0

    def on_train_begin(self, logs: Optional[Dict[str, Any]] = None) -> None:
        total = int(self.params.get("epochs", 1) or 1)
        self._start_epoch = int(total * self.start_fraction)

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        if epoch < self._start_epoch:
            return
        ws = self.model.get_weights()
        if self._accum is None:
            self._accum = [np.zeros_like(w) for w in ws]
        for i, w in enumerate(ws):
            self._accum[i] += w
        self._count += 1

    def on_train_end(self, logs: Optional[Dict[str, Any]] = None) -> None:
        if self._accum is None or self._count == 0:
            return
        log.info("SWA: averaged weights from %d epoch(s) available (installed "
                 "by the orchestrator after the final fit).", self._count)


class MacroF1Checkpoint(tf.keras.callbacks.Callback):
    """Save the best model by validation macro-F1 (requirement 12).

    ``save_fn(model, path)`` is supplied by the caller so the checkpoint is
    always written inference-compatible (uncompiled architecture).
    """

    def __init__(
        self,
        filepath: Path,
        val_ds: tf.data.Dataset,
        num_classes: int,
        save_fn: Optional[Callable[[tf.keras.Model, Path], None]] = None,
        verbose: bool = True,
    ) -> None:
        super().__init__()
        self.filepath = Path(filepath)
        self.val_ds = val_ds
        self.num_classes = num_classes
        self.save_fn = save_fn
        self.verbose = verbose
        self.best = -1.0
        self.best_epoch = -1
        self.history: List[Tuple[int, float]] = []

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        y_true: List[np.ndarray] = []
        y_pred: List[np.ndarray] = []
        for batch in self.val_ds:
            xb, yb = batch[0], batch[1]
            y_pred.append(np.asarray(self.model.predict(xb, verbose=0)))
            y_true.append(np.asarray(yb))
        y_true = np.concatenate(y_true) if y_true else np.array([], dtype=np.int64)
        y_pred = np.concatenate(y_pred) if y_pred else np.zeros((0, self.num_classes))
        f1, _ = macro_f1_from_preds(y_true, y_pred, self.num_classes)
        self.history.append((epoch, f1))
        if logs is not None:
            logs["val_macro_f1"] = f1
        improved = f1 > self.best
        if improved:
            self.best = f1
            self.best_epoch = epoch
            if self.save_fn is not None:
                self.save_fn(self.model, self.filepath)
        if self.verbose:
            verb = "saved" if improved else "      "
            log.info("  Macro-F1 %.4f (epoch %d) %s", f1, epoch, verb)


class HardExampleMiningCallback(tf.keras.callbacks.Callback):
    """Online hard example mining (requirement 3).

    Each epoch, predicts a fixed subset of the training set and updates a shared
    per-sample weight variable to ``(1 - p_true)^gamma`` (optionally multiplied
    by the automatic class weight).  The training dataset reads these weights as
    ``sample_weight``, so confusing examples dominate the next epoch's loss.
    """

    def __init__(
        self,
        weight_var: tf.Variable,
        paths: Sequence[Path],
        labels: Sequence[int],
        num_classes: int,
        gamma: float = 2.0,
        subset: int = 1024,
        class_weights: Optional[np.ndarray] = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.weight_var = weight_var
        self.paths = [str(p) for p in paths]
        self.labels = np.asarray(labels, dtype=np.int64)
        self.num_classes = num_classes
        self.gamma = float(gamma)
        self.subset = min(subset, len(self.labels))
        self.class_weights = class_weights
        self.seed = seed

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        rng = np.random.RandomState(self.seed + epoch)
        idx = rng.choice(len(self.labels), size=self.subset, replace=False)
        idx = np.sort(idx)
        sub_paths = [self.paths[i] for i in idx]
        ds = tf.data.Dataset.from_tensor_slices(sub_paths)
        ds = ds.map(decode_crop_image, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(64).prefetch(tf.data.AUTOTUNE)
        probs = np.concatenate([np.asarray(self.model.predict(b, verbose=0))
                                for b in ds])
        p_true = probs[np.arange(len(idx)), self.labels[idx]]
        weights = np.power(np.maximum(1.0 - p_true, 0.0), self.gamma)
        if self.class_weights is not None:
            weights = weights * self.class_weights[self.labels[idx]]
        self.weight_var.assign(tf.tensor_scatter_nd_update(
            self.weight_var,
            idx[:, None].astype(np.int64),
            weights.astype(np.float32),
        ))


# ---------------------------------------------------------------------------
# TrainingConfig
# ---------------------------------------------------------------------------

@dataclass
class TrainingConfig:
    """Canonical record of every training-quality hyperparameter."""

    augment: str = "strong"
    class_balance: bool = True
    class_weights: bool = True
    hard_mining: bool = False
    focal_gamma: float = 0.0
    focal_alpha: Optional[float] = None
    label_smoothing: float = 0.1
    mixup_alpha: float = 0.0
    cutmix_alpha: float = 0.0
    cosine: bool = True
    ema: bool = False
    swa: bool = False
    use_macro_f1: bool = True
    epochs: int = 50
    batch_size: int = 32
    learning_rate: float = 1e-3
    min_learning_rate: float = 1e-6
    warmup_epochs: int = 3
    seed: int = 42
    experiment: str = "default"
    compare: bool = False
    augment_preview: bool = True

    def __post_init__(self) -> None:
        if self.augment not in ("none", "light", "strong"):
            self.augment = "strong"
        if self.mixup_alpha > 0.0 and self.cutmix_alpha > 0.0:
            log.warning("Both MixUp and CutMix enabled; using MixUp only.")
            self.cutmix_alpha = 0.0
        if self.hard_mining and (self.mixup_alpha > 0.0 or self.cutmix_alpha > 0.0):
            log.warning("Hard example mining is incompatible with MixUp/CutMix; "
                        "disabling it.")
            self.hard_mining = False
        if self.hard_mining and self.focal_gamma > 0.0:
            log.warning("Hard example mining + focal loss are redundant; keeping "
                        "focal loss and disabling explicit mining.")
            self.hard_mining = False
        if self.ema and self.swa:
            log.warning("EMA and SWA both enabled; SWA provides the final weights "
                        "at the end of training.")

    @property
    def soft_labels(self) -> bool:
        return (self.label_smoothing > 0.0 or self.mixup_alpha > 0.0
                or self.cutmix_alpha > 0.0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "augment": self.augment,
            "class_balance": self.class_balance,
            "class_weights": self.class_weights,
            "hard_mining": self.hard_mining,
            "focal_gamma": self.focal_gamma,
            "focal_alpha": self.focal_alpha,
            "label_smoothing": self.label_smoothing,
            "mixup_alpha": self.mixup_alpha,
            "cutmix_alpha": self.cutmix_alpha,
            "cosine": self.cosine,
            "ema": self.ema,
            "swa": self.swa,
            "use_macro_f1": self.use_macro_f1,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "min_learning_rate": self.min_learning_rate,
            "warmup_epochs": self.warmup_epochs,
            "seed": self.seed,
            "experiment": self.experiment,
            "compare": self.compare,
            "augment_preview": self.augment_preview,
        }


__all__ = [
    "EMACallback",
    "FocalLoss",
    "HardExampleMiningCallback",
    "MacroF1Checkpoint",
    "SparseFocalLoss",
    "SWACallback",
    "TrainingConfig",
    "build_dataset",
    "class_weights_from_labels",
    "cosine_schedule",
    "cutmix_batch",
    "decode_crop_image",
    "macro_f1_from_preds",
    "mixup_batch",
]
