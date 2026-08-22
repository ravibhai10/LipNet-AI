"""Custom training callbacks for the LipNet-AI training pipeline.

Provides:
- **TrainingDashboard** – real-time epoch stats, ETA, GPU utilisation.
- **WarmupCosineDecay** – linear warmup followed by cosine learning-rate decay.
- **F1Checkpoint** – saves the best model based on validation F1 score.
- Helper to collect all standard callbacks.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (
    CSVLogger,
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    TensorBoard,
)

from training.utils import GPUInfo, log


# ---------------------------------------------------------------------------
# Training Dashboard
# ---------------------------------------------------------------------------

class TrainingDashboard(tf.keras.callbacks.Callback):
    """Real-time training dashboard displayed in the terminal.

    At every epoch (and optionally every batch), this callback prints:
    - Epoch number and current loss / accuracy / val_loss / val_accuracy.
    - Learning rate.
    - Estimated time remaining.
    - GPU utilisation (when available).
    """

    def __init__(self, total_epochs: int, log_frequency: int = 1) -> None:
        """Initialise the dashboard.

        Parameters
        ----------
        total_epochs : int
            Total number of epochs for ETA calculation.
        log_frequency : int
            How often (in epochs) to print dashboard lines.  Default 1.
        """
        super().__init__()
        self._total_epochs = total_epochs
        self._log_frequency = log_frequency
        self._epoch_start: float = 0.0
        self._training_start: float = 0.0

    def on_train_begin(self, logs: Optional[Dict[str, Any]] = None) -> None:
        self._training_start = time.monotonic()
        gpu_details = GPUInfo.get_device_details()
        log.info("=" * 72)
        log.info("  TRAINING STARTED — Device: %s", gpu_details)
        log.info("=" * 72)

    def on_epoch_begin(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        self._epoch_start = time.monotonic()

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        if logs is None:
            return
        if (epoch + 1) % self._log_frequency != 0 and (epoch + 1) != self._total_epochs:
            return

        epoch_duration = time.monotonic() - self._epoch_start
        elapsed_total = time.monotonic() - self._training_start
        epochs_done = epoch + 1
        avg_epoch_time = elapsed_total / max(epochs_done, 1)
        remaining = (self._total_epochs - epochs_done) * avg_epoch_time

        lr = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
        gpu_str = GPUInfo.get_utilisation()

        loss = logs.get("loss", 0.0)
        acc = logs.get("sparse_categorical_accuracy", 0.0)
        val_loss = logs.get("val_loss", 0.0)
        val_acc = logs.get("val_sparse_categorical_accuracy", 0.0)
        f1 = logs.get("f1_score", 0.0)
        val_f1 = logs.get("val_f1_score", 0.0)

        sep = "-" * 72
        log.info(sep)
        log.info(
            "  Epoch %3d/%d  |  Loss: %.4f  |  Acc: %.4f  |  Val Loss: %.4f  |  Val Acc: %.4f",
            epochs_done, self._total_epochs, loss, acc, val_loss, val_acc,
        )
        log.info(
            "  F1: %.4f  |  Val F1: %.4f  |  LR: %.6f  |  GPU: %s",
            f1, val_f1, lr, gpu_str,
        )
        log.info(
            "  Elapsed: %s  |  ETA: %s  |  Epoch time: %.1fs",
            str(timedelta(seconds=int(elapsed_total))),
            str(timedelta(seconds=int(remaining))),
            epoch_duration,
        )
        log.info(sep)


# ---------------------------------------------------------------------------
# Warmup Cosine Decay Learning-Rate Scheduler
# ---------------------------------------------------------------------------

class WarmupCosineDecay(tf.keras.callbacks.Callback):
    """Linear warmup followed by cosine decay to a minimum learning rate.

    The schedule is:

        lr(step) = lr_base * (step / warmup_steps)                 if step < warmup_steps
        lr(step) = lr_min + 0.5 * (lr_base - lr_min) *
                  (1 + cos(π * (step - warmup_steps) / decay_steps))  otherwise

    This improves training stability and final convergence compared to a
    constant or step-decayed learning rate.
    """

    def __init__(
        self,
        initial_learning_rate: float = 1e-3,
        min_learning_rate: float = 1e-6,
        warmup_epochs: int = 5,
        total_epochs: int = 50,
        steps_per_epoch: Optional[int] = None,
    ) -> None:
        super().__init__()
        self._base_lr = initial_learning_rate
        self._min_lr = min_learning_rate
        self._warmup_epochs = warmup_epochs
        self._total_epochs = total_epochs
        self._steps_per_epoch = steps_per_epoch
        self._total_steps: int = 0
        self._warmup_steps: int = 0

    def on_train_begin(self, logs: Optional[Dict[str, Any]] = None) -> None:
        if self._steps_per_epoch is None:
            # Infer from the dataset cardinality if available
            steps = self.model.optimizer.iterations.numpy()
            self._steps_per_epoch = max(steps, 1)
        self._total_steps = self._total_epochs * self._steps_per_epoch
        self._warmup_steps = self._warmup_epochs * self._steps_per_epoch

    def on_epoch_begin(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        step = tf.keras.backend.get_value(self.model.optimizer.iterations)
        # Compute LR for the start of this epoch
        lr = self._schedule(step)
        tf.keras.backend.set_value(self.model.optimizer.learning_rate, lr)

    def _schedule(self, step: int) -> float:
        if step < self._warmup_steps:
            # Linear warmup
            return self._base_lr * float(step) / max(self._warmup_steps, 1)
        # Cosine decay
        progress = float(step - self._warmup_steps) / max(
            self._total_steps - self._warmup_steps, 1
        )
        progress = min(progress, 1.0)
        return self._min_lr + 0.5 * (self._base_lr - self._min_lr) * (
            1.0 + tf.cos(float(np.pi) * progress)
        )


# ---------------------------------------------------------------------------
# F1-based model checkpoint
# ---------------------------------------------------------------------------

class F1Checkpoint(tf.keras.callbacks.Callback):
    """Save the model when the validation accuracy (or F1) improves.

    This is the primary checkpoint for the "best" model.  It defaults to
    monitoring validation accuracy, but the monitor can be customised.
    """

    def __init__(self, filepath: str, monitor: str = "val_sparse_categorical_accuracy", mode: str = "max") -> None:
        """Initialise checkpoint.

        Parameters
        ----------
        filepath : str
            Path where the Keras model will be saved.
        monitor : str
            Metric to monitor (default "val_sparse_categorical_accuracy").
        mode : str
            One of ``"max"``, ``"min"``.  Default ``"max"`` (higher is better).
        """
        super().__init__()
        self._filepath = filepath
        self._monitor = monitor
        self._mode = mode
        self._best = -float("inf") if mode == "max" else float("inf")
        self._best_epoch = 0

    @property
    def best_epoch(self) -> int:
        """Epoch at which the best F1 was observed."""
        return self._best_epoch

    @property
    def best_value(self) -> float:
        """The best F1 value seen so far."""
        return self._best if self._mode == "max" else -self._best

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        logs = logs or {}
        current = logs.get(self._monitor, 0.0)

        improved = (self._mode == "max" and current > self._best) or \
                   (self._mode == "min" and current < self._best)

        if improved:
            self._best = current
            self._best_epoch = epoch + 1
            # Save the model
            try:
                self.model.save(self._filepath)
                log.info("  ✓ Best model saved to %s (epoch %d, %s=%.4f)",
                         self._filepath, epoch + 1, self._monitor, current)
            except Exception as exc:
                log.warning("  Could not save best model: %s", exc)

    def on_train_end(self, logs: Optional[Dict[str, Any]] = None) -> None:
        log.info("  Best model was at epoch %d with value %.4f",
                 self._best_epoch, self.best_value)


# ---------------------------------------------------------------------------
# Standard callbacks factory
# ---------------------------------------------------------------------------

def get_standard_callbacks(
    config: "Config",  # noqa: F821 – forward reference for docstring
    log_dir: str,
    steps_per_epoch: Optional[int] = None,
) -> List[tf.keras.callbacks.Callback]:
    """Collect all standard Keras callbacks for the training run.

    Returns
    -------
    List[tf.keras.callbacks.Callback]
        Ready-to-attach list of callbacks.
    """
    callbacks: List[tf.keras.callbacks.Callback] = []

    # 1. Custom training dashboard
    callbacks.append(TrainingDashboard(total_epochs=config.training.epochs))

    # 2. Learning-rate warmup + cosine decay
    callbacks.append(
        WarmupCosineDecay(
            initial_learning_rate=config.training.initial_learning_rate,
            min_learning_rate=config.training.min_learning_rate,
            warmup_epochs=config.training.warmup_epochs,
            total_epochs=config.training.epochs,
            steps_per_epoch=steps_per_epoch,
        )
    )

    # 3. Early stopping
    callbacks.append(
        EarlyStopping(
            monitor=config.training.early_stopping_monitor,
            patience=config.training.early_stopping_patience,
            restore_best_weights=True,
            verbose=0,
        )
    )

    # 4. Reduce LR on plateau (complementary to cosine decay)
    callbacks.append(
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=config.training.reduce_lr_factor,
            patience=config.training.reduce_lr_patience,
            min_delta=config.training.reduce_lr_min_delta,
            min_lr=config.training.min_learning_rate,
            verbose=0,
        )
    )

    # 5. TensorBoard
    callbacks.append(TensorBoard(log_dir=log_dir, histogram_freq=1, write_graph=True))

    # 6. CSV Logger
    csv_path = Path(log_dir) / "training_log.csv"
    callbacks.append(CSVLogger(str(csv_path), append=False))

    # 7. Periodic checkpoint (last model)
    last_path = config.paths.last_model_path
    callbacks.append(
        ModelCheckpoint(
            filepath=str(last_path),
            monitor="val_loss",
            save_best_only=False,
            verbose=0,
        )
    )

    return callbacks
