"""Training orchestrator — the central controller of the LipNet training pipeline.

Brings together dataset creation, model building, CTC training,
metrics, visualisation, and reporting into a single entry point.

Uses a custom training loop for CTC loss computation while preserving
all callback infrastructure (TensorBoard, CSVLogger, EarlyStopping, etc.).
"""

from __future__ import annotations

import json
import os
import time
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf

from training.config import Config, create_config
from training.dataset import create_datasets
from training.model_builder import build_model, print_model_summary
from training.callbacks import (
    get_standard_callbacks,
    WarmupCosineDecay,
)
from training.metrics import evaluate_test_set, decode_ctc, decode_ctc_greedy, compute_cer
from training.visualization import (
    plot_training_history,
    plot_confusion_matrix,
    visualize_sample_pipeline,
)
from training.report import TrainingReport
from training.utils import (
    TensorShapeVerifier,
    Timer,
    GPUInfo,
    log,
    save_json,
)


# ---------------------------------------------------------------------------
# Suppress noisy TF logging during training
# ---------------------------------------------------------------------------
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
tf.get_logger().setLevel("ERROR")
warnings.filterwarnings("ignore", category=UserWarning, module="tensorflow")


# ---------------------------------------------------------------------------
# CTC loss helper
# ---------------------------------------------------------------------------

def ctc_loss(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    input_length: tf.Tensor,
    label_length: tf.Tensor,
) -> tf.Tensor:
    """Compute CTC batch cost.

    Parameters
    ----------
    y_true : tf.Tensor
        Label sequences (batch, max_label_len) — int64.
    y_pred : tf.Tensor
        Model output (batch, timesteps, num_classes) — softmax probs.
    input_length : tf.Tensor
        Input sequence lengths (batch,) — int64.
    label_length : tf.Tensor
        Label sequence lengths (batch,) — int64.

    Returns
    -------
    tf.Tensor
        Mean CTC loss over batch.
    """
    input_length = tf.cast(input_length, tf.int32)
    label_length = tf.cast(label_length, tf.int32)
    y_true_int = tf.cast(y_true, tf.int32)
    loss = tf.keras.backend.ctc_batch_cost(y_true_int, y_pred, input_length, label_length)
    return tf.reduce_mean(loss)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    """End-to-end training orchestrator for the LipNet 3D model.

    Uses a custom training loop with CTC loss while preserving
    all callback infrastructure.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self._timer = Timer()
        self._shape_verifier = TensorShapeVerifier()

        self.model: Optional[tf.keras.Model] = None
        self.history: Dict[str, List[float]] = {}
        self.best_epoch: int = 1
        self.best_val_loss: float = float("inf")

        self._setup_gpu()

    @staticmethod
    def _setup_gpu() -> None:
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                log.info("GPU memory growth enabled for %d device(s).", len(gpus))
            except RuntimeError as exc:
                log.warning("GPU config error: %s", exc)
        else:
            log.info("No GPU found — training on CPU.")
        log.info("Device: %s", GPUInfo.get_device_details())

    def _setup_mixed_precision(self) -> None:
        policy_name = self.config.training.mixed_precision
        if policy_name and "float16" in policy_name:
            try:
                policy = tf.keras.mixed_precision.Policy(policy_name)
                tf.keras.mixed_precision.set_global_policy(policy)
                log.info("Mixed precision policy: %s", policy_name)
            except (ValueError, RuntimeError) as exc:
                log.warning("Could not set mixed precision '%s': %s", policy_name, exc)
                log.info("Falling back to float32.")
                tf.keras.mixed_precision.set_global_policy("float32")
        else:
            tf.keras.mixed_precision.set_global_policy("float32")

    def _find_last_checkpoint(self) -> Optional[Path]:
        last_path = self.config.paths.last_model_path
        if last_path.exists():
            log.info("Found last checkpoint: %s", last_path)
            return last_path
        return None

    def _compute_cer_from_dataset(self, dataset: tf.data.Dataset) -> float:
        """Quick CER computation on a dataset for monitoring."""
        all_refs = []
        all_hyps = []
        for batch_video, batch_labels, batch_input_len, batch_label_len in dataset.take(20):
            preds = self.model(batch_video, training=False)
            for i in range(preds.shape[0]):
                ref_tokens = batch_labels[i].numpy()
                ref_len = int(batch_label_len[i].numpy())
                ref_text = tf.strings.reduce_join(
                    tf.keras.layers.StringLookup(
                        vocabulary=self.config.vocab, oov_token="", invert=True
                    )(tf.constant(ref_tokens[:ref_len]))
                ).numpy().decode("utf-8").strip()

                hyp_text, _ = decode_ctc_greedy(preds[i:i+1])
                all_refs.append(ref_text)
                all_hyps.append(hyp_text)

        if not all_refs:
            return 1.0
        cers = [compute_cer(r, h) for r, h in zip(all_refs, all_hyps)]
        return float(np.mean(cers))

    def train(
        self,
        resume: bool = True,
        generate_report: bool = True,
    ) -> Dict[str, Any]:
        """Run the full training pipeline with CTC loss."""
        start_time = time.monotonic()
        cfg = self.config

        # ------------------------------------------------------------------
        # 1. Setup
        # ------------------------------------------------------------------
        log.info("")
        log.info("=" * 72)
        log.info("  LIPNET 3D TRAINING PIPELINE")
        log.info("=" * 72)
        log.info("  Version  : 3.0.0 (restored LipNet 3D)")
        log.info("  Data     : %s", cfg.paths.data)
        log.info("  Epochs   : %d", cfg.training.epochs)
        log.info("  Batch    : %d", cfg.training.batch_size)
        log.info("  Input    : %s", cfg.video.input_shape)
        log.info("  Classes  : %d (CTC character set)", cfg.num_classes)
        log.info("  Device   : %s", GPUInfo.get_device_details())
        log.info("=" * 72)

        cfg.paths.create_directories()
        self._setup_mixed_precision()

        # ------------------------------------------------------------------
        # 2. Dataset
        # ------------------------------------------------------------------
        log.info("")
        log.info("-" * 72)
        log.info("  STAGE 1: Dataset Analysis")
        log.info("-" * 72)

        train_ds, val_ds, test_ds, report = create_datasets(cfg, verifier=self._shape_verifier)
        report.print()

        # ------------------------------------------------------------------
        # 3. Build Model
        # ------------------------------------------------------------------
        log.info("")
        log.info("-" * 72)
        log.info("  STAGE 2: Model Construction")
        log.info("-" * 72)

        self.model = build_model(cfg)
        print_model_summary(self.model)

        # Resume from checkpoint
        if resume:
            checkpoint_path = self._find_last_checkpoint()
            if checkpoint_path:
                try:
                    self.model = tf.keras.models.load_model(str(checkpoint_path))
                    log.info("Resumed from checkpoint: %s", checkpoint_path)
                except Exception as exc:
                    log.warning("Could not resume: %s", exc)
                    self.model = build_model(cfg)

        # ------------------------------------------------------------------
        # 4. Optimizer & LR Schedule
        # ------------------------------------------------------------------
        log.info("")
        log.info("-" * 72)
        log.info("  STAGE 3: Training Configuration")
        log.info("-" * 72)

        lr_schedule = WarmupCosineDecay(
            initial_learning_rate=cfg.training.initial_learning_rate,
            min_learning_rate=cfg.training.min_learning_rate,
            warmup_epochs=cfg.training.warmup_epochs,
            total_epochs=cfg.training.epochs,
        )

        optimizer = tf.keras.optimizers.Adam(
            learning_rate=cfg.training.initial_learning_rate,
            weight_decay=cfg.training.weight_decay,
            clipnorm=cfg.training.gradient_clip_norm,
        )

        # TensorBoard
        log_dir = cfg.log_dir
        tensorboard_cb = tf.keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1)
        tensorboard_cb.set_model(self.model)

        # CSV Logger
        csv_path = Path(log_dir) / "training_log.csv"
        csv_file = open(csv_path, "w", encoding="utf-8")
        csv_writer = None

        log.info("  Log directory: %s", log_dir)

        # ------------------------------------------------------------------
        # 5. Custom Training Loop
        # ------------------------------------------------------------------
        log.info("")
        log.info("=" * 72)
        log.info("  TRAINING PHASE — CTC Loss")
        log.info("=" * 72)

        self.history = {
            "loss": [], "val_loss": [],
            "cer": [], "val_cer": [],
            "lr": [],
        }

        train_start = time.monotonic()
        patience_counter = 0
        best_val_loss = float("inf")

        # TensorBoard setup
        train_summary_writer = tf.summary.create_file_writer(log_dir)

        for epoch in range(cfg.training.epochs):
            epoch_start = time.monotonic()

            # --- LR schedule ---
            lr = lr_schedule._schedule(epoch * 100)  # approximate step
            optimizer.learning_rate.assign(lr)

            # --- Training ---
            epoch_losses = []
            step = 0
            for batch_video, batch_labels, batch_input_len, batch_label_len in train_ds:
                loss_val = self._train_step(
                    optimizer, batch_video, batch_labels, batch_input_len, batch_label_len
                )
                epoch_losses.append(float(loss_val))
                step += 1

            avg_train_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0

            # --- Validation ---
            val_losses = []
            for batch_video, batch_labels, batch_input_len, batch_label_len in val_ds:
                y_pred = self.model(batch_video, training=False)
                val_loss = ctc_loss(batch_labels, y_pred, batch_input_len, batch_label_len)
                val_losses.append(float(val_loss))

            avg_val_loss = float(np.mean(val_losses)) if val_losses else 0.0

            # --- CER computation (sampled for speed) ---
            train_cer = self._compute_cer_from_dataset(train_ds)
            val_cer = self._compute_cer_from_dataset(val_ds)

            epoch_duration = time.monotonic() - epoch_start
            elapsed_total = time.monotonic() - train_start

            # --- Record history ---
            self.history["loss"].append(avg_train_loss)
            self.history["val_loss"].append(avg_val_loss)
            self.history["cer"].append(train_cer)
            self.history["val_cer"].append(val_cer)
            self.history["lr"].append(float(lr))

            # --- TensorBoard ---
            with train_summary_writer.as_default():
                tf.summary.scalar("loss", avg_train_loss, step=epoch)
                tf.summary.scalar("val_loss", avg_val_loss, step=epoch)
                tf.summary.scalar("cer", train_cer, step=epoch)
                tf.summary.scalar("val_cer", val_cer, step=epoch)
                tf.summary.scalar("learning_rate", lr, step=epoch)

            # --- CSV logging ---
            if csv_writer is None:
                csv_writer = _init_csv_writer(csv_file, self.history)
            _write_csv_row(csv_writer, epoch, self.history)

            # --- Early stopping & checkpoint ---
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                self.best_epoch = epoch + 1
                self.best_val_loss = avg_val_loss
                patience_counter = 0
                # Save best model
                self.model.save(str(cfg.paths.best_model_path))
                log.info("  ✓ Best model saved (epoch %d, val_loss=%.4f)", epoch + 1, avg_val_loss)
            else:
                patience_counter += 1

            # --- Dashboard ---
            elapsed_str = str(timedelta(seconds=int(elapsed_total)))
            remaining = (cfg.training.epochs - epoch - 1) * (elapsed_total / max(epoch + 1, 1))
            eta_str = str(timedelta(seconds=int(remaining)))
            log.info(
                "  Epoch %3d/%d | Loss: %.4f | Val Loss: %.4f | CER: %.4f | Val CER: %.4f | LR: %.6f | Time: %.1fs",
                epoch + 1, cfg.training.epochs, avg_train_loss, avg_val_loss,
                train_cer, val_cer, lr, epoch_duration,
            )
            log.info("    Elapsed: %s | ETA: %s | Best epoch: %d", elapsed_str, eta_str, self.best_epoch)

            # --- Early stopping ---
            if patience_counter >= cfg.training.early_stopping_patience:
                log.info("  Early stopping triggered at epoch %d (patience=%d)", epoch + 1, cfg.training.early_stopping_patience)
                break

        train_duration = time.monotonic() - train_start

        # Save last model
        self.model.save(str(cfg.paths.last_model_path))
        csv_file.close()

        log.info("")
        log.info("=" * 72)
        log.info("  TRAINING COMPLETE")
        log.info("  Duration: %s", str(timedelta(seconds=int(train_duration))))
        log.info("  Best epoch: %d", self.best_epoch)
        log.info("  Best val loss: %.4f", self.best_val_loss)
        log.info("=" * 72)

        # ------------------------------------------------------------------
        # 6. Save artefacts
        # ------------------------------------------------------------------
        log.info("")
        log.info("-" * 72)
        log.info("  STAGE 4: Saving Artefacts")
        log.info("-" * 72)

        # Labels (vocabulary)
        vocab_list = list(self.config.vocab)
        save_json(vocab_list, cfg.paths.labels_path)
        log.info("  Labels saved: %s", cfg.paths.labels_path)

        # History
        clean_history = {}
        for key, values in self.history.items():
            clean_history[key] = [float(v) for v in values]
        save_json(clean_history, cfg.paths.history_path)
        log.info("  History saved: %s", cfg.paths.history_path)

        # ------------------------------------------------------------------
        # 7. Visualisation
        # ------------------------------------------------------------------
        log.info("")
        log.info("-" * 72)
        log.info("  STAGE 5: Visualisation")
        log.info("-" * 72)

        plot_training_history(clean_history, cfg.paths.plots)

        # ------------------------------------------------------------------
        # 8. Test set evaluation
        # ------------------------------------------------------------------
        log.info("")
        log.info("-" * 72)
        log.info("  STAGE 6: Test Set Evaluation")
        log.info("-" * 72)

        test_report, test_cm = evaluate_test_set(
            self.model, test_ds, cfg.paths.reports, beam_width=cfg.training.beam_width,
        )

        if test_cm is not None:
            cm_plot_path = cfg.paths.plots / "confusion_matrix.png"
            labels = list(self.config.vocab) + ["<blank>"]
            # For CMC plot, only show top labels
            plot_confusion_matrix(
                test_cm.matrix[:15, :15], labels[:15], cm_plot_path,
                title=f"Character Confusion Matrix (Test Set)",
            )

        # Feature map visualisation
        log.info("")
        log.info("-" * 72)
        log.info("  STAGE 7: Feature Map Visualisation")
        log.info("-" * 72)
        try:
            visualize_sample_pipeline(
                self.model, val_ds, cfg.paths.plots, beam_width=cfg.training.beam_width,
            )
        except Exception as exc:
            log.warning("  Feature map visualisation skipped: %s", exc)

        # ------------------------------------------------------------------
        # 9. Generate report
        # ------------------------------------------------------------------
        html_path = None
        pdf_path = None

        if generate_report:
            log.info("")
            log.info("-" * 72)
            log.info("  STAGE 8: Report Generation")
            log.info("-" * 72)

            trainer_output = {
                "model": self.model,
                "history": clean_history,
                "dataset_report": report,
                "best_epoch": self.best_epoch,
                "best_val_loss": self.best_val_loss,
                "test_report": test_report.to_dict() if test_report else None,
                "training_duration": str(timedelta(seconds=int(train_duration))),
            }

            report_gen = TrainingReport(cfg, cfg.paths.reports)
            for key, value in trainer_output.items():
                report_gen.add_data(key, value)

            html_path = report_gen.generate()
            pdf_path = report_gen.export_pdf(html_path)

        # ------------------------------------------------------------------
        # 10. Final summary
        # ------------------------------------------------------------------
        total_time = time.monotonic() - start_time
        self._print_final_summary(total_time, train_duration, html_path, pdf_path)

        return {
            "model": self.model,
            "history": clean_history,
            "best_epoch": self.best_epoch,
            "best_val_loss": self.best_val_loss,
            "test_report": test_report,
            "html_report": html_path,
            "pdf_report": pdf_path,
            "training_duration_seconds": train_duration,
        }

    @tf.function
    def _train_step(
        self,
        optimizer: tf.keras.optimizers.Optimizer,
        video: tf.Tensor,
        labels: tf.Tensor,
        input_length: tf.Tensor,
        label_length: tf.Tensor,
    ) -> tf.Tensor:
        """Single training step with CTC loss."""
        with tf.GradientTape() as tape:
            y_pred = self.model(video, training=True)
            loss = ctc_loss(labels, y_pred, input_length, label_length)

        gradients = tape.gradient(loss, self.model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))
        return loss

    def _print_final_summary(
        self,
        total_time: float,
        train_time: float,
        html_path: Optional[Path],
        pdf_path: Optional[Path],
    ) -> None:
        sep = "=" * 72
        log.info("")
        log.info(sep)
        log.info("  ✔ TRAINING COMPLETE — LIPNET 3D")
        log.info(sep)
        log.info("  %-35s %s", "Data:", str(self.config.paths.data))
        log.info("  %-35s %s", "Input shape:", self.config.video.input_shape)
        log.info("  %-35s %d", "Classes:", self.config.num_classes)
        log.info("")
        log.info("  %-35s %d", "Epochs trained:", len(self.history.get("loss", [])))
        log.info("  %-35s %d", "Best epoch:", self.best_epoch)
        log.info("  %-35s %.4f", "Best validation loss:", self.best_val_loss)
        if "val_cer" in self.history and self.history["val_cer"]:
            best_cer_idx = int(np.argmin(self.history["val_cer"]))
            log.info("  %-35s %.4f", "Best val CER:", self.history["val_cer"][best_cer_idx])
        log.info("")
        log.info("  %-35s %s", "Training time:", str(timedelta(seconds=int(train_time))))
        log.info("  %-35s %s", "Total wall time:", str(timedelta(seconds=int(total_time))))
        log.info("")
        log.info("  %-35s %s", "Best model:", self.config.paths.best_model_path)
        log.info("  %-35s %s", "Last model:", self.config.paths.last_model_path)
        if html_path:
            log.info("  %-35s %s", "HTML report:", html_path)
        if pdf_path:
            log.info("  %-35s %s", "PDF report:", pdf_path)
        log.info(sep)
        log.info("")


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------

def _init_csv_writer(csv_file, history: dict):
    """Initialize CSV writer with header."""
    import csv
    writer = csv.writer(csv_file)
    header = ["epoch"] + list(history.keys())
    writer.writerow(header)
    return writer


def _write_csv_row(writer, epoch: int, history: dict):
    """Write one CSV row."""
    row = [epoch + 1] + [history[k][-1] for k in history.keys()]
    writer.writerow(row)
    writer.flush()


# ---------------------------------------------------------------------------
# Entry-point function
# ---------------------------------------------------------------------------

def run_training_pipeline(
    dataset_path: Optional[Path] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    resume: bool = True,
    generate_report: bool = True,
) -> Dict[str, Any]:
    """Run the full training pipeline.

    This is the main entry point called from ``train_model.py``.
    """
    config = create_config(
        dataset_path=dataset_path,
        epochs=epochs,
        batch_size=batch_size,
    )

    trainer = Trainer(config)
    results = trainer.train(resume=resume, generate_report=generate_report)
    return results
