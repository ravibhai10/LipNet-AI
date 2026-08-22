"""Training configuration and hyperparameters.

Centralises every tunable setting so experiments are reproducible
and switching between runs only requires editing this single file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Project root discovery
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# GRID vocabulary (must match app/utils.py exactly)
# ---------------------------------------------------------------------------
VOCAB: str = "abcdefghijklmnopqrstuvwxyz'?!123456789 "
# StringLookup with oov_token adds 1 entry → 40 vocab classes
# Plus 1 for CTC blank → 41 total output units
NUM_CLASSES: int = len(VOCAB) + 2  # 39 chars + OOV(1) + blank(1) = 41


# ---------------------------------------------------------------------------
# Output directories  (they live under the project root)
# ---------------------------------------------------------------------------
@dataclass
class Paths:
    """All output directories used by the training pipeline."""

    # Root output directory
    root: Path = PROJECT_ROOT

    # Model artefacts
    models: Path = field(default_factory=lambda: PROJECT_ROOT / "models")

    # Training-time directories
    logs:    Path = field(default_factory=lambda: PROJECT_ROOT / "logs")
    weights: Path = field(default_factory=lambda: PROJECT_ROOT / "weights")
    reports: Path = field(default_factory=lambda: PROJECT_ROOT / "reports")
    plots:   Path = field(default_factory=lambda: PROJECT_ROOT / "plots")

    # Dataset
    data: Path = field(default_factory=lambda: PROJECT_ROOT / "data")

    # --- Saved model filenames ---
    best_model:       str = "lipnet_model.keras"
    last_model:       str = "last_model.keras"
    labels_file:      str = "lipnet_labels.json"
    history_file:     str = "lipnet_history.json"

    @property
    def best_model_path(self) -> Path:
        return self.models / self.best_model

    @property
    def last_model_path(self) -> Path:
        return self.models / self.last_model

    @property
    def labels_path(self) -> Path:
        return self.models / self.labels_file

    @property
    def history_path(self) -> Path:
        return self.models / self.history_file

    def create_directories(self) -> None:
        """Ensure every output directory exists on disk."""
        for directory in (self.models, self.logs, self.weights, self.reports, self.plots):
            directory.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Video / input parameters
# ---------------------------------------------------------------------------
@dataclass
class VideoConfig:
    """Input video parameters matching the original LipNet architecture."""

    num_frames: int = 75                # temporal dimension T
    target_height: int = 46             # spatial height H
    target_width: int = 140             # spatial width W
    num_channels: int = 1               # grayscale

    @property
    def input_shape(self) -> tuple[int, int, int, int]:
        """Returns (T, H, W, C) ready for the Keras Input layer."""
        return (self.num_frames, self.target_height, self.target_width, self.num_channels)


# ---------------------------------------------------------------------------
# Dataset split ratios
# ---------------------------------------------------------------------------
@dataclass
class SplitConfig:
    """Dataset split proportions (must sum to 1.0)."""

    train: float = 0.70
    val:   float = 0.15
    test:  float = 0.15

    def __post_init__(self) -> None:
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split proportions must sum to 1.0, got {total}")


# ---------------------------------------------------------------------------
# Data augmentation (training only)
# ---------------------------------------------------------------------------
@dataclass
class AugmentationConfig:
    """Parameters for on-device data augmentation during training.

    Applied per-frame to preserve lip-movement structure while
    introducing useful variation.
    """

    random_brightness_max_delta: float = 0.15
    random_contrast_lower:       float = 0.80
    random_contrast_upper:       float = 1.20


# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------
@dataclass
class TrainingConfig:
    """Hyperparameters that control the training run."""

    # --- Core ---
    epochs: int = 50
    batch_size: int = 32
    random_seed: int = 42

    # --- Optimiser ---
    initial_learning_rate: float = 1e-3
    min_learning_rate: float = 1e-6
    weight_decay: float = 1e-4

    # --- Learning-rate schedule ---
    warmup_epochs: int = 5
    cosine_decay_epochs: int = 45  # total - warmup

    # --- Early stopping ---
    early_stopping_patience: int = 12
    early_stopping_monitor: str = "val_loss"

    # --- ReduceLROnPlateau ---
    reduce_lr_patience: int = 6
    reduce_lr_factor: float = 0.5
    reduce_lr_min_delta: float = 1e-4

    # --- Gradient clipping ---
    gradient_clip_norm: Optional[float] = 1.0

    # --- Mixed precision ---
    mixed_precision: str = "mixed_float16"  # "float32" to disable

    # --- CTC ---
    beam_width: int = 25

    # --- Checkpointing ---
    save_best_only: bool = True
    monitor_metric: str = "val_loss"
    monitor_mode: str = "min"


# ---------------------------------------------------------------------------
# Combined configuration
# ---------------------------------------------------------------------------
@dataclass
class Config:
    """Top-level configuration that groups every sub-config."""

    paths: Paths = field(default_factory=Paths)
    video: VideoConfig = field(default_factory=VideoConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    augment: AugmentationConfig = field(default_factory=AugmentationConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def __post_init__(self) -> None:
        self.paths.create_directories()

    @property
    def num_classes(self) -> int:
        return NUM_CLASSES

    @property
    def vocab(self) -> str:
        return VOCAB

    @property
    def steps_per_epoch(self) -> Optional[int]:
        return None  # let Keras infer from dataset cardinality

    @property
    def log_dir(self) -> str:
        """TensorBoard log directory for this run."""
        from datetime import datetime
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        return str(self.paths.logs / f"run_{ts}")


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------
def create_config(
    *,
    dataset_path: Optional[Path] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
) -> Config:
    """Build a Config with sensible defaults plus selective overrides."""
    cfg = Config()
    if dataset_path is not None:
        cfg.paths.data = dataset_path
    if epochs is not None:
        cfg.training.epochs = epochs
        cfg.training.cosine_decay_epochs = max(0, epochs - cfg.training.warmup_epochs)
    if batch_size is not None:
        cfg.training.batch_size = batch_size
    cfg.paths.create_directories()
    return cfg
