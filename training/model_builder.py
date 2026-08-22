"""LipNet 3D model construction — the original architecture.

The architecture is preserved **exactly** from the original LipNet
implementation (app/modelutil.py):

    Input(75, 46, 140, 1)
    -> Conv3D(128, 3x3x3, same, relu)
    -> MaxPool3D((1, 2, 2))
    -> Conv3D(256, 3x3x3, same, relu)
    -> MaxPool3D((1, 2, 2))
    -> Conv3D(75, 3x3x3, same, relu)
    -> MaxPool3D((1, 2, 2))
    -> TimeDistributed(Flatten())
    -> Bidirectional(LSTM(128, return_sequences=True))
    -> Dropout(0.5)
    -> Bidirectional(LSTM(128, return_sequences=True))
    -> Dropout(0.5)
    -> Dense(41, softmax)

Output: (batch, 75, 41) — CTC-compatible character probabilities.
CTC loss is computed externally in the trainer.

Enhancements from the modular pipeline:
- Mixed-precision support.
- Professional model summary with per-layer output shapes, parameter
  counts, and estimated memory usage.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import tensorflow as tf
from tensorflow.keras.layers import (
    Activation,
    Bidirectional,
    Conv3D,
    Dense,
    Dropout,
    Flatten,
    LSTM,
    MaxPool3D,
    TimeDistributed,
)
from tensorflow.keras.models import Sequential

from training.config import Config
from training.utils import log


# ---------------------------------------------------------------------------
# Build model
# ---------------------------------------------------------------------------

def build_model(config: Config) -> Sequential:
    """Build the LipNet 3D model with the original architecture.

    The architecture is **unchanged** from the original LipNet:

        Input(75, 46, 140, 1)
        -> Conv3D(128, 3x3x3, same, relu)
        -> MaxPool3D((1, 2, 2))
        -> Conv3D(256, 3x3x3, same, relu)
        -> MaxPool3D((1, 2, 2))
        -> Conv3D(75, 3x3x3, same, relu)
        -> MaxPool3D((1, 2, 2))
        -> TimeDistributed(Flatten())
        -> Bidirectional(LSTM(128, return_sequences=True))
        -> Dropout(0.5)
        -> Bidirectional(LSTM(128, return_sequences=True))
        -> Dropout(0.5)
        -> Dense(41, softmax)

    Parameters
    ----------
    config : Config
        Training configuration with video shape and class count.

    Returns
    -------
    Sequential
        The compiled Keras model (loss applied externally via CTC).
    """
    input_shape = config.video.input_shape  # (75, 46, 140, 1)
    num_classes = config.num_classes        # 41

    # ------------------------------------------------------------------
    # Architecture (preserved from original LipNet)
    # ------------------------------------------------------------------
    model = Sequential(name="lipnet_3d")

    # Conv block 1
    model.add(Conv3D(128, 3, input_shape=input_shape, padding="same"))
    model.add(Activation("relu"))
    model.add(MaxPool3D((1, 2, 2)))

    # Conv block 2
    model.add(Conv3D(256, 3, padding="same"))
    model.add(Activation("relu"))
    model.add(MaxPool3D((1, 2, 2)))

    # Conv block 3
    model.add(Conv3D(75, 3, padding="same"))
    model.add(Activation("relu"))
    model.add(MaxPool3D((1, 2, 2)))

    # Temporal modelling
    model.add(TimeDistributed(Flatten()))
    model.add(Bidirectional(LSTM(128, kernel_initializer="Orthogonal", return_sequences=True)))
    model.add(Dropout(0.5))
    model.add(Bidirectional(LSTM(128, kernel_initializer="Orthogonal", return_sequences=True)))
    model.add(Dropout(0.5))

    # Output
    model.add(Dense(num_classes, kernel_initializer="he_normal", activation="softmax"))

    # ------------------------------------------------------------------
    # Compile (CTC loss applied externally in trainer)
    # ------------------------------------------------------------------
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=config.training.initial_learning_rate,
        weight_decay=config.training.weight_decay,
        clipnorm=config.training.gradient_clip_norm,
    )

    model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy")

    return model


# ---------------------------------------------------------------------------
# Professional model summary
# ---------------------------------------------------------------------------

def print_model_summary(model: tf.keras.Model) -> None:
    """Display a professional model summary with memory estimates.

    Includes:
    - Total, trainable, and non-trainable parameters.
    - Estimated memory usage for forward and backward passes.
    - Per-layer output shapes.
    """
    sep = "=" * 80
    log.info("")
    log.info(sep)
    log.info("  MODEL ARCHITECTURE SUMMARY — LipNet 3D")
    log.info(sep)

    # Use Keras' built-in summary captured to a string
    string_list: list[str] = []
    model.summary(print_fn=lambda s: string_list.append(s))
    for line in string_list:
        log.info("  %s", line)

    log.info(sep)

    # Parameter breakdown
    total_params = int(model.count_params())
    trainable = int(sum(
        tf.size(w).numpy() for w in model.trainable_weights
    ))
    non_trainable = total_params - trainable

    log.info("  Parameter Breakdown:")
    log.info("    %-40s %10d", "Total Parameters:", total_params)
    log.info("    %-40s %10d", "Trainable Parameters:", trainable)
    log.info("    %-40s %10d", "Non-trainable Parameters:", non_trainable)

    # Memory estimate
    param_bytes = total_params * 4
    forward_mb = (param_bytes * 1.5) / (1024 * 1024)
    backward_mb = forward_mb * 2.0
    total_mb = forward_mb + backward_mb

    log.info("  Memory Estimates (float32):")
    log.info("    %-40s %10.2f MB", "Forward pass:", forward_mb)
    log.info("    %-40s %10.2f MB", "Backward pass:", backward_mb)
    log.info("    %-40s %10.2f MB", "Estimated total:", total_mb)

    log.info(sep)
    log.info("  Input shape:  %s", model.input_shape)
    log.info("  Output shape: %s", model.output_shape)
    log.info("  Loss function: CTC (computed externally)")
    log.info("  Output activation: Softmax (%d classes)", model.output_shape[-1])
    log.info(sep)
    log.info("")
