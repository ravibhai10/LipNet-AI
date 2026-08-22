"""Interpretability helpers for visualizing LipNet's last Conv3D activations.

Exposes three complementary tools:

- :func:`get_frame_attention`  — per-frame temporal saliency (original API).
- :func:`gradcam_heatmap`      — GradCAM spatial attribution for a target
  character class; one backward pass, cheap enough for live use.
- :func:`scorecam_heatmap`     — ScoreCAM-style channel-weighted attribution
  over the top-K conv channels (bounded cost, no gradients needed).

All return a normalized ``(H, W)`` float heatmap in ``0..1`` so callers can
render the original crop, the raw map and an overlay side by side.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import tensorflow as tf


def _last_conv_layer(model: tf.keras.Model) -> tf.keras.layers.Layer:
    conv_layers = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Conv3D)]
    if not conv_layers:
        raise ValueError("No Conv3D layer was found in the LipNet model.")
    return conv_layers[-1]


def _target_index(model: tf.keras.Model, probabilities: tf.Tensor, class_index: Optional[int]) -> int:
    """Choose the gradient target: explicit class, else the argmax character.

    The LipNet vocabulary includes a leading blank/unk and a trailing blank; the
    argmax over the character range (index 1..vocab-2) is the most informative
    target when no class is supplied.
    """
    if class_index is not None:
        return int(class_index)
    probs = probabilities[0] if probabilities.ndim > 1 else probabilities
    if probs.ndim == 2:  # (time, vocab)
        probs = tf.reduce_mean(probs, axis=0)
    return int(tf.argmax(probs[1:-1]) + 1)


def get_frame_attention(model: tf.keras.Model, frames: tf.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Return per-frame saliency and spatial heatmaps from the final Conv3D block.

    This is activation-based evidence, not a trained transformer-attention map.
    Higher values indicate stronger final convolutional features for that frame.
    """
    conv_layers = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Conv3D)]
    if not conv_layers:
        raise ValueError("No Conv3D layer was found in the LipNet model.")
    batch_frames = tf.expand_dims(frames, axis=0)
    # Keras 3 Sequential models receive their symbolic input only after a call.
    model(batch_frames, training=False)
    intermediate = tf.keras.Model(model.inputs, conv_layers[-1].output)
    activations = intermediate(batch_frames, training=False)
    heatmaps = tf.reduce_mean(tf.abs(activations), axis=-1)[0]  # T, H, W
    scores = tf.reduce_mean(heatmaps, axis=(1, 2))
    scores = scores / tf.maximum(tf.reduce_max(scores), 1e-6)
    return scores.numpy(), heatmaps.numpy()


def gradcam_heatmap(
    model: tf.keras.Model,
    frames: tf.Tensor,
    class_index: Optional[int] = None,
    target_size: Optional[tuple[int, int]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """GradCAM heatmap over the last Conv3D block.

    Parameters
    ----------
    frames:
        (T, H, W, C) preprocessed input (already normalized).
    class_index:
        Optional target character class; defaults to the model's argmax.
    target_size:
        ``(height, width)`` to resize the heatmap to, e.g. ``(46, 140)``.

    Returns
    -------
    heatmap:
        ``(target_h, target_w)`` float32 in 0..1, averaged across frames.
    frame_scores:
        ``(T,)`` per-frame saliency in 0..1.
    """
    batch_frames = tf.expand_dims(frames, axis=0)
    model(batch_frames, training=False)  # ensure built
    conv_layer = _last_conv_layer(model)

    # Keras 3 functional/sub-model calls execute through tf.function boundaries
    # that a GradientTape cannot differentiate through (the tape returns None
    # for intermediate sources). Walking the layers directly on the eager
    # tensor keeps every op inside the tape, so GradCAM gradients are computed.
    with tf.GradientTape() as tape:
        x = batch_frames
        activations = None
        for layer in model.layers:
            x = layer(x, training=False)
            if layer is conv_layer:
                activations = x
        predictions = x                                        # (1, T, V)
        target = _target_index(model, predictions, class_index)
        score = tf.reduce_mean(predictions[:, :, target])

    gradients = tape.gradient(score, activations)              # (1, T, h, w, C)
    if gradients is None:
        raise ValueError("GradCAM could not compute gradients for the LipNet model.")
    channel_weights = tf.reduce_mean(gradients, axis=(1, 2, 3))     # (1, C)
    weighted = tf.reduce_sum(
        activations[0] * channel_weights[0][None, None, :], axis=-1
    )                                                               # (T, h, w)
    heatmap = tf.nn.relu(weighted)
    frame_scores = tf.reduce_mean(heatmap, axis=(1, 2))
    frame_scores = frame_scores / tf.maximum(tf.reduce_max(frame_scores), 1e-6)

    spatial = tf.reduce_mean(heatmap, axis=0)                       # (h, w)
    spatial = tf.nn.relu(spatial)
    spatial = spatial / tf.maximum(tf.reduce_max(spatial), 1e-6)
    if target_size is not None:
        spatial = tf.image.resize(
            spatial[..., None], size=target_size, method="bilinear"
        )[..., 0]
    return spatial.numpy(), frame_scores.numpy()


def scorecam_heatmap(
    model: tf.keras.Model,
    frames: tf.Tensor,
    class_index: Optional[int] = None,
    top_k: int = 12,
    target_size: Optional[tuple[int, int]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """ScoreCAM-style attribution over the top-K most activated conv channels.

    Each channel's (upsampled) activation masks the input; the channel is
    weighted by the softmax class score it produces. Only ``top_k`` channels
    are evaluated so the cost stays bounded (``top_k`` forward passes).

    Returns ``(heatmap (target_h, target_w) in 0..1, frame_scores (T,))``.
    """
    batch_frames = tf.expand_dims(frames, axis=0)                    # (1, T, H, W, 1)
    model(batch_frames, training=False)
    conv_layer = _last_conv_layer(model)
    intermediate = tf.keras.Model(model.inputs, conv_layer.output)

    predictions = model(batch_frames, training=False)
    target = _target_index(model, predictions, class_index)
    activations = intermediate(batch_frames, training=False)         # (1, T, h, w, C)
    _, _t_len, h, w, c = activations.shape

    mean_activation = tf.reduce_mean(tf.abs(activations), axis=(1, 2, 3))[0]  # (C,)
    k = min(top_k, int(c))
    top_channels = tf.math.top_k(mean_activation, k=k).indices.numpy()

    input_h, input_w = int(frames.shape[1]), int(frames.shape[2])
    saliency = tf.zeros((h, w), dtype=tf.float32)
    for channel in top_channels:
        # Per-channel spatial activation averaged over time.
        channel_map = tf.reduce_mean(activations[0, :, :, :, channel], axis=0)  # (h, w)
        channel_map = channel_map / tf.maximum(tf.reduce_max(tf.abs(channel_map)), 1e-6)
        mask = tf.image.resize(
            channel_map[..., None], size=(input_h, input_w), method="bilinear"
        )[..., 0]                                                     # (H, W)
        masked_frames = batch_frames[0, :, :, :, 0] * mask[None, :, :]  # (T, H, W)
        masked_batch = tf.expand_dims(masked_frames[..., None], axis=0)  # (1, T, H, W, 1)
        score = model(masked_batch, training=False)[:, :, target]
        weight = tf.reduce_mean(score)
        saliency += weight * channel_map

    saliency = tf.nn.relu(saliency)
    saliency = saliency / tf.maximum(tf.reduce_max(saliency), 1e-6)
    if target_size is not None:
        saliency = tf.image.resize(saliency[..., None], size=target_size, method="bilinear")[..., 0]

    # Per-frame saliency from the last Conv3D activation magnitude.
    frame_scores = tf.reduce_mean(tf.abs(activations), axis=(2, 3, 4))[0]
    frame_scores = frame_scores / tf.maximum(tf.reduce_max(frame_scores), 1e-6)
    return saliency.numpy(), frame_scores.numpy()
