"""Interpretability helpers for visualizing LipNet's last Conv3D activations."""

import numpy as np
import tensorflow as tf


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
