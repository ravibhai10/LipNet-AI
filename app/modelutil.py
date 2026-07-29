"""LipNet model construction and checkpoint loading."""

from pathlib import Path

from tensorflow.keras.layers import Activation, Bidirectional, Conv3D, Dense, Dropout, Flatten, LSTM, MaxPool3D, TimeDistributed
from tensorflow.keras.models import Sequential


CHECKPOINT_PATH = Path(__file__).resolve().parent.parent / "models" / "checkpoint"


def load_model() -> Sequential:
    """Build the unchanged LipNet architecture and load its pretrained checkpoint."""
    model = Sequential()
    model.add(Conv3D(128, 3, input_shape=(75, 46, 140, 1), padding="same"))
    model.add(Activation("relu"))
    model.add(MaxPool3D((1, 2, 2)))
    model.add(Conv3D(256, 3, padding="same"))
    model.add(Activation("relu"))
    model.add(MaxPool3D((1, 2, 2)))
    model.add(Conv3D(75, 3, padding="same"))
    model.add(Activation("relu"))
    model.add(MaxPool3D((1, 2, 2)))
    model.add(TimeDistributed(Flatten()))
    model.add(Bidirectional(LSTM(128, kernel_initializer="Orthogonal", return_sequences=True)))
    model.add(Dropout(0.5))
    model.add(Bidirectional(LSTM(128, kernel_initializer="Orthogonal", return_sequences=True)))
    model.add(Dropout(0.5))
    model.add(Dense(41, kernel_initializer="he_normal", activation="softmax"))
    # The bundled GRID checkpoint is TensorFlow's legacy checkpoint format
    # (checkpoint.index + checkpoint.data-*). Keras 3 only accepts .keras/.h5
    # through ``load_weights``, so restore it through tf.train.Checkpoint.
    import tensorflow as tf
    tf.train.Checkpoint(model=model).restore(str(CHECKPOINT_PATH)).expect_partial()
    return model
