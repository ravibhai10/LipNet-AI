"""Train a mouth-label classifier from dataset/<letter-or-word>/*.jpg.

Example: python train_model.py --epochs 20
The script writes a reusable model, labels, training history and accuracy graph.
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")  # Training runs without a desktop/Tk display.
import matplotlib.pyplot as plt
import numpy as np

from tensorflow.keras.utils import to_categorical

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, Dense, Flatten, Input, MaxPooling2D, RandomContrast, RandomTranslation,
)
from tensorflow.keras.callbacks import EarlyStopping

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--dataset", default="dataset")
args = parser.parse_args()

DATASET_PATH = Path(args.dataset)


def stratified_split(
    images: np.ndarray, encoded_labels: np.ndarray, label_indices: np.ndarray, validation_count: int
):
    """Make a reproducible validation split without requiring scikit-learn."""
    rng = np.random.default_rng(42)
    train_indices: list[int] = []
    validation_indices: list[int] = []
    movable_indices: list[int] = []
    for label_index in np.unique(label_indices):
        indices = rng.permutation(np.flatnonzero(label_indices == label_index)).tolist()
        validation_indices.append(indices[0])
        train_indices.extend(indices[1:])
        # Keep one example of this label in training even when adding more
        # validation examples for larger datasets.
        movable_indices.extend(indices[1:-1])
    extra_needed = validation_count - len(validation_indices)
    if extra_needed:
        selected = rng.choice(movable_indices, size=extra_needed, replace=False).tolist()
        selected_set = set(selected)
        validation_indices.extend(selected)
        train_indices = [index for index in train_indices if index not in selected_set]
    return (
        images[train_indices], images[validation_indices],
        encoded_labels[train_indices], encoded_labels[validation_indices],
    )

# Labels
labels = sorted([d.name for d in DATASET_PATH.iterdir() if d.is_dir()])
if len(labels) < 2:
    raise SystemExit("Add samples for at least two labels in dataset/<label>/ before training.")

# Data containers
X = []
y = []

# Image size
IMG_SIZE = 64

# Load dataset
for label_index, label in enumerate(labels):

    folder_path = DATASET_PATH / label

    for image_name in folder_path.iterdir():

        image_path = str(image_name)

        # LiveMouthProcessor supplies a grayscale 46x140 mouth crop. Train on
        # that same representation so predictions from the webcam match the
        # collected files even when the original saved samples are colour.
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        # Resize
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        # Normalize
        img = img / 255.0

        X.append(img)
        y.append(label_index)

# Convert to numpy
X = np.array(X)
y = np.array(y)

# A stratified validation split needs every label in both groups. Checking this
# here prevents a model from silently training without one of the collected labels.
if len(y) == 0:
    raise SystemExit("No readable images were found in dataset/<label>/ folders.")
samples_per_label = np.bincount(y, minlength=len(labels))
too_small = [labels[index] for index, count in enumerate(samples_per_label) if count < 2]
if too_small:
    raise SystemExit(
        "Add at least two readable images for every label before training. "
        f"Too few samples: {', '.join(too_small)}"
    )

# One hot encoding
y_one_hot = to_categorical(y, num_classes=len(labels))

# Train test split
if len(X) < 10:
    raise SystemExit("Collect at least 10 mouth samples before training.")
validation_count = max(math.ceil(len(X) * 0.2), len(labels))
if len(X) - validation_count < len(labels):
    raise SystemExit("Collect more samples so every label can appear in training and validation.")
X_train, X_test, y_train, y_test = stratified_split(X, y_one_hot, y, validation_count)

# Balance labels so folders with more saved frames do not dominate prediction.
class_weights = {
    index: float(len(y) / (len(labels) * count))
    for index, count in enumerate(samples_per_label)
}

# Small camera shifts and lighting changes are common between collection and
# webcam use. These layers run only while training, so live inference stays
# fast and the classifier generalizes better than memorising saved frames.
model = Sequential([
    Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    RandomTranslation(height_factor=0.04, width_factor=0.05, fill_mode="nearest"),
    RandomContrast(factor=0.10),
    Conv2D(32, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(128, activation="relu"),
    Dense(len(labels), activation="softmax"),
])

# Compile
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Ensure models folder exists
Path("models").mkdir(exist_ok=True)

# Train
history = model.fit(
    X_train,
    y_train,
    epochs=args.epochs,
    validation_data=(X_test, y_test),
    class_weight=class_weights,
    callbacks=[EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)],
)

# Save model
model.save("models/mouth_label_classifier.keras")
Path("models/mouth_label_labels.json").write_text(json.dumps(labels), encoding="utf-8")
Path("models/mouth_label_history.json").write_text(json.dumps(history.history), encoding="utf-8")

# Per-label held-out validation metrics make weak dataset folders visible.
validation_probabilities = model.predict(X_test, verbose=0)
validation_truth = np.argmax(y_test, axis=1)
validation_predictions = np.argmax(validation_probabilities, axis=1)
per_label_metrics = []
for label_index, label in enumerate(labels):
    mask = validation_truth == label_index
    validation_samples = int(np.sum(mask))
    accuracy = float(np.mean(validation_predictions[mask] == label_index)) if validation_samples else 0.0
    confidence = float(np.mean(np.max(validation_probabilities[mask], axis=1))) if validation_samples else 0.0
    per_label_metrics.append({
        "Label": label,
        "Dataset samples": int(samples_per_label[label_index]),
        "Validation samples": validation_samples,
        "Validation accuracy (%)": round(accuracy * 100, 1),
        "Average confidence (%)": round(confidence * 100, 1),
    })
Path("models/per_label_metrics.json").write_text(json.dumps(per_label_metrics, indent=2), encoding="utf-8")

plt.figure(figsize=(7, 4))
plt.plot(history.history["accuracy"], label="Training accuracy")
plt.plot(history.history["val_accuracy"], label="Validation accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("models/training_accuracy.png", dpi=160)

plt.figure(figsize=(max(7, len(labels) * 0.8), 4))
positions = np.arange(len(labels))
plt.bar(positions - 0.2, [row["Validation accuracy (%)"] for row in per_label_metrics], width=0.4, label="Validation accuracy")
plt.bar(positions + 0.2, [row["Average confidence (%)"] for row in per_label_metrics], width=0.4, label="Average confidence")
plt.xticks(positions, labels, rotation=35, ha="right")
plt.ylabel("Percent")
plt.ylim(0, 100)
plt.grid(axis="y", alpha=0.25)
plt.legend()
plt.tight_layout()
plt.savefig("models/per_label_metrics.png", dpi=160)

print("MODEL TRAINED SUCCESSFULLY - saved model, labels, history, training graph, and per-label metrics.")
