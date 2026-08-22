from pathlib import Path
import urllib.request

# Centralised MediaPipe task model URL and helpers used across the project.
APP_ROOT = Path(__file__).resolve().parent
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = APP_ROOT / "models" / "face_landmarker.task"

# Canonical mouth landmark indices used by the pipeline and app helpers.
# Use the smaller consistent ring of mouth points (as used in mouth_detection)
MOUTH_LANDMARKS = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
]

from training.dataset_normalizer import scan_and_normalize_dataset


def ensure_model() -> Path:
    """Return the local MediaPipe task model, downloading it when necessary.

    Downloads to the repository's models/ directory and returns the Path.
    This helper centralises the download behaviour so callers don't duplicate
    the URL/path logic.
    """
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists():
        print(f"Downloading MediaPipe face landmarker model to {MODEL_PATH}...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


def get_dataset_labels(dataset_root: Path | str = "dataset") -> list[str]:
    """Return sorted dataset label directories consumed by training/inference.

    Uses the dataset normalizer to:
    1. Parse every dataset folder name and remove only the LAST numeric suffix
       (e.g., "you_1" → "you", "thank_you_12" → "thank_you")
    2. Merge all recording folders belonging to the same class
    3. Return normalized class names (not folder names)

    Rules:
    - Skip 'rejected' and directories starting with '_'.
    - Only include directories that contain at least one image file.
    """
    root = Path(dataset_root)
    if not root.exists():
        return []

    class_map, class_names = scan_and_normalize_dataset(root)
    return class_names
