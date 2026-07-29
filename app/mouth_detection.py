"""MediaPipe mouth detection and rolling LipNet webcam helpers."""

from pathlib import Path
from typing import Optional, Tuple
import urllib.request
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR.parent / "models" / "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
MOUTH_LANDMARKS = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
]
FALLBACK_BOX = (80, 190, 220, 236)  # left, top, right, bottom
_LANDMARKER: Optional[vision.FaceLandmarker] = None
_LIVE_LANDMARKER: Optional[vision.FaceLandmarker] = None
_LIVE_LANDMARKER_LOCK = threading.Lock()
_LAST_LIVE_TIMESTAMP_MS = 0


def ensure_model() -> Path:
    """Return the local MediaPipe task model, downloading it when necessary."""
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists():
        print(f"Downloading MediaPipe face landmarker model to {MODEL_PATH}...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


def get_landmarker() -> vision.FaceLandmarker:
    """Create and cache a FaceLandmarker for static images and webcam frames."""
    global _LANDMARKER
    if _LANDMARKER is None:
        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(ensure_model())),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
        )
        _LANDMARKER = vision.FaceLandmarker.create_from_options(options)
    return _LANDMARKER


def get_live_landmarker() -> vision.FaceLandmarker:
    """Create a video-mode tracker for webcam frames.

    VIDEO mode lets MediaPipe track landmarks between adjacent frames, avoiding
    the repeated full single-image detection that causes webcam backlog.
    """
    global _LIVE_LANDMARKER
    with _LIVE_LANDMARKER_LOCK:
        if _LIVE_LANDMARKER is None:
            options = vision.FaceLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(ensure_model())),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                min_tracking_confidence=0.5,
            )
            _LIVE_LANDMARKER = vision.FaceLandmarker.create_from_options(options)
    return _LIVE_LANDMARKER


def _fallback_box(frame: np.ndarray) -> Tuple[int, int, int, int]:
    """Clamp the legacy LipNet crop rectangle to the supplied frame."""
    height, width = frame.shape[:2]
    left, top, right, bottom = FALLBACK_BOX
    return max(left, 0), max(top, 0), min(right, width), min(bottom, height)


def _detect_mouth_box(
    frame: np.ndarray, landmarker: Optional[vision.FaceLandmarker], padding: int,
    timestamp_ms: Optional[int] = None,
) -> Optional[Tuple[int, int, int, int]]:
    """Return a padded mouth bounding box, or None when no face is detected."""
    detector = landmarker or (get_live_landmarker() if timestamp_ms is not None else get_landmarker())
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    media_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    if timestamp_ms is None:
        result = detector.detect(media_image)
    else:
        # The shared live tracker requires monotonic timestamps. monotonic_ns
        # is independent of system clock changes and works for every camera.
        global _LAST_LIVE_TIMESTAMP_MS
        with _LIVE_LANDMARKER_LOCK:
            timestamp_ms = max(timestamp_ms, _LAST_LIVE_TIMESTAMP_MS + 1)
            _LAST_LIVE_TIMESTAMP_MS = timestamp_ms
            result = detector.detect_for_video(media_image, timestamp_ms)
    if not result.face_landmarks:
        return None

    height, width = frame.shape[:2]
    landmarks = result.face_landmarks[0]
    xs = [int(landmarks[index].x * width) for index in MOUTH_LANDMARKS]
    ys = [int(landmarks[index].y * height) for index in MOUTH_LANDMARKS]
    left, right = max(min(xs) - padding, 0), min(max(xs) + padding, width)
    top, bottom = max(min(ys) - padding, 0), min(max(ys) + padding, height)
    return (left, top, right, bottom) if right > left and bottom > top else None


def get_mouth_crop(
    frame: np.ndarray,
    landmarker: Optional[vision.FaceLandmarker] = None,
    padding: int = 10,
    return_metadata: bool = False,
    timestamp_ms: Optional[int] = None,
):
    """Extract a 140x46 grayscale mouth crop, falling back to LipNet's legacy box.

    Set ``return_metadata`` to receive ``(crop, box, used_fallback)`` for drawing
    overlays; the default returns only the crop for backward-compatible callers.
    """
    box = _detect_mouth_box(frame, landmarker, padding, timestamp_ms=timestamp_ms)
    used_fallback = box is None
    box = box or _fallback_box(frame)
    left, top, right, bottom = box
    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        crop = np.zeros((46, 140), dtype=np.uint8)
    else:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        crop = cv2.resize(crop, (140, 46), interpolation=cv2.INTER_AREA)
    if return_metadata:
        return crop, box, used_fallback
    return crop


def annotate_frame_and_crop(
    frame: np.ndarray, landmarker: Optional[vision.FaceLandmarker] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Return an annotated BGR webcam frame and its separate grayscale mouth crop."""
    crop, (left, top, right, bottom), _ = get_mouth_crop(
        frame, landmarker=landmarker, return_metadata=True
    )
    annotated = frame.copy()
    cv2.rectangle(annotated, (left, top), (right, bottom), (0, 255, 0), 2)
    cv2.putText(
        annotated, "Mouth", (left, max(top - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (0, 255, 0), 2,
    )
    return annotated, crop


def annotate_live_frame_and_crop(frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Track a webcam frame using MediaPipe VIDEO mode instead of IMAGE mode."""
    crop, (left, top, right, bottom), _ = get_mouth_crop(
        frame,
        return_metadata=True,
        timestamp_ms=time.monotonic_ns() // 1_000_000,
    )
    annotated = frame.copy()
    cv2.rectangle(annotated, (left, top), (right, bottom), (0, 255, 0), 2)
    cv2.putText(
        annotated, "Mouth", (left, max(top - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (0, 255, 0), 2,
    )
    return annotated, crop


def predict_rolling_frames(model, frames: list[np.ndarray]) -> Tuple[str, float]:
    """Decode one 75-frame rolling webcam window with LipNet beam search."""
    if len(frames) != 75:
        raise ValueError("LipNet requires exactly 75 mouth frames for inference.")
    from utils import decode_prediction

    video = np.asarray(frames, dtype=np.float32)
    if video.ndim == 3:
        video = video[..., np.newaxis]
    mean, std = video.mean(), video.std()
    video = (video - mean) / (std if std > 0 else 1.0)
    yhat = model.predict(np.expand_dims(video, axis=0), verbose=0)
    text, confidence = decode_prediction(yhat)
    return text, confidence


def main() -> None:
    """Run a local OpenCV webcam preview with annotated mouth detection."""
    cap = cv2.VideoCapture(0)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotated, crop = annotate_frame_and_crop(cv2.flip(frame, 1))
            cv2.imshow("Webcam", annotated)
            cv2.imshow("Mouth Crop", crop)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
