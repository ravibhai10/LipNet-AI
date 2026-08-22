"""MediaPipe mouth detection and rolling LipNet webcam helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple
import sys
import urllib.request
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


from logging_setup import get_logger

log = get_logger("inference")


APP_DIR = Path(__file__).resolve().parent
try:
    from mediapipe_utils import ensure_model, MOUTH_LANDMARKS
except ModuleNotFoundError:
    # Streamlit runs this file with app/ first on sys.path; ensure the project
    # root is also importable so shared helpers at repo root resolve.
    _PROJECT_ROOT = APP_DIR.parent
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))
    from mediapipe_utils import ensure_model, MOUTH_LANDMARKS
FALLBACK_BOX: Tuple[int, int, int, int] = (80, 190, 220, 236)  # left, top, right, bottom
# Live (VIDEO-mode) detection runs on a downscaled frame: the face_landmarker
# model resizes its input to 192x192 internally, so a ~480-wide frame keeps
# landmark accuracy while cutting the BGR->RGB + mp.Image copy ~2x. The mouth
# box is rescaled back into the caller's frame space so crops, quality scoring
# and overlays all stay in full resolution.
_LIVE_DETECT_WIDTH: int = 480
_LANDMARKER: Any = None  # vision.FaceLandmarker — typed as Any to avoid forward-ref issues
_LIVE_LANDMARKER: Any = None
_LIVE_LANDMARKER_LOCK = threading.Lock()
_LAST_LIVE_TIMESTAMP_MS: int = 0

# Exponential moving average smoothing for the mouth box to prevent jitter.
# A higher alpha = more responsive, lower = smoother. 0.6 balances both.
_BOX_SMOOTHING_ALPHA: float = 0.6
_last_smoothed_box: Optional[Tuple[int, int, int, int]] = None
_box_smooth_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Timing accumulator — tracks running averages for profiling
# ---------------------------------------------------------------------------
class _Timer:
    """Accumulate timing samples and compute running average/min/max.

    Thread-safe: the MediaPipe, preview and WebRTC callback threads all record
    into these shared timers while the UI reads them concurrently.
    """

    def __init__(self, window: int = 300) -> None:
        self._window = window
        self._samples: list[float] = []
        self._total: float = 0.0
        self._current: float = 0.0
        self._lock = threading.Lock()

    def record(self, seconds: float) -> None:
        with self._lock:
            self._current = seconds
            self._samples.append(seconds)
            self._total += seconds
            if len(self._samples) > self._window:
                self._total -= self._samples.pop(0)

    @property
    def avg_ms(self) -> float:
        with self._lock:
            n = len(self._samples)
            return (self._total / n * 1000) if n else 0.0

    @property
    def max_ms(self) -> float:
        with self._lock:
            return (max(self._samples) * 1000) if self._samples else 0.0

    @property
    def min_ms(self) -> float:
        with self._lock:
            return (min(self._samples) * 1000) if self._samples else 0.0

    @property
    def current_ms(self) -> float:
        with self._lock:
            return self._current * 1000.0

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._samples)


# Module-level timers (reset every 300 frames by recv())
_timer_detect = _Timer()
_timer_crop = _Timer()
_timer_annotate = _Timer()
_timer_tensorflow = _Timer()
_timer_preview = _Timer()
_timer_recv = _Timer()
_timer_frame_interval = _Timer()
_frame_counter: int = 0


# ensure_model is provided by mediapipe_utils.ensure_model



def get_landmarker() -> Any:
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


def get_live_landmarker() -> Any:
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
                min_tracking_confidence=0.3,
                min_detection_confidence=0.3,
            )
            _LIVE_LANDMARKER = vision.FaceLandmarker.create_from_options(options)
    return _LIVE_LANDMARKER


def _fallback_box(frame: np.ndarray) -> Tuple[int, int, int, int]:
    """Clamp the legacy LipNet crop rectangle to the supplied frame."""
    height, width = frame.shape[:2]
    left, top, right, bottom = FALLBACK_BOX
    return max(left, 0), max(top, 0), min(right, width), min(bottom, height)


def _smooth_box(box: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    """Apply exponential moving average to the mouth box to reduce jitter."""
    global _last_smoothed_box
    with _box_smooth_lock:
        if _last_smoothed_box is None:
            _last_smoothed_box = box
            return box
        prev = _last_smoothed_box
        alpha = _BOX_SMOOTHING_ALPHA
        smoothed = (
            int(round(alpha * box[0] + (1 - alpha) * prev[0])),
            int(round(alpha * box[1] + (1 - alpha) * prev[1])),
            int(round(alpha * box[2] + (1 - alpha) * prev[2])),
            int(round(alpha * box[3] + (1 - alpha) * prev[3])),
        )
        _last_smoothed_box = smoothed
        return smoothed


def _detect_mouth_box(
    frame: np.ndarray, landmarker: Any, padding: int,
    timestamp_ms: Optional[int] = None,
) -> Optional[Tuple[int, int, int, int]]:
    """Return a padded mouth bounding box, or None when no face is detected."""
    t0 = time.perf_counter()
    detector = landmarker or (get_live_landmarker() if timestamp_ms is not None else get_landmarker())

    # Live detection runs on a downscaled copy (see ``_LIVE_DETECT_WIDTH``);
    # box coordinates are rescaled back to the original frame below.
    height, width = frame.shape[:2]
    det_frame = frame
    if timestamp_ms is not None and width > _LIVE_DETECT_WIDTH:
        det_h = max(1, int(round(height * _LIVE_DETECT_WIDTH / width)))
        det_frame = cv2.resize(
            frame, (_LIVE_DETECT_WIDTH, det_h), interpolation=cv2.INTER_AREA
        )
    rgb_frame = cv2.cvtColor(det_frame, cv2.COLOR_BGR2RGB)
    media_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    if timestamp_ms is None:
        result = detector.detect(media_image)
    else:
        global _LAST_LIVE_TIMESTAMP_MS
        with _LIVE_LANDMARKER_LOCK:
            timestamp_ms = max(timestamp_ms, _LAST_LIVE_TIMESTAMP_MS + 1)
            _LAST_LIVE_TIMESTAMP_MS = timestamp_ms
            result = detector.detect_for_video(media_image, timestamp_ms)
    _timer_detect.record(time.perf_counter() - t0)
    if not result.face_landmarks:
        return None

    det_h, det_w = det_frame.shape[:2]
    sx, sy = width / det_w, height / det_h
    landmarks = result.face_landmarks[0]
    xs: list[int] = [int(landmarks[index].x * det_w) for index in MOUTH_LANDMARKS]
    ys: list[int] = [int(landmarks[index].y * det_h) for index in MOUTH_LANDMARKS]
    left, right = max(int(min(xs) * sx) - padding, 0), min(int(max(xs) * sx) + padding, width)
    top, bottom = max(int(min(ys) * sy) - padding, 0), min(int(max(ys) * sy) + padding, height)
    box = (left, top, right, bottom) if right > left and bottom > top else None
    if box is not None and timestamp_ms is not None:
        box = _smooth_box(box)
    return box


def get_mouth_crop(
    frame: np.ndarray,
    landmarker: Any = None,
    padding: int = 10,
    return_metadata: bool = False,
    timestamp_ms: Optional[int] = None,
) -> Any:
    """Extract a 140x46 grayscale mouth crop, falling back to LipNet's legacy box.

    Set ``return_metadata`` to receive ``(crop, box, used_fallback)`` for drawing
    overlays; the default returns only the crop for backward-compatible callers.
    """
    t0 = time.perf_counter()
    box = _detect_mouth_box(frame, landmarker, padding, timestamp_ms=timestamp_ms)
    used_fallback = box is None
    if box is None:
        box = _fallback_box(frame)
    left, top, right, bottom = box
    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        crop = np.zeros((46, 140), dtype=np.uint8)
    else:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        crop = cv2.resize(crop, (140, 46), interpolation=cv2.INTER_AREA)
    _timer_crop.record(time.perf_counter() - t0)
    if return_metadata:
        return crop, box, used_fallback
    return crop


def annotate_frame_and_crop(
    frame: np.ndarray, landmarker: Any = None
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
    t0 = time.perf_counter()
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
    _timer_annotate.record(time.perf_counter() - t0)
    return annotated, crop


def annotate_live_frame_and_crop_ext(frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int], bool]:
    """Like :func:`annotate_live_frame_and_crop` but also returns the mouth box
    and whether MediaPipe fell back to the legacy crop box.

    Returns ``(annotated, crop, (left, top, right, bottom), used_fallback)`` so
    callers can score crop quality and draw richer overlays without re-running
    the landmarker.
    """
    t0 = time.perf_counter()
    crop, (left, top, right, bottom), used_fallback = get_mouth_crop(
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
    _timer_annotate.record(time.perf_counter() - t0)
    return annotated, crop, (left, top, right, bottom), used_fallback


def predict_rolling_frames(model, frames: list[np.ndarray]) -> Tuple[str, float]:
    """Decode one 75-frame rolling webcam window with LipNet beam search."""
    text, confidence, _ = run_lipnet_inference(model, frames)
    return text, confidence


# Layer indices of the GRID LipNet Sequential built in ``modelutil.load_model``.
# Splitting the stack here lets us time Conv3D / BiLSTM / Softmax separately
# without recomputing any stage (each stage consumes the previous one's output).
_CONV_END_LAYER = 9    # TimeDistributed(Flatten)
_LSTM_END_LAYER = 13   # Dropout after the second BiLSTM
_DENSE_LAYER = 14      # Dense(41, softmax)

# (id(model) -> (conv_stage, lstm_stage, dense_stage)) cache, guarded by a lock.
_STAGE_MODELS: dict[int, tuple[Any, Any, Any]] = {}
_STAGE_MODELS_LOCK = threading.Lock()

STAGE_KEYS = ("preprocess", "conv3d", "bilstm", "softmax", "total")


def _get_stage_models(model):
    """Return three sub-models that share the LipNet weights.

    conv_stage  : (75,46,140,1) input -> TimeDistributed(Flatten) output
    lstm_stage  : (75,6375) conv features -> second Dropout output
    dense_stage : (75,256) BiLSTM features -> softmax logits

    Each stage is built from a fresh ``keras.Input`` by chaining the actual
    (weight-shared) layers. Building a Functional model from another model's
    intermediate KerasTensor fails on Keras 3 when called with eager tensors
    (``tensor_dict`` ``KeyError``), so we reconnect the layers to new inputs.
    """
    with _STAGE_MODELS_LOCK:
        cached = _STAGE_MODELS.get(id(model))
        if cached is not None:
            return cached
        if not model.built:
            warmup = np.zeros((1, 75, 46, 140, 1), dtype=np.float32)
            model.predict(warmup, verbose=0)
        # Derive each stage's input shape from the previous stage's output, so
        # the split stays correct if the architecture ever changes.
        conv_shape = tuple(model.layers[_CONV_END_LAYER].output.shape[1:])
        lstm_shape = tuple(model.layers[_LSTM_END_LAYER].output.shape[1:])

        conv_in = tf.keras.Input(shape=tuple(model.inputs[0].shape[1:]))
        x = conv_in
        for layer in model.layers[:_CONV_END_LAYER + 1]:
            x = layer(x)
        conv_stage = tf.keras.Model(conv_in, x, name="stage_conv")

        lstm_in = tf.keras.Input(shape=conv_shape)
        x = lstm_in
        for layer in model.layers[_CONV_END_LAYER + 1:_LSTM_END_LAYER + 1]:
            x = layer(x)
        lstm_stage = tf.keras.Model(lstm_in, x, name="stage_lstm")

        dense_in = tf.keras.Input(shape=lstm_shape)
        x = model.layers[_DENSE_LAYER](dense_in)
        dense_stage = tf.keras.Model(dense_in, x, name="stage_dense")

        _STAGE_MODELS[id(model)] = (conv_stage, lstm_stage, dense_stage)
        return conv_stage, lstm_stage, dense_stage


def run_lipnet_inference(
    model,
    frames: list[np.ndarray],
    beam_width: int = 25,
    use_prefix_beam: bool = True,
) -> Tuple[str, float, dict[str, Optional[float]]]:
    """Run one 75-frame LipNet inference with per-stage timing (ms).

    Returns ``(text, confidence, stage_times_ms)`` where ``stage_times_ms`` has
    keys ``preprocess``, ``conv3d``, ``bilstm``, ``softmax`` and ``total``. If
    per-stage decomposition is unavailable the stage keys are ``None`` except
    ``preprocess`` and ``total``; the fast single-``predict`` path is always
    used as a fallback so inference never fails because profiling is broken.
    """
    if len(frames) != 75:
        raise ValueError("LipNet requires exactly 75 mouth frames for inference.")
    from utils import decode_prediction

    started = time.perf_counter()
    stage_ms: dict[str, Optional[float]] = {
        "preprocess": None, "conv3d": None, "bilstm": None, "softmax": None, "total": None,
    }

    # ── Preprocess (timed) ──
    p0 = time.perf_counter()
    video = np.asarray(frames, dtype=np.float32)
    if video.ndim == 3:
        video = video[..., np.newaxis]
    mean, std = video.mean(), video.std()
    video = (video - mean) / (std if std > 0 else 1.0)
    batch = np.expand_dims(video, axis=0)
    stage_ms["preprocess"] = (time.perf_counter() - p0) * 1000.0

    # ── Chained stage inference (timed per stage) ──
    try:
        conv_stage, lstm_stage, dense_stage = _get_stage_models(model)
        t0 = time.perf_counter()
        features = conv_stage(batch, training=False)
        stage_ms["conv3d"] = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        lstm_out = lstm_stage(features, training=False)
        stage_ms["bilstm"] = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        probs = dense_stage(lstm_out, training=False)  # (1, 75, 41), batch included
        stage_ms["softmax"] = (time.perf_counter() - t0) * 1000.0
        yhat = probs
    except Exception as exc:
        log.info("Stage-timed inference unavailable (%s); using single predict.", exc)
        t0 = time.perf_counter()
        yhat = model.predict(batch, verbose=0)
        stage_ms["total"] = (time.perf_counter() - t0) * 1000.0
        text, confidence = decode_prediction(yhat, beam_width=beam_width, use_prefix_beam=use_prefix_beam)
        _timer_tensorflow.record(time.perf_counter() - started)
        stage_ms["total"] = (time.perf_counter() - started) * 1000.0
        return text, confidence, stage_ms

    text, confidence = decode_prediction(yhat, beam_width=beam_width, use_prefix_beam=use_prefix_beam)
    stage_ms["total"] = (time.perf_counter() - started) * 1000.0
    _timer_tensorflow.record(time.perf_counter() - started)
    return text, confidence, stage_ms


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
