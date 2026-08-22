"""Streamlit interface for GRID LipNet dataset and webcam demonstrations."""

import os
import sys

# Ensure this app's directory is FIRST on sys.path so the flat sibling modules
# imported below (utils, mouth_detection, dataset_stats, ...) resolve from app/
# regardless of the launch working directory.  Streamlit only inserts the script
# *file* path (a no-op for imports), so without this a stray root-level module
# with a matching name (e.g. dataset_stats.py) can shadow the real one.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from datetime import datetime
from io import BytesIO, StringIO
import csv
from pathlib import Path
from typing import Optional
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import json
import tempfile
import threading
import subprocess
import sys
import time

import cv2
import imageio
import numpy as np
import queue
import streamlit as st
import tensorflow as tf
import av
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer
import utils
import ui

from modelutil import CHECKPOINT_PATH, load_model
from mouth_detection import annotate_frame_and_crop, get_mouth_crop, predict_rolling_frames
from mouth_detection import run_lipnet_inference
from mouth_detection import (
    _timer_detect, _timer_crop, _timer_annotate,
    _timer_tensorflow, _timer_preview, _timer_recv, _timer_frame_interval, _frame_counter,
)
try:
    from mouth_detection import annotate_live_frame_and_crop
except ImportError:
    # Allows a safe startup during a hot reload if an older helper module is
    # momentarily cached. The next reload uses the faster video-mode tracker.
    annotate_live_frame_and_crop = annotate_frame_and_crop
from custom_classifier import (
    LABELS_PATH as CUSTOM_LABELS_PATH,
    MODEL_PATH as CUSTOM_MODEL_PATH,
    load_custom_classifier,
    preprocess_crop,
)
from sequence_prediction import load_sequence_classifier, predict_sequence
from attention import get_frame_attention, gradcam_heatmap
from hardware import get_hardware_info, format_bytes
from logging_setup import get_logger
from performance import get_perf_monitor, TIMELINE_STEPS
from prediction_filter import PipelineState, state_for, state_badge_html
from background import start_async, get_async, clear_async
from quality_scorer import MouthQualityScorer, QualityReport
from dataset_validator import DatasetValidator
from dataset_stats import render_dataset_stats, render_quality_audit_button, render_quality_thresholds
from review_screen import (
    render_review_screen,
    render_training_report_viewer,
    render_versions_panel,
)
from autobuild_screen import render_autobuild_screen
from prediction_log import (
    PREDICTION_LOG_PATH,
    append_prediction_log,
    clear_prediction_log,
    load_prediction_log,
    prediction_log_summary,
)

LOGGER = get_logger("webcam")

# Minimum softmax confidence for the sequence model's single-pass prediction.
# Below this the live UI asks the user to repeat the word.  It never blends or
# re-weights predictions (no frame averaging, no multi-word voting).
_SEQUENCE_MIN_CONF = 0.55

# Demo Visualization Panel
from nn_visualization import render_nn_walkthrough

# Keep imports resilient to Streamlit's hot-reload module cache. The original
# project utilities already provide these core values/functions; optional newer
# helpers are resolved below with local fallbacks.
ALIGNMENT_DIR = utils.ALIGNMENT_DIR
DATA_DIR = utils.DATA_DIR
calculate_wer = utils.calculate_wer
decode_prediction = utils.decode_prediction
load_data = utils.load_data
load_video = utils.load_video
num_to_char = utils.num_to_char


APP_DIR = Path(__file__).resolve().parent
INPUT_SHAPE = (75, 46, 140, 1)
DATASET_ROOT = APP_DIR.parent / "dataset"
DATASET_MANIFEST_PATH = DATASET_ROOT / "saved_samples.json"
CUSTOM_HISTORY_PATH = APP_DIR.parent / "models" / "mouth_label_history.json"
DATASET_WRITE_LOCK = threading.Lock()
WORD_BURST_FRAME_COUNT = 120
_dataset_validator = DatasetValidator(DATASET_ROOT)


def _dataset_label_dirs() -> list[Path]:
    """Label folders actually consumed by training.

    Skips the auto-rejection folder, internal underscore-prefixed working dirs
    (``_pending``, ...) and pipeline data folders (``stats``, ``splits``,
    ``versions``) that contain no images.
    """
    if not DATASET_ROOT.exists():
        return []
    dirs: list[Path] = []
    for d in sorted(DATASET_ROOT.iterdir()):
        if not d.is_dir() or d.name == "rejected" or d.name.startswith("_"):
            continue
        if any(f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
               for f in d.iterdir()):
            dirs.append(d)
    return dirs


def burn_subtitles(input_path: str, text: str) -> bytes:
    """Use the optional video subtitle helper without ever blocking app startup."""
    helper = getattr(utils, "burn_subtitles", None)
    if helper is not None:
        return helper(input_path, text)
    # This fallback keeps video prediction usable if Streamlit temporarily
    # reloads an older utils module. A normal restart restores subtitle export.
    st.warning("Subtitle export helper is reloading; returning the original video this time.")
    return Path(input_path).read_bytes()


def make_fixed_length_frames(frames: tf.Tensor, target_length: int = 75) -> tf.Tensor:
    """Use the utility helper when available, otherwise pad/sample locally."""
    helper = getattr(utils, "make_fixed_length_frames", None)
    if helper is not None:
        return helper(frames, target_length)
    frame_count = int(tf.shape(frames)[0].numpy())
    if frame_count < 1:
        raise ValueError("The uploaded video contains no readable frames.")
    indices = tf.cast(tf.linspace(0.0, float(frame_count - 1), target_length), tf.int32)
    return tf.gather(frames, indices)


def get_custom_validation_accuracy() -> Optional[float]:
    """Return the latest saved validation accuracy of the custom label model."""
    if not CUSTOM_HISTORY_PATH.exists():
        return None
    try:
        history = json.loads(CUSTOM_HISTORY_PATH.read_text(encoding="utf-8"))
        # The key is val_sparse_categorical_accuracy (Keras naming), not val_accuracy
        values = history.get("val_sparse_categorical_accuracy") or history.get("val_accuracy", [])
        return float(values[-1]) if values else None
    except (OSError, ValueError, json.JSONDecodeError):
        return None


@st.cache_resource
def get_model():
    """Load and cache the pretrained LipNet model for the Streamlit session."""
    return load_model()


def get_history() -> list[dict]:
    """Return the session's mutable list of prediction history records."""
    if "history" not in st.session_state:
        st.session_state["history"] = []
    return st.session_state["history"]


def append_history(
    prediction: str,
    confidence: float,
    wer: Optional[float],
    *,
    inference_time_ms: Optional[float] = None,
    quality_score: Optional[float] = None,
    latency_ms: Optional[float] = None,
    fps: Optional[float] = None,
    state: Optional[str] = None,
) -> None:
    """Store one prediction using the common history record schema.

    Extra telemetry fields are optional keyword-only arguments so every existing
    caller keeps working unchanged; the full-history table and metrics dashboard
    simply show ``—`` when a field is absent.

    Each record is also appended to the persistent on-disk prediction log
    (``logs/predictions.jsonl``) with a running average confidence, so the user
    can review what the model predicted — and how confidently — even after the
    session is closed.
    """
    record = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "prediction": prediction,
        "confidence": round(float(confidence), 4),
        "wer": None if wer is None else round(float(wer), 4),
        "inference_time_ms": None if inference_time_ms is None else round(float(inference_time_ms), 1),
        "quality_score": None if quality_score is None else round(float(quality_score), 1),
        "latency_ms": None if latency_ms is None else round(float(latency_ms), 1),
        "fps": None if fps is None else round(float(fps), 1),
        "state": state,
    }
    get_history().append(record)
    append_prediction_log(record)


def _prediction_log_csv(records: list[dict]) -> str:
    """Serialize the persisted prediction log to CSV text for download."""
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=[
        "ts", "prediction", "confidence", "avg_conf", "wer",
        "inference_time_ms", "quality_score", "latency_ms", "fps", "state",
    ])
    writer.writeheader()
    for rec in records:
        writer.writerow({k: rec.get(k) for k in writer.fieldnames})
    return buf.getvalue()


def speak_prediction(text: str) -> Optional[bytes]:
    """Create an English MP3 in memory for a non-empty prediction.

    gTTS is used only when the viewer requests it, keeping camera inference fast.
    It needs an active internet connection to reach Google's TTS service.
    """
    clean_text = text.strip()
    if not clean_text or clean_text.lower().startswith(("collecting", "inference error")):
        return None
    try:
        from gtts import gTTS
        output = BytesIO()
        gTTS(text=clean_text, lang="en").write_to_fp(output)
        return output.getvalue()
    except (ImportError, OSError, ValueError) as error:
        st.warning(f"Text-to-speech could not be generated: {error}")
        return None


def render_tts_player(prediction: str, key: str) -> None:
    """Render an explicit TTS control and the generated audio player."""
    if st.button("🔊 Speak prediction", key=key):
        audio = speak_prediction(prediction)
        if audio:
            st.session_state["tts_audio"] = audio
            st.session_state["tts_text"] = prediction
    if st.session_state.get("tts_text") == prediction and st.session_state.get("tts_audio"):
        st.audio(st.session_state["tts_audio"], format="audio/mp3")
        st.download_button("Download spoken prediction", st.session_state["tts_audio"], "lipnet_prediction.mp3", "audio/mpeg")


def save_label_sample(image_bytes: bytes, label: str) -> tuple[bool, str]:
    """Extract a mouth crop from a browser capture and add it to a label folder.

    The crop is run through the same temporal ingestion path as a live word
    burst (``save_mouth_crop`` → ``save_mouth_burst``), so the only things that
    can drop it are the six hard rejects (no face / no mouth / corrupted /
    extreme blur / black / low confidence).  Partial visibility and duplicates
    never reject — they only affect selection — because continuous frames are
    exactly what the LSTM needs.
    """
    clean_label = "".join(char for char in label.lower().strip() if char.isalnum() or char in "_-")
    if not clean_label:
        return False, "Enter a letter or short label first."
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return False, "The camera image could not be decoded."
    crop, _box, used_fallback = get_mouth_crop(image, return_metadata=True)
    if crop is None or crop.size == 0:
        return False, "No mouth region was detected in the capture."
    if used_fallback:
        return False, "No face was detected in the capture (wrong image)."
    return save_mouth_crop(crop, clean_label)


def _clean_dataset_label(label: str) -> str:
    """Return a folder-safe label shared by single-frame and word captures."""
    return "".join(char for char in label.lower().strip() if char.isalnum() or char in "_-")


def save_mouth_crop(crop: np.ndarray, label: str) -> tuple[bool, str]:
    """Save an already-detected live mouth crop under the requested label."""
    clean_label = _clean_dataset_label(label)
    if not clean_label:
        return False, "Enter a letter or short label first."
    if crop is None or crop.size == 0:
        return False, "No mouth frame is available yet. Start the camera and face it first."
    return save_mouth_burst([crop], clean_label)


def save_mouth_burst(crops: list[np.ndarray], label: str) -> tuple[bool, str]:
    """Save one complete word recording via the temporal ingestion algorithm.

    The whole burst is run through ``pipeline.temporal_ingest.ingest_crops``:
    mouth-motion energy finds speaking segments, consecutive *similar mouth
    shapes* are clustered, and ONE best representative per cluster is kept
    (temporal diversity + shape dedup).  Quality issues only lower a frame's
    score; the only things that can drop a frame are the six hard rejects
    (no face / no mouth / corrupted / extreme blur / black / low confidence).

    This replaces the old per-frame ``validate_batch`` hard gates that rejected
    ~104 of 106 real speaking frames (partial-visibility / blurry / duplicate).
    """
    clean_label = "".join(char for char in label.lower().strip() if char.isalnum() or char in "_-")
    if not clean_label:
        return False, "Enter a letter or short label first."
    valid_crops = [crop for crop in crops if crop is not None and crop.size]
    if not valid_crops:
        return False, "No mouth frames were detected during the recording."

    from pipeline.temporal_ingest import ingest_crops
    stats = ingest_crops(valid_crops, label=clean_label, write_images=False)

    if not stats.selected:
        reasons = ", ".join(f"{n}× {r}" for r, n in stats.reason_counts.most_common(4))
        _dataset_validator.save_index()
        return False, f"No frames survived temporal selection ({reasons})."

    # A timestamp plus one shared recording ID preserves the word-frame sequence
    # in the otherwise image-per-sample dataset.
    recorded_at = datetime.now()
    recording_id = recorded_at.strftime("word_%Y%m%d_%H%M%S_%f")
    with DATASET_WRITE_LOCK:
        target = DATASET_ROOT / clean_label
        target.mkdir(parents=True, exist_ok=True)
        saved_files: list[Path] = []
        for frame_index, rec in enumerate(stats.selected, start=1):
            filename = target / f"{recording_id}_frame_{frame_index:02d}.jpg"
            if not cv2.imwrite(str(filename), rec.crop):
                return False, f"Could not save word frame {frame_index}."
            saved_files.append(filename)

        records: list[dict[str, str]] = []
        if DATASET_MANIFEST_PATH.exists():
            try:
                records = json.loads(DATASET_MANIFEST_PATH.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                records = []
        saved_at = recorded_at.isoformat(timespec="seconds")
        records.extend(
            {
                "label": clean_label,
                "file": str(filename.relative_to(DATASET_ROOT)),
                "recording_id": recording_id,
                "frame": str(frame_index),
                "saved_at": saved_at,
            }
            for frame_index, filename in enumerate(saved_files, start=1)
        )
        DATASET_MANIFEST_PATH.write_text(json.dumps(records, indent=2), encoding="utf-8")
    _dataset_validator.save_index()
    noun = "sample" if len(saved_files) == 1 else "word frames"
    msg = f"Saved {len(saved_files)} {noun} for '{clean_label}'."
    if stats.frames_rejected:
        reasons = ", ".join(f"{n}× {r}" for r, n in stats.reason_counts.most_common(3))
        msg += f" ({stats.frames_rejected} frame(s) not kept: {reasons})"
    return True, msg


def inspect_custom_dataset() -> tuple[list[dict[str, object]], int, int]:
    """Check the exact dataset/<label> folders consumed by train_model.py."""
    dataset_root = DATASET_ROOT
    rows: list[dict[str, object]] = []
    valid_total = 0
    invalid_total = 0
    if not dataset_root.exists():
        return rows, valid_total, invalid_total
    for folder in _dataset_label_dirs():
        valid, invalid = 0, 0
        for file_path in folder.iterdir():
            if not file_path.is_file():
                continue
            if cv2.imread(str(file_path)) is None:
                invalid += 1
            else:
                valid += 1
        valid_total += valid
        invalid_total += invalid
        newest_sample = max(
            (file_path.stat().st_mtime for file_path in folder.iterdir() if file_path.is_file()),
            default=0,
        )
        rows.append(
            {
                "Label": folder.name,
                "Valid samples": valid,
                "Unreadable files": invalid,
                "Last saved": datetime.fromtimestamp(newest_sample).strftime("%Y-%m-%d %H:%M:%S") if newest_sample else "—",
            }
        )
    return rows, valid_total, invalid_total


def train_custom_classifier(epochs: int) -> tuple[bool, str]:
    """Train every current dataset/<label> folder using the active Python environment."""
    command = [sys.executable, str(APP_DIR.parent / "train_model.py"), "--mode", "custom", "--epochs", str(epochs)]
    try:
        result = subprocess.run(
            command,
            cwd=APP_DIR.parent,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, f"Training could not start: {error}"
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()
        return False, detail[-1] if detail else "Training failed."
    return True, "Training complete. The live camera will load all current dataset labels."


def custom_model_needs_refresh() -> bool:
    """Detect new samples *or* a label-folder mismatch in the saved model."""
    if not CUSTOM_MODEL_PATH.exists() or not CUSTOM_LABELS_PATH.exists():
        return True
    try:
        trained_labels = set(json.loads(CUSTOM_LABELS_PATH.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError):
        return True
    current_labels = {d.name for d in _dataset_label_dirs()}
    if trained_labels != current_labels:
        return True
    newest_sample = max(
        (path.stat().st_mtime
         for d in _dataset_label_dirs()
         for path in d.iterdir() if path.is_file()),
        default=0,
    )
    return newest_sample > CUSTOM_MODEL_PATH.stat().st_mtime


def tokens_to_text(tokens: tf.Tensor) -> str:
    """Convert encoded alignment tokens back into readable GRID transcript text."""
    return tf.strings.reduce_join(num_to_char(tokens)).numpy().decode("utf-8").strip()


def make_crop_gif(frames: tf.Tensor, output_path: Path) -> None:
    """Write a displayable GIF from normalized grayscale LipNet mouth crops."""
    values = frames.numpy()
    minimum, maximum = values.min(), values.max()
    scaled = ((values - minimum) / max(maximum - minimum, 1e-6) * 255).astype(np.uint8)
    frames_array: np.ndarray = scaled.squeeze(axis=-1).astype(np.uint8)
    imageio.mimsave(output_path, frames_array, fps=10)


def render_attention_visualization(frames: tf.Tensor, slider_key: str = "attention_frame") -> None:
    """Show which temporal mouth frames strongly activated LipNet's Conv3D block."""
    try:
        scores, heatmaps = get_frame_attention(get_model(), frames)
    except (OSError, ValueError, tf.errors.OpError) as error:
        st.info(f"Attention visualization unavailable: {error}")
        return
    st.subheader("LipNet frame-activation visualization")
    st.caption("Higher bars mean stronger last-Conv3D activation. This is an activation map, not a causal explanation of a specific word.")
    st.line_chart({"Normalized activation": scores})
    selected = st.slider("Inspect mouth-frame activation", 1, len(scores), int(np.argmax(scores)) + 1, key=slider_key) - 1
    heatmap = cv2.resize(heatmaps[selected], (140, 46), interpolation=cv2.INTER_CUBIC)
    heatmap = (heatmap / max(float(heatmap.max()), 1e-6) * 255).astype(np.uint8)
    color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    mouth = frames[selected].numpy().squeeze()
    mouth_out: np.ndarray = np.zeros_like(mouth, dtype=np.uint8)
    cv2.normalize(mouth, mouth_out, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    mouth = mouth_out
    mouth = cv2.cvtColor(mouth, cv2.COLOR_GRAY2BGR)
    overlay = cv2.addWeighted(mouth, 0.45, color, 0.55, 0)
    left, right = st.columns(2)
    left.image(cv2.cvtColor(mouth, cv2.COLOR_BGR2RGB), caption=f"Mouth crop — frame {selected + 1}")
    right.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), caption="Last-Conv3D activation overlay")


def _fit_live_panel(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Letterbox an image into a fixed-size live-preview panel."""
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    source_height, source_width = image.shape[:2]
    if (source_width, source_height) == (width, height):
        # Already the panel size — avoid the copy + letterbox every frame.
        return image
    scale = min(width / source_width, height / source_height)
    # INTER_LINEAR is much cheaper than INTER_AREA for the upscaled mouth panel.
    resized = cv2.resize(
        image,
        (max(1, int(source_width * scale)), max(1, int(source_height * scale))),
        interpolation=cv2.INTER_LINEAR,
    )
    panel = np.zeros((height, width, 3), dtype=np.uint8)
    top = (height - resized.shape[0]) // 2
    left = (width - resized.shape[1]) // 2
    panel[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    return panel


def make_live_preview(
    annotated: np.ndarray,
    crop: np.ndarray,
    prediction: str,
    confidence: Optional[float],
    custom_prediction: str,
    custom_confidence: Optional[float],
    pipeline_state: Optional[PipelineState] = None,
    frame_count: int = 0,
    recording_frames: int = 0,
    mouth_open: float = 0.0,
    motion_active: bool = False,
    subtitle_alpha: float = 1.0,
) -> np.ndarray:
    """Create an equal-width camera/mouth display with live subtitle overlay.

    The prediction is rendered as a subtitle directly on the camera panel
    (bottom-center) with a semi-transparent black background.  The mouth
    panel is kept clean — no text overlays.
    """
    t0 = time.perf_counter()
    panel_height = 360
    panel_width = 480
    composite_w = panel_width * 2
    camera_panel = _fit_live_panel(annotated, panel_width, panel_height)
    mouth_panel = _fit_live_panel(crop, panel_width, panel_height)

    # ── Header bars ──
    for panel, title in ((camera_panel, "LIVE CAMERA"), (mouth_panel, "MOUTH CROP")):
        cv2.rectangle(panel, (0, 0), (panel_width, 46), (20, 20, 20), -1)
        cv2.putText(panel, title, (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (90, 220, 120), 2)

    # ── Recording status bar (camera panel, top area) ──
    if pipeline_state == PipelineState.RECORDING:
        bar_y = 52
        cv2.rectangle(camera_panel, (0, bar_y), (panel_width, bar_y + 28), (30, 80, 140), -1)
        dot_color = (0, 200, 255) if motion_active else (100, 100, 100)
        cv2.circle(camera_panel, (16, bar_y + 14), 6, dot_color, -1)
        progress = min(recording_frames / 90.0, 1.0)
        bar_x_end = int(100 + (panel_width - 120) * progress)
        cv2.rectangle(camera_panel, (100, bar_y + 6), (bar_x_end, bar_y + 22), (0, 200, 255), -1)
        cv2.rectangle(camera_panel, (100, bar_y + 6), (panel_width - 20, bar_y + 22), (50, 50, 50), 1)
        cv2.putText(camera_panel, f"REC {recording_frames}/90", (110, bar_y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    elif pipeline_state == PipelineState.PROCESSING:
        bar_y = 52
        cv2.rectangle(camera_panel, (0, bar_y), (panel_width, bar_y + 28), (100, 60, 20), -1)
        cv2.putText(camera_panel, "Inferring...", (16, bar_y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 80), 2)

    # ── Subtitle overlay (bottom-center of composite) ──
    # Determine what to show
    if subtitle_alpha < 0.01:
        # Fully faded out — nothing to render
        pass
    else:
        a = max(0.0, min(1.0, subtitle_alpha))

        # Choose prediction text
        if custom_confidence is not None and custom_prediction:
            sub_text = custom_prediction.replace("\n", " ")[:60]
            conf_val = custom_confidence
            source_label = "YOUR DATASET"
        elif prediction and prediction not in ("Say something...", "Processing…", "Custom model not trained"):
            sub_text = prediction.replace("\n", " ")[:60]
            conf_val = confidence
            source_label = "LipNet"
        else:
            sub_text = ""
            conf_val = None
            source_label = ""

        if sub_text:
            # ── Layout constants (scale with panel width) ──
            # Measure text
            font = cv2.FONT_HERSHEY_SIMPLEX
            sub_font_scale = 0.72
            conf_font_scale = 0.50
            state_font_scale = 0.42

            # Measure text
            (stw, sth), _ = cv2.getTextSize(sub_text, font, sub_font_scale, 2)
            conf_line = f"{conf_val * 100:.1f}% confidence  —  {source_label}" if conf_val is not None else ""
            (cw, ch), _ = cv2.getTextSize(conf_line, font, conf_font_scale, 1) if conf_line else ((0, 0), (0, 0))

            # Vertical layout: state | subtitle | confidence
            gap = 4
            state_h = 16 if pipeline_state is not None else 0
            total_h = state_h + sth + gap + ch + 16   # 16 = padding
            box_y2 = panel_height - 6
            box_y1 = box_y2 - total_h

            # Semi-transparent black background on camera panel
            visible_h = max(0, min(panel_height, box_y2) - max(0, box_y1))
            overlay = np.zeros((visible_h, panel_width, 3), dtype=np.uint8)
            overlay[:] = (18, 18, 18)
            alpha = a * 0.78
            y1 = max(0, box_y1)
            y2 = min(panel_height, box_y2)
            if y2 > y1:
                region = camera_panel[y1:y2, :]
                blended = cv2.addWeighted(overlay, alpha, region, 1.0 - alpha, 0)
                camera_panel[y1:y2, :] = blended

            # ── State badge (centered, above subtitle) ──
            cur_y = box_y1 + 8
            if pipeline_state is not None:
                _STATE_COLORS_CV2 = {
                    PipelineState.IDLE: (160, 160, 160),
                    PipelineState.RECORDING: (0, 180, 255),
                    PipelineState.PROCESSING: (255, 180, 50),
                    PipelineState.COMPLETE: (50, 220, 100),
                    PipelineState.NO_FACE: (50, 50, 255),
                }
                state_col = _STATE_COLORS_CV2.get(pipeline_state, (160, 160, 160))
                state_label = f"  {pipeline_state.value}  "
                (sw, sh), _ = cv2.getTextSize(state_label, font, state_font_scale, 1)
                sx = (panel_width - sw) // 2
                # Pill background
                cv2.rectangle(camera_panel, (sx - 4, cur_y - 2), (sx + sw + 4, cur_y + sh + 4),
                              state_col, -1)
                cv2.putText(camera_panel, state_label, (sx, cur_y + sh),
                            font, state_font_scale, (0, 0, 0), 1, cv2.LINE_AA)
                cur_y += sh + gap + 4

            # ── Subtitle text (white, bold, centered) ──
            sx = (panel_width - stw) // 2
            # Shadow for readability
            cv2.putText(camera_panel, sub_text, (sx + 2, cur_y + sth + 2),
                        font, sub_font_scale, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(camera_panel, sub_text, (sx, cur_y + sth),
                        font, sub_font_scale, (255, 255, 255), 2, cv2.LINE_AA)
            cur_y += sth + gap

            # ── Confidence (smaller, centered, below subtitle) ──
            if conf_line:
                cx = (panel_width - cw) // 2
                conf_color = (100, 235, 170) if (conf_val or 0) >= 0.8 else (255, 200, 100)
                cv2.putText(camera_panel, conf_line, (cx, cur_y + ch),
                            font, conf_font_scale, conf_color, 1, cv2.LINE_AA)

    # ── Small model status (bottom-left corner, non-intrusive) ──
    custom_text = "Custom model active" if custom_confidence is not None else "GRID model"
    cv2.putText(camera_panel, custom_text, (8, panel_height - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100, 100, 100), 1, cv2.LINE_AA)

    result = np.hstack((camera_panel, mouth_panel))
    _timer_preview.record(time.perf_counter() - t0)
    return result


def run_dataset_prediction(video_path: Path) -> tuple[str, float, str, tf.Tensor]:
    """Load one GRID sample, perform beam-search LipNet inference, and return results."""
    progress = st.progress(0, text="Loading video and extracting mouth crops...")
    frames, alignment = load_data(tf.convert_to_tensor(str(video_path)))
    progress.progress(45, text="Loading LipNet checkpoint...")
    model = get_model()
    progress.progress(70, text="Running beam-search inference...")
    yhat = model.predict(tf.expand_dims(frames, axis=0), verbose=0)
    prediction, confidence = decode_prediction(yhat)
    progress.progress(100, text="Inference complete.")
    return prediction, confidence, tokens_to_text(alignment), frames


def run_uploaded_video_prediction(
    content: bytes, suffix: str, model=None, progress=None
) -> tuple[str, float, bytes]:
    """Predict an arbitrary uploaded clip and return its subtitled MP4 bytes.

    ``model`` may be passed in (already loaded) and ``progress`` is an optional
    callable/progress-bar — when running in a background thread both are None
    (``st.progress``/``get_model`` require the UI thread).
    """
    with tempfile.NamedTemporaryFile(suffix=suffix or ".mp4", delete=False) as source:
        source.write(content)
        source_path = Path(source.name)
    try:
        if progress is not None:
            progress.progress(0, text="Detecting mouth frames in uploaded video...")
        frames = make_fixed_length_frames(load_video(str(source_path)))
        if progress is not None:
            progress.progress(60, text="Running LipNet prefix-beam inference...")
        if model is None:
            model = get_model()
        yhat = model.predict(tf.expand_dims(frames, axis=0), verbose=0)
        prediction, confidence = decode_prediction(yhat)
        if progress is not None:
            progress.progress(85, text="Burning prediction subtitle into video...")
        exported_video = burn_subtitles(str(source_path), prediction)
        if progress is not None:
            progress.progress(100, text="Video export ready.")
        return prediction, confidence, exported_video
    finally:
        source_path.unlink(missing_ok=True)


def summarize_label_windows(
    probabilities: np.ndarray, labels: list[str], window_size: int = 4
) -> tuple[list[dict[str, float | str | int]], float, float]:
    """Turn frame probabilities into a chronological sequence of dataset labels."""
    segments: list[dict[str, float | str | int]] = []
    agreements: list[float] = []
    for start in range(0, len(probabilities), window_size):
        window = probabilities[start:start + window_size]
        mean_probability = window.mean(axis=0)
        label_index = int(np.argmax(mean_probability))
        confidence = float(mean_probability[label_index])
        agreements.append(float(np.mean(np.argmax(window, axis=1) == label_index)))
        if segments and segments[-1]["Word"] == labels[label_index]:
            segments[-1]["End frame"] = start + len(window)
            prev_conf_raw = segments[-1]["Confidence (%)"]
            prev_conf = float(prev_conf_raw) if isinstance(prev_conf_raw, (int, float)) else float(str(prev_conf_raw))
            segments[-1]["Confidence (%)"] = round(
                (prev_conf + confidence * 100) / 2, 1
            )
        else:
            segments.append(
                {
                    "Word": labels[label_index],
                    "Start frame": start + 1,
                    "End frame": start + len(window),
                    "Confidence (%)": round(confidence * 100, 1),
                }
            )
    def _safe_float(val: float | str | int) -> float:
        return float(val) if isinstance(val, (int, float)) else float(str(val))

    overall_confidence = float(np.mean([_safe_float(item["Confidence (%)"]) / 100 for item in segments]))
    return segments, overall_confidence, float(np.mean(agreements))


def run_uploaded_dataset_label_prediction(content: bytes, suffix: str) -> tuple[str, float, float, list[dict[str, object]], bytes]:
    """Recognize consecutive words from the trained dataset labels in a clip."""
    model, labels = load_custom_classifier()
    if model is None or not labels:
        raise ValueError("Train the custom dataset-label model before predicting uploaded videos.")
    with tempfile.NamedTemporaryFile(suffix=suffix or ".mp4", delete=False) as source:
        source.write(content)
        source_path = Path(source.name)
    try:
        capture = cv2.VideoCapture(str(source_path))
        crops: list[np.ndarray] = []
        frame_number = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                # Sampling prevents long uploads from slowing the interface.
                if frame_number % 3 == 0:
                    crops.append(get_mouth_crop(frame))
                frame_number += 1
                if len(crops) >= 90:
                    break
        finally:
            capture.release()
        if not crops:
            raise ValueError("No readable video frames were found.")
        # 3D CNN: single forward pass over the full frame sequence
        from custom_classifier import classify_sequence
        label, confidence, top5 = classify_sequence(model, labels, crops)
        # Build a single-segment result for the UI
        segments = [{
            "Word": label,
            "Start frame": 1,
            "End frame": len(crops),
            "Confidence (%)": round(confidence * 100, 1),
        }]
        frame_agreement = confidence  # single-pass, so agreement = confidence
        prediction = label
        exported_video = burn_subtitles(str(source_path), prediction)
        return prediction, confidence, frame_agreement, segments, exported_video
    finally:
        source_path.unlink(missing_ok=True)


def run_video_captions_job(content, suffix, model, custom_model, custom_labels, enable_grid):
    """Background worker for :func:`process_video_captions_demo`.

    Models are loaded on the UI thread (get_model is ``st.cache_resource`` and
    cannot run inside a worker thread) and passed in; the heavy decode/infer
    loop then runs off-thread so the UI never freezes.
    """
    return process_video_captions_demo(
        content, suffix, model,
        custom_model=custom_model, custom_labels=custom_labels,
        enable_grid=enable_grid,
    )


def mp4_ingest_job(temp_files, label, stride, speech_gate, auto_approve):
    """Background worker for MP4 → dataset ingestion (video_ingest + review).

    Runs the heavy decode/quality/stage loop off the UI thread and returns the
    staged review result (or None when no crops passed the quality gates).
    """
    from pipeline.video_ingest import process_videos
    from pipeline.review import ReviewQueue

    files = [Path(t) for t in temp_files]
    try:
        result = process_videos(
            files, label,
            dataset_root=DATASET_ROOT,
            stride=stride,
            speech_gate=speech_gate,
        )
        if not result.candidates:
            return None
        return ReviewQueue(DATASET_ROOT).stage(
            result, auto_approve=auto_approve, notes=label,
        )
    finally:
        for f in files:
            try:
                f.unlink(missing_ok=True)
            except OSError:
                pass


def process_video_captions_demo(
    content: bytes,
    suffix: str,
    model,
    custom_model=None,
    custom_labels: list[str] | None = None,
    enable_grid: bool = True,
    progress_bar=None,
    status_text=None,
) -> tuple[list[dict], bytes, float]:
    """Process uploaded video in rolling windows and build progressive live captions.

    Returns (segments, subtitled_video_bytes, fps).
    Each segment holds start/end time, grid prediction, and custom-label prediction.
    """
    with tempfile.NamedTemporaryFile(suffix=suffix or ".mp4", delete=False) as f:
        f.write(content)
        source_path = Path(f.name)

    try:
        cap = cv2.VideoCapture(str(source_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frames: list[np.ndarray] = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()

        if not frames:
            raise ValueError("No frames could be read from the uploaded video.")

        # Extract mouth crops from every frame
        if status_text is not None:
            status_text.text("Detecting mouth regions in video frames…")
        crops: list[np.ndarray] = []
        for i, frame in enumerate(frames):
            crops.append(get_mouth_crop(frame))
            if progress_bar is not None and i % 15 == 0:
                progress_bar.progress(
                    min(i / max(len(frames), 1), 0.25),
                    text=f"Detecting mouths: {i}/{len(frames)}",
                )

        # Process in overlapping 75-frame windows (LipNet input size)
        window_size = 75
        stride = 25
        segments: list[dict] = []
        total_windows = max(1, (len(frames) - window_size) // stride + 1)

        if status_text is not None:
            status_text.text("Running LipNet inference on video segments…")

        for step, start in enumerate(range(0, len(frames) - window_size + 1, stride)):
            window_crops = crops[start : start + window_size]

            # --- GRID LipNet sentence prediction ---
            grid_pred, grid_conf = "", 0.0
            if enable_grid:
                video_array = np.asarray(window_crops, dtype=np.float32)
                if video_array.ndim == 3:
                    video_array = video_array[..., np.newaxis]
                arr_mean, arr_std = video_array.mean(), video_array.std()
                video_array = (video_array - arr_mean) / (arr_std if arr_std > 0 else 1.0)
                yhat = model.predict(np.expand_dims(video_array, axis=0), verbose=0)
                grid_pred, grid_conf = decode_prediction(yhat)

            # --- Custom-label classifier (3D CNN — single forward pass) ---
            custom_pred, custom_conf = None, None
            if custom_model is not None and custom_labels:
                from custom_classifier import classify_sequence
                custom_pred, custom_conf, _ = classify_sequence(
                    custom_model, custom_labels, window_crops)

            segments.append(
                {
                    "start_frame": start,
                    "end_frame": start + window_size,
                    "start_time": start / fps,
                    "end_time": (start + window_size) / fps,
                    "grid_prediction": grid_pred,
                    "grid_confidence": grid_conf,
                    "custom_prediction": custom_pred,
                    "custom_confidence": custom_conf,
                }
            )

            if progress_bar is not None:
                progress = 0.25 + 0.55 * ((step + 1) / total_windows)
                progress_bar.progress(
                    min(progress, 0.8),
                    text=f"Segment {step + 1}/{total_windows} — current: {custom_pred or grid_pred or '…'}",
                )

        # Create one-line subtitle summary for the video
        if status_text is not None:
            status_text.text("Burning prediction subtitles into video…")

        subtitle_parts: list[str] = []
        seen_labels: set[str] = set()
        for seg in segments:
            label = (seg.get("custom_prediction") or seg.get("grid_prediction") or "").strip()
            if label and label not in seen_labels:
                time_label = f"[{seg['start_time']:.1f}s] {label}"
                subtitle_parts.append(time_label)
                seen_labels.add(label)

        subtitle_line = "  |  ".join(subtitle_parts[:8]) or "(no prediction)"
        subtitled_video = burn_subtitles(str(source_path), subtitle_line)

        if progress_bar is not None:
            progress_bar.progress(1.0, text="Video captioning complete!")

        return segments, subtitled_video, fps

    finally:
        source_path.unlink(missing_ok=True)


def extract_mp4_to_dataset(
    content: bytes, suffix: str, label: str, max_samples: int = 300
) -> tuple[bool, str, int]:
    """Extract mouth crops from an uploaded MP4 and save as dataset samples.

    Every crop that comes from a real MediaPipe face detection is collected —
    there is NO per-frame quality gate that can reject a frame up-front.  The
    whole burst is then run through the temporal ingestion algorithm
    (``save_mouth_burst``), which scores every frame and only hard-rejects the
    six wrong/blurry cases (no face / no mouth / corrupted / extreme blur /
    black / low confidence).  Partial visibility and duplicates never reject,
    so continuous speaking frames are preserved for LSTM training.
    """
    clean_label = _clean_dataset_label(label)
    if not clean_label:
        return False, "Enter a valid label first.", 0

    with tempfile.NamedTemporaryFile(suffix=suffix or ".mp4", delete=False) as f:
        f.write(content)
        source_path = Path(f.name)

    try:
        cap = cv2.VideoCapture(str(source_path))
        crops: list[np.ndarray] = []
        skipped_count = 0
        try:
            frame_number = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                # Sample every 2nd frame for varied angles without flooding
                if frame_number % 2 == 0:
                    crop = get_mouth_crop(frame, return_metadata=True)
                    if crop is not None and isinstance(crop, tuple):
                        crop_img, _box, used_fallback = crop
                        if crop_img is not None and crop_img.size > 0 and not used_fallback:
                            crops.append(crop_img)
                        else:
                            skipped_count += 1
                    elif crop is not None and not isinstance(crop, tuple):
                        # Backward-compat: crop is just a numpy array
                        if crop.size > 0:
                            crops.append(crop)
                frame_number += 1
                if len(crops) >= max_samples:
                    break
        finally:
            cap.release()

        if not crops:
            return False, "No mouth regions detected in the uploaded video.", 0

        ok, message = save_mouth_burst(crops, clean_label)
        parts = [f"collected {len(crops)} mouth frames from video"]
        if skipped_count > 0:
            parts.append(f"{skipped_count} frame(s) with no detected face skipped")
        extra = f" ({'; '.join(parts)})"
        return ok, message + extra, len(crops)
    finally:
        source_path.unlink(missing_ok=True)


def run_webcam_capture(uploaded_file, ground_truth: str) -> None:
    """Annotate a captured webcam frame and infer once its 75-frame buffer is full."""
    content = uploaded_file.getvalue()
    capture_hash = hashlib.sha256(content).hexdigest()
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        st.error("The webcam capture could not be decoded.")
        return

    annotated, crop = annotate_frame_and_crop(image)
    left, right = st.columns(2)
    with left:
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Annotated frame")
    with right:
        st.image(crop, caption="Mouth crop (46 x 140)", clamp=True)

    if st.session_state.get("last_capture_hash") == capture_hash:
        return
    st.session_state["last_capture_hash"] = capture_hash
    buffer = st.session_state.setdefault("rolling_frames", [])
    buffer.append(crop)
    del buffer[:-75]
    st.progress(len(buffer) / 75, text=f"Collecting frames: {len(buffer)}/75")
    if len(buffer) < 75:
        st.info("Capture more frames to build the 75-frame LipNet inference window.")
        return

    progress = st.progress(0, text="Running rolling webcam inference...")
    prediction, confidence = predict_rolling_frames(get_model(), buffer)
    progress.progress(100, text="Inference complete.")
    wer = calculate_wer(prediction, ground_truth) if ground_truth.strip() else None
    append_history(prediction, confidence, wer)
    st.session_state["latest_prediction"] = prediction
    st.success(f"Prediction: {prediction}")
    st.metric("Confidence", f"{confidence * 100:.2f}%")
    if wer is not None:
        st.metric("WER", f"{wer:.2%}")


class LiveMouthProcessor(VideoProcessorBase):
    """Speech-driven webcam processor with explicit state machine.

    Three worker threads keep the camera smooth at ≥20 FPS:

    Thread 1 — recv()      : store frame, return cached preview  (<3 ms)
    Thread 2 — MediaPipe   : detect mouth, measure motion,       (~10 FPS)
                             drive the state machine
    Thread 3 — Preview     : compose display image               (~30 FPS)
    Thread 4 — Inference   : runs ONLY after recording completes (~1 utterance/s)

    The state machine ensures continuous prediction never happens:

        IDLE → RECORDING → PROCESSING → COMPLETE → IDLE
                ↑                         |
                └───── 2s freeze ─────────┘
    """

    # ── Speech-detection thresholds ──
    # Lowered thresholds so the state machine triggers recording more easily.
    # The mouth box is now smoothed and tracked at higher resolution, so
    # inter-frame motion and mouth-open ratios are more reliable.
    _MOTION_THRESHOLD: float = 1.5
    _MOUTH_OPEN_THRESHOLD: float = 0.04
    _SILENCE_FRAMES_TO_STOP: int = 6
    _MIN_RECORD_FRAMES: int = 30
    _MAX_RECORD_FRAMES: int = 90
    _MAX_RECORD_SECONDS: float = 5.0
    _PREDICTION_FREEZE_SECONDS: float = 2.0
    _NO_FACE_LOST_FRAMES: int = 15

    def __init__(self, enable_grid: bool = False) -> None:
        # ── Locks ──
        self._state_lock = threading.Lock()
        self._frames_lock = threading.Lock()

        # ── Bounded hand-off queues (producers never block; drop-oldest) ──
        self._detect_queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=2)
        self._infer_queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=120)

        # ── Cached state (written by bg threads, read by recv/UI) ──
        # Freshest captured frame, stored by recv(); the preview thread draws
        # the latest MediaPipe mouth box onto it so the camera keeps moving at
        # capture rate even when detection is slower.
        self._latest_raw_frame: Optional[np.ndarray] = None
        self._latest_crop: Optional[np.ndarray] = None
        self._latest_box: Optional[tuple[int, int, int, int]] = None
        self._has_face: bool = True
        self._last_preview: Optional[np.ndarray] = None
        self._last_preview_signature: Optional[tuple] = None

        # Predictions (backward-compatible attributes for existing UI getters)
        self.prediction = "Say something..."
        self.confidence: Optional[float] = None
        self.custom_prediction = "Loading model..."
        self.custom_confidence: Optional[float] = None
        self.custom_sentence_words: deque[str] = deque(maxlen=12)
        self.custom_sentence_scores: deque[float] = deque(maxlen=12)
        self.custom_sentence = ""
        self.custom_sentence_confidence: Optional[float] = None
        self.confidence_history: deque[dict[str, object]] = deque(maxlen=120)
        self.confidence_over_time: deque[dict[str, object]] = deque(maxlen=240)

        # Live telemetry
        self.top5: list[tuple[str, float]] = []
        self.quality: QualityReport = QualityReport()
        self.state: PipelineState = PipelineState.IDLE
        self.frame_count: int = 0

        # ── Speech-driven recording state ──
        self._recording_frames: list[np.ndarray] = []
        self._recording_start_time: float = 0.0
        self._silence_counter: int = 0
        self._state_changed_time: float = time.perf_counter()
        self._total_frames_collected: int = 0

        # ── Motion detection state ──
        self._prev_crop: Optional[np.ndarray] = None
        self._prev_box: Optional[tuple[int, int, int, int]] = None
        self._motion_active: bool = False
        self._mouth_open_ratio: float = 0.0
        self._face_lost_counter: int = 0

        # Rolling buffers (for backward compatibility)
        self.frames: list[np.ndarray] = []
        self.custom_frames: deque[np.ndarray] = deque(maxlen=6)

        # Subsystems
        self.low_confidence: bool = False
        self._quality_scorer = MouthQualityScorer()
        self.perf = get_perf_monitor()
        self._last_grid_time: float = 0.0
        self._grid_lock = threading.Lock()

        # ── Subtitle fade animation state ──
        self._subtitle_text: str = ""
        self._subtitle_confidence: Optional[float] = None
        self._subtitle_appear_time: float = 0.0
        self._FADE_IN: float = 0.30
        self._HOLD: float = 2.00
        self._FADE_OUT: float = 0.50

        # ── Background threads ──
        self._running = True
        self.enable_grid = enable_grid
        self._last_recv_time: float = time.perf_counter()
        self._last_preview_time: float = time.perf_counter()
        self._last_infer_time: float = time.perf_counter()

        self._threads = [
            threading.Thread(target=self._mediapipe_loop,  daemon=True, name="mp-detect"),
            threading.Thread(target=self._preview_loop,    daemon=True, name="preview"),
            threading.Thread(target=self._inference_loop,  daemon=True, name="inference"),
        ]
        for t in self._threads:
            t.start()

        # Model cache
        self.custom_model = None
        self.custom_labels: list[str] = []
        self.custom_model_signature: Optional[tuple[int, int]] = None
        self.sequence_model = None
        self.sequence_labels: list[str] = []
        self.model = None

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _push_latest(handoff: "queue.Queue[np.ndarray]", item: np.ndarray) -> None:
        """Put ``item`` on ``handoff`` without ever blocking; on a full queue the
        oldest item is dropped so the freshest frame always wins."""
        try:
            handoff.put_nowait(item)
        except queue.Full:
            try:
                handoff.get_nowait()
                handoff.put_nowait(item)
            except queue.Empty:
                pass

    def _detect_mouth_motion(
        self, crop: np.ndarray, box: Optional[tuple[int, int, int, int]],
        frame_shape: tuple[int, int],
    ) -> tuple[float, float]:
        """Measure inter-frame motion and mouth opening.

        Returns ``(inter_diff, mouth_open_ratio)``.
        """
        # Inter-frame difference (L1 mean of crop intensity delta)
        inter_diff = 0.0
        if self._prev_crop is not None and self._prev_crop.shape == crop.shape:
            diff = np.abs(crop.astype(np.int16) - self._prev_crop.astype(np.int16))
            inter_diff = float(np.mean(diff))
        self._prev_crop = crop.copy()

        # Mouth opening = bounding box height / frame height
        mouth_open_ratio = 0.0
        if box is not None:
            _, top, _, bottom = box
            frame_h = frame_shape[0]
            if frame_h > 0:
                mouth_open_ratio = (bottom - top) / frame_h
        self._mouth_open_ratio = mouth_open_ratio
        return inter_diff, mouth_open_ratio

    def _transition_to(self, new_state: PipelineState) -> None:
        """Transition state machine and record the timestamp."""
        self.state = new_state
        self._state_changed_time = time.perf_counter()
        LOGGER.info("Pipeline state -> %s", new_state.value)

    @staticmethod
    def _pad_to_75(frames: list[np.ndarray]) -> list[np.ndarray]:
        """Pad or sample a frame list to exactly 75 frames for LipNet."""
        n = len(frames)
        if n == 75:
            return list(frames)
        if n == 0:
            return [np.zeros((46, 140), dtype=np.uint8)] * 75
        if n > 75:
            indices = np.linspace(0, n - 1, 75, dtype=int)
            return [frames[i] for i in indices]
        # n < 75: linear interpolation between frames
        result: list[np.ndarray] = []
        for i in range(75):
            src_pos = i * (n - 1) / 74.0
            idx = int(src_pos)
            frac = src_pos - idx
            idx = min(idx, n - 2)
            interp = frames[idx].astype(np.float32) * (1.0 - frac) + frames[idx + 1].astype(np.float32) * frac
            result.append(interp.astype(np.uint8))
        return result

    # ------------------------------------------------------------------
    # Thread 2: MediaPipe detection + speech state machine (~10 FPS)
    # ------------------------------------------------------------------

    def _mediapipe_loop(self) -> None:
        """Detect mouth, measure lip motion, and drive the state machine.

        This is the ONLY thread that changes ``self.state`` (except the
        inference thread's PROCESSING → COMPLETE transition).  It never
        performs inference — that is the inference thread's job.
        """
        face_lost_counter = 0

        while self._running:
            try:
                frame = self._detect_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            t0 = time.perf_counter()

            try:
                crop, box, used_fallback = get_mouth_crop(
                    frame,
                    return_metadata=True,
                    timestamp_ms=time.monotonic_ns() // 1_000_000,
                )
            except Exception:
                time.sleep(0.02)
                continue

            elapsed = time.perf_counter() - t0
            _timer_detect.record(elapsed)
            self.perf.latency.record("mediapipe_detect", elapsed)

            # Crop + quality scoring
            crop_t0 = time.perf_counter()
            quality = self._quality_scorer.score(
                crop, used_fallback=used_fallback, box=box, frame_shape=frame.shape,
            )
            self.perf.latency.record("mouth_crop", time.perf_counter() - crop_t0)

            # ── Motion analysis ──
            inter_diff, mouth_open = self._detect_mouth_motion(crop, box, frame.shape[:2])

            if not used_fallback:
                face_lost_counter = 0
                has_face = True
            else:
                face_lost_counter += 1
                has_face = face_lost_counter < self._NO_FACE_LOST_FRAMES

            speech_active = (
                has_face
                and inter_diff > self._MOTION_THRESHOLD
                and mouth_open > self._MOUTH_OPEN_THRESHOLD
            )
            self._motion_active = speech_active

            # ── State machine ──
            with self._state_lock:
                current = self.state

                if current == PipelineState.IDLE:
                    if has_face and speech_active:
                        # New utterance starts here; each word is predicted
                        # independently by the sequence model.
                        self._recording_frames = [crop.copy()]
                        self._recording_start_time = time.perf_counter()
                        self._silence_counter = 0
                        self._total_frames_collected = 1
                        self._transition_to(PipelineState.RECORDING)
                    elif not has_face:
                        self._transition_to(PipelineState.NO_FACE)

                elif current == PipelineState.NO_FACE:
                    if has_face:
                        self._transition_to(PipelineState.IDLE)

                elif current == PipelineState.RECORDING:
                    # Always accumulate while recording
                    self._recording_frames.append(crop.copy())
                    self._total_frames_collected += 1

                    # Check stop conditions
                    elapsed_rec = time.perf_counter() - self._recording_start_time
                    if not speech_active:
                        self._silence_counter += 1
                    else:
                        self._silence_counter = 0

                    stop = False
                    if self._total_frames_collected >= self._MAX_RECORD_FRAMES:
                        stop = True
                    elif elapsed_rec >= self._MAX_RECORD_SECONDS:
                        stop = True
                    elif (self._silence_counter >= self._SILENCE_FRAMES_TO_STOP
                          and self._total_frames_collected >= self._MIN_RECORD_FRAMES):
                        stop = True

                    if stop:
                        # Queue ALL recorded frames BEFORE flipping to PROCESSING.
                        # The inference thread polls the queue the moment the
                        # state changes; if it observed an empty queue it would
                        # drain nothing and silently drop the whole utterance.
                        for f in self._recording_frames:
                            self._push_latest(self._infer_queue, f)
                        LOGGER.info(
                            "Recording complete: %d frames in %.1fs",
                            self._total_frames_collected, elapsed_rec,
                        )
                        self._transition_to(PipelineState.PROCESSING)

                elif current == PipelineState.COMPLETE:
                    if time.perf_counter() - self._state_changed_time >= self._PREDICTION_FREEZE_SECONDS:
                        # Clear stale frames from the rolling buffer so the
                        # next utterance starts fresh (prevents mixed-utterance
                        # data in attention visualisation).
                        with self._frames_lock:
                            self.frames.clear()
                        self._recording_frames.clear()
                        self._prev_crop = None
                        self._transition_to(PipelineState.IDLE)

            # ── Update shared state ──
            # The preview thread draws the mouth box on ``_latest_raw_frame``,
            # which recv() keeps as a downscaled (480x360) copy of the camera
            # frame. The box from ``_detect_mouth_box`` is in the detect-frame
            # space (up to 640 wide), so it must be rescaled into preview-frame
            # space before storing — otherwise the green box drifts off the
            # mouth (the "mouth not tracking" symptom).
            preview_box = box
            raw_preview = self._latest_raw_frame
            if box is not None and raw_preview is not None:
                sx = raw_preview.shape[1] / frame.shape[1]
                sy = raw_preview.shape[0] / frame.shape[0]
                if (sx, sy) != (1.0, 1.0):
                    preview_box = (
                        int(round(box[0] * sx)), int(round(box[1] * sy)),
                        int(round(box[2] * sx)), int(round(box[3] * sy)),
                    )
            with self._state_lock:
                self._latest_crop = crop
                self._latest_box = preview_box
                self._has_face = has_face
                self.quality = quality

            with self._frames_lock:
                self.frames.append(crop)
                del self.frames[:-75]
                self.custom_frames.append(crop)

            time.sleep(max(0.0, 0.05 - (time.perf_counter() - t0)))

    # ------------------------------------------------------------------
    # Thread 3: Preview composition (~30 FPS)
    # ------------------------------------------------------------------

    def _preview_loop(self) -> None:
        """Compose the display at ~30 FPS.

        Manages the subtitle fade animation: 0.3 s fade-in → 2.0 s hold →
        0.5 s fade-out.  A new prediction resets the timer; the previous
        prediction stays visible until fully faded so the screen never
        flickers blank.
        """
        prev_display = ""
        while self._running:
            t0 = time.perf_counter()
            try:
                with self._state_lock:
                    raw = self._latest_raw_frame
                    crop = self._latest_crop
                    box = self._latest_box
                    pred = self.prediction
                    conf = self.confidence
                    cap = self.custom_sentence or self.custom_prediction
                    cap_conf = (self.custom_sentence_confidence
                                if self.custom_sentence_confidence is not None
                                else self.custom_confidence)
                    state = self.state
                    recording_n = len(self._recording_frames)
                    open_ratio = self._mouth_open_ratio
                    motion = self._motion_active

                # ── Subtitle fade animation ──
                display_text = cap or ""
                now = time.perf_counter()

                if display_text and display_text != prev_display:
                    # New prediction — start fade-in
                    self._subtitle_text = display_text
                    self._subtitle_confidence = cap_conf
                    self._subtitle_appear_time = now
                    prev_display = display_text

                elapsed = now - self._subtitle_appear_time
                total = self._FADE_IN + self._HOLD + self._FADE_OUT

                if elapsed < self._FADE_IN:
                    alpha = elapsed / self._FADE_IN           # 0 → 1 (fade in)
                elif elapsed < self._FADE_IN + self._HOLD:
                    alpha = 1.0                                # hold
                elif elapsed < total:
                    remaining = total - elapsed
                    alpha = remaining / self._FADE_OUT         # 1 → 0 (fade out)
                else:
                    alpha = 0.0
                    prev_display = ""                          # allow next prediction

                alpha = max(0.0, min(1.0, alpha))

                # Skip recomposition when nothing has changed since the last
                # render (same raw frame, crop, box and overlay state). This
                # drops idle CPU so MediaPipe and the WebRTC path stay responsive.
                signature = (
                    id(raw), id(crop), box,
                    state, pred, conf, cap, cap_conf,
                    recording_n, open_ratio, motion,
                    self._subtitle_text,
                    round(self._subtitle_confidence, 4) if self._subtitle_confidence is not None else None,
                    round(alpha, 3),
                )
                if not (signature == self._last_preview_signature
                        and self._last_preview is not None):
                    self._last_preview_signature = signature
                    if raw is not None and crop is not None:
                        # Annotate the freshest captured frame (updates at
                        # capture rate) with the latest MediaPipe mouth box
                        # (updates at detection rate) — the camera stays smooth
                        # even when detection is slow.
                        annotated = raw.copy()
                        if box is not None:
                            left, top, right, bottom = box
                            cv2.rectangle(annotated, (left, top), (right, bottom), (0, 255, 0), 2)
                            cv2.putText(annotated, "Mouth", (left, max(top - 8, 18)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        preview = make_live_preview(
                            annotated, crop, pred, conf, cap, cap_conf,
                            pipeline_state=state,
                            frame_count=self.frame_count,
                            recording_frames=recording_n,
                            mouth_open=open_ratio,
                            motion_active=motion,
                            subtitle_alpha=alpha,
                        )
                    else:
                        preview = np.zeros((360, 960, 3), dtype=np.uint8)
                    self._last_preview = preview

                _timer_preview.record(time.perf_counter() - t0)
                now = time.perf_counter()
                self.perf.rendering.record_interval(now - self._last_preview_time)
                self._last_preview_time = now
            except Exception:
                pass
            time.sleep(max(0.0, 0.033 - (time.perf_counter() - t0)))

    # ------------------------------------------------------------------
    # Thread 4: Utterance-triggered inference (runs ONLY in PROCESSING)
    # ------------------------------------------------------------------

    def _inference_loop(self) -> None:
        """Run inference ONLY when the state machine enters PROCESSING.

        Frames arrive from ``_infer_queue`` during RECORDING.  Once we
        transition to PROCESSING the queue is drained, frames are padded
        to 75, and inference runs exactly once per utterance.  The result
        is frozen on screen for ``_PREDICTION_FREEZE_SECONDS``.
        """
        while self._running:
            t0 = time.perf_counter()

            with self._state_lock:
                current_state = self.state

            if current_state == PipelineState.PROCESSING:
                # Drain all queued frames. The mediapipe thread queues frames
                # right before flipping to PROCESSING, so if we poll in that gap
                # the queue is momentarily empty — wait a short grace window
                # before treating an empty queue as "nothing recorded".
                frames: list[np.ndarray] = []
                for _ in range(3):
                    while True:
                        try:
                            frames.append(self._infer_queue.get_nowait())
                        except queue.Empty:
                            break
                    if frames:
                        break
                    time.sleep(0.05)

                if frames:
                    padded = self._pad_to_75(frames)
                    # Custom sequence classifier (always).  Receives the RAW
                    # frames — sequence prediction pads internally with the
                    # PAD sentinel instead of interpolating fake frames.
                    try:
                        self._run_custom_inference_utterance(frames)
                    except Exception as exc:
                        LOGGER.exception("Custom inference failed: %s", exc)
                    # GRID model (optional)
                    if self.enable_grid:
                        try:
                            self._run_grid_inference_utterance(padded)
                        except Exception as exc:
                            LOGGER.exception("GRID inference failed: %s", exc)
                    # Transition to COMPLETE (freeze)
                    with self._state_lock:
                        self._transition_to(PipelineState.COMPLETE)
                    LOGGER.info("Inference complete: '%s' (%.1f%%)",
                                self.custom_prediction, (self.custom_confidence or 0) * 100)
                else:
                    # No frames queued — skip
                    with self._state_lock:
                        self._transition_to(PipelineState.IDLE)

            _timer_tensorflow.record(time.perf_counter() - t0)
            now = time.perf_counter()
            self.perf.inference.record_interval(now - self._last_infer_time)
            self._last_infer_time = now
            time.sleep(max(0.0, 0.05 - (time.perf_counter() - t0)))

    def _run_custom_inference_utterance(self, frames: list[np.ndarray]) -> None:
        """Predict one spoken word from a complete temporal sequence.

        Phase 3: the trained sequence model (Conv3D+BiLSTM or CNN+BiLSTM) sees
        the whole clip as ONE tensor ``(1, T, 46, 140, 1)`` — a single forward
        pass over the real frames.  No frame averaging, no interpolation, no
        multi-word vote: what the model returns is what is shown.

        Fallback: if sequence model is missing or has mismatched labels, use
        the per-frame custom classifier (mouth_label_classifier.keras) with
        majority voting over the utterance frames.
        """
        if self.sequence_model is None:
            self.sequence_model, self.sequence_labels = load_sequence_classifier()

        # Check if sequence model labels match current dataset labels
        labels_match = True
        if self.sequence_model is not None and self.sequence_labels:
            from pathlib import Path
            DATASET_ROOT = Path(__file__).resolve().parent.parent / "dataset"
            # Use the normalizer to get current normalized labels
            try:
                from training.dataset_normalizer import scan_and_normalize_dataset
                _, current_labels = scan_and_normalize_dataset(DATASET_ROOT)
            except Exception:
                # Fallback to old method
                current_labels = {d.name for d in DATASET_ROOT.iterdir()
                                if d.is_dir() and not d.name.startswith("_")
                                and d.name != "rejected"}
                # Normalize current labels (same as sequence training does)
                normalized_current = set()
                for label in current_labels:
                    import re
                    normalized = re.sub(r'_\d+$', '', label)
                    normalized_current.add(normalized)
                current_labels = normalized_current
            if set(self.sequence_labels) != set(current_labels):
                labels_match = False

        # Use sequence model if available and labels match
        if self.sequence_model is not None and labels_match:
            # True sequence inference — one forward pass over the whole clip.
            raw_pred, raw_conf, top5 = predict_sequence(
                self.sequence_model, frames, self.sequence_labels)

            with self._state_lock:
                self.top5 = top5
                self.raw_prediction = raw_pred
                self.raw_confidence = raw_conf

                if raw_conf < _SEQUENCE_MIN_CONF:
                    self.low_confidence = True
                    # Still show the prediction but mark as low confidence
                    self.custom_prediction = f"{raw_pred} (low conf: {raw_conf*100:.0f}%)"
                    self.custom_confidence = raw_conf
                else:
                    self.low_confidence = False
                    self.custom_prediction = raw_pred
                    self.custom_confidence = raw_conf
                    self.custom_sentence_words.append(raw_pred)
                    self.custom_sentence_scores.append(raw_conf)
                    self.custom_sentence = " ".join(self.custom_sentence_words)
                    self.custom_sentence_confidence = float(
                        np.mean(self.custom_sentence_scores)
                    )

                self.confidence_over_time.append({
                    "_t": time.time(),
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "Confidence (%)": raw_conf * 100,
                })
                self.confidence_history.append({
                    "Frame": self.frame_count,
                    "GRID confidence (%)": None,
                    "Label confidence (%)": raw_conf * 100,
                })
            return

        # FALLBACK: Use 3D CNN custom classifier on the full frame sequence
        if self.custom_model is None:
            self.custom_model, self.custom_labels = load_custom_classifier()

        if self.custom_model is None or not self.custom_labels:
            with self._state_lock:
                self.top5 = []
                self.raw_prediction = ""
                self.raw_confidence = 0.0
                self.custom_prediction = "No model loaded"
                self.custom_confidence = None
                self.low_confidence = True
            return

        # 3D CNN: single forward pass over the whole frame sequence
        try:
            from custom_classifier import classify_sequence
            top_pred, confidence, top5 = classify_sequence(
                self.custom_model, self.custom_labels, frames)

            with self._state_lock:
                self.top5 = top5
                self.raw_prediction = top_pred
                self.raw_confidence = confidence

                if confidence < 0.5:
                    self.low_confidence = True
                    self.custom_prediction = ""
                    self.custom_confidence = None
                else:
                    self.low_confidence = False
                    self.custom_prediction = top_pred
                    self.custom_confidence = confidence
                    self.custom_sentence_words.append(top_pred)
                    self.custom_sentence_scores.append(confidence)
                    self.custom_sentence = " ".join(self.custom_sentence_words)
                    self.custom_sentence_confidence = float(
                        np.mean(self.custom_sentence_scores)
                    )

                self.confidence_over_time.append({
                    "_t": time.time(),
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "Confidence (%)": confidence * 100,
                })
                self.confidence_history.append({
                    "Frame": self.frame_count,
                    "GRID confidence (%)": None,
                    "Label confidence (%)": confidence * 100,
                })
        except Exception as exc:
            LOGGER.exception("Fallback inference failed: %s", exc)
            with self._state_lock:
                self.custom_prediction = "Inference error"
                self.custom_confidence = None
                self.low_confidence = True

    def _run_grid_inference_utterance(self, frames_75: list[np.ndarray]) -> None:
        """Run the GRID LipNet model on a 75-frame utterance."""
        if self.model is None:
            self.model = load_model()

        self.perf.timeline.begin_run()
        self.perf.timeline.record("Frame Capture", _timer_recv.current_ms / 1000.0)
        self.perf.timeline.record("MediaPipe", _timer_detect.current_ms / 1000.0)
        self.perf.timeline.record("Crop", _timer_crop.current_ms / 1000.0)

        text, conf, stage_ms = run_lipnet_inference(self.model, frames_75)

        for key in ("preprocess", "conv3d", "bilstm", "softmax"):
            if stage_ms.get(key) is not None:
                self.perf.latency.record(key, stage_ms[key] / 1000.0)
        if stage_ms.get("total") is not None:
            self.perf.latency.record("total_inference", stage_ms["total"] / 1000.0)
        preprocess_ms = stage_ms.get("preprocess", 0.0) or 0.0
        self.perf.timeline.record("Resize", preprocess_ms * 0.5 / 1000.0)
        self.perf.timeline.record("Normalization", preprocess_ms * 0.5 / 1000.0)
        self.perf.timeline.record("Conv3D", (stage_ms.get("conv3d", 0.0) or 0.0) / 1000.0)
        self.perf.timeline.record("BiLSTM", (stage_ms.get("bilstm", 0.0) or 0.0) / 1000.0)
        self.perf.timeline.record("Softmax", (stage_ms.get("softmax", 0.0) or 0.0) / 1000.0)
        self.perf.timeline.record("Prediction", (stage_ms.get("total", 0.0) or 0.0) / 1000.0)
        self.perf.timeline.end_run()

        with self._state_lock:
            self.prediction = text
            self.confidence = conf
            self.confidence_history.append({
                "Frame": self.frame_count, "GRID confidence (%)": conf * 100, "Label confidence (%)": None,
            })
            self.confidence_over_time.append({
                "_t": time.time(),
                "time": datetime.now().strftime("%H:%M:%S"),
                "GRID Confidence (%)": conf * 100,
            })

    # ------------------------------------------------------------------
    # recv() — store frame, return cached preview.  NEVER blocks.
    # ------------------------------------------------------------------

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        global _frame_counter
        _frame_counter += 1
        now = time.perf_counter()
        if hasattr(self, "_last_recv_time"):
            _timer_frame_interval.record(now - self._last_recv_time)
            self.perf.camera.record_interval(now - self._last_recv_time)
        self._last_recv_time = now
        self.frame_count += 1
        try:
            t0 = time.perf_counter()
            image = frame.to_ndarray(format="bgr24")
            if image.shape[1] > 640:
                image = cv2.resize(image, (640, max(1, int(image.shape[0] * 640 / image.shape[1]))), interpolation=cv2.INTER_AREA)
            # Stash a preview-sized copy so the preview thread can render the
            # freshest captured frame without re-resizing on every loop pass.
            # Detection still runs on the full-size ``image`` pushed below.
            self._latest_raw_frame = (
                cv2.resize(image, (480, 360), interpolation=cv2.INTER_AREA)
                if image.shape[1] > 480 else image
            )
            self.perf.latency.record("frame_capture", time.perf_counter() - t0)
            self._push_latest(self._detect_queue, image)
            preview = self._last_preview
            if preview is None:
                preview = np.zeros((360, 960, 3), dtype=np.uint8)
            _timer_recv.record(time.perf_counter() - t0)
            if _timer_recv.count > 0 and _timer_recv.count % 300 == 0:
                self._print_profile()
            return av.VideoFrame.from_ndarray(preview, format="bgr24")
        except Exception:
            fallback = self._last_preview
            return av.VideoFrame.from_ndarray(fallback if fallback is not None else np.zeros((360, 960, 3), dtype=np.uint8), format="bgr24")

    # ------------------------------------------------------------------
    # Profiler (every 300 frames)
    # ------------------------------------------------------------------

    def _print_profile(self) -> None:
        import psutil
        interval_avg = _timer_frame_interval.avg_ms if _timer_frame_interval.count > 0 else 0.0
        camera_fps = 1000.0 / interval_avg if interval_avg > 0 else 0.0
        display_fps = 1000.0 / _timer_recv.avg_ms if _timer_recv.avg_ms > 0 else 0.0
        cpu = psutil.cpu_percent(interval=0)
        LOGGER.info("=" * 70)
        LOGGER.info("  PROFILE  [frame %d]  State: %s  Camera FPS: %.1f  Display FPS: %.1f  CPU: %.0f%%",
                     self.frame_count, self.state.value, camera_fps, display_fps, cpu)
        LOGGER.info("  recv:       avg=%.1f ms  max=%.1f ms", _timer_recv.avg_ms, _timer_recv.max_ms)
        LOGGER.info("  MediaPipe:  avg=%.1f ms  max=%.1f ms", _timer_detect.avg_ms, _timer_detect.max_ms)
        LOGGER.info("  Preview:    avg=%.1f ms  max=%.1f ms", _timer_preview.avg_ms, _timer_preview.max_ms)
        LOGGER.info("  TensorFlow: avg=%.1f ms  max=%.1f ms", _timer_tensorflow.avg_ms, _timer_tensorflow.max_ms)
        LOGGER.info("=" * 70)

    # ------------------------------------------------------------------
    # Public API (called by Streamlit UI fragments)
    # ------------------------------------------------------------------

    def get_status(self) -> tuple[str, Optional[float], str, Optional[float]]:
        with self._state_lock:
            return self.prediction, self.confidence, self.custom_prediction, self.custom_confidence

    def get_low_confidence(self) -> bool:
        """True when the latest utterance fell below the confidence threshold."""
        with self._state_lock:
            return self.low_confidence

    def get_confidence_history(self) -> list[dict[str, object]]:
        with self._state_lock:
            return list(self.confidence_history)

    def get_custom_sentence(self) -> tuple[str, Optional[float]]:
        with self._state_lock:
            return self.custom_sentence, self.custom_sentence_confidence

    def clear_custom_sentence(self) -> None:
        with self._state_lock:
            self.custom_sentence_words.clear()
            self.custom_sentence_scores.clear()
            self.custom_sentence = ""
            self.custom_sentence_confidence = None
            self.low_confidence = False
            self.raw_prediction = None
            self.raw_confidence = None

    def get_live_attention_frames(self) -> Optional[tf.Tensor]:
        with self._frames_lock:
            frames = list(self.frames)
        if len(frames) != 75:
            return None
        # Resize all frames to a uniform (46, 140) so np.asarray doesn't fail
        # when the mouth box shifts between frames and crops have different sizes.
        uniform = []
        for f in frames:
            if f is None or f.size == 0:
                continue
            gray = f if f.ndim == 2 else cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            if gray.shape != (46, 140):
                gray = cv2.resize(gray, (140, 46), interpolation=cv2.INTER_AREA)
            uniform.append(gray)
        if len(uniform) != 75:
            return None
        values = np.asarray(uniform, dtype=np.float32)[..., np.newaxis]
        mean, std = values.mean(), values.std()
        return tf.convert_to_tensor((values - mean) / (std if std > 0 else 1.0))

    def get_burst_status(self) -> str:
        with self._state_lock:
            if self.state == PipelineState.RECORDING:
                return f"Recording: {len(self._recording_frames)} frames"
            elif self.state == PipelineState.PROCESSING:
                return "Processing..."
            elif self.state == PipelineState.COMPLETE:
                return "Prediction complete"
            return "Ready — say something"

    def shutdown(self) -> None:
        self._running = False

    # ------------------------------------------------------------------
    # Extended public API (read-only snapshots for the UI fragments)
    # ------------------------------------------------------------------

    def get_snapshot(self) -> dict[str, object]:
        """Return one consistent, copy-on-read snapshot of the live state."""
        with self._state_lock:
            return {
                "prediction": self.prediction,
                "confidence": self.confidence,
                "custom_prediction": self.custom_prediction,
                "custom_confidence": self.custom_confidence,
                "raw_prediction": getattr(self, "raw_prediction", None),
                "raw_confidence": getattr(self, "raw_confidence", None),
                "custom_sentence": self.custom_sentence,
                "custom_sentence_confidence": self.custom_sentence_confidence,
                "top5": list(self.top5),
                "quality": self.quality,
                "state": self.state,
                "has_face": self._has_face,
                "quality_hints": list(self.quality.hints),
                "recording_frames": len(self._recording_frames),
                "mouth_open": self._mouth_open_ratio,
                "motion_active": self._motion_active,
            }

    def get_state(self) -> PipelineState:
        with self._state_lock:
            return self.state

    def get_quality(self) -> QualityReport:
        with self._state_lock:
            return self.quality

    def get_top5(self) -> list[tuple[str, float]]:
        with self._state_lock:
            return list(self.top5)

    def get_confidence_series(self, seconds: int = 30) -> list[dict[str, object]]:
        """Return the last ``seconds`` of confidence samples, oldest first."""
        cutoff = time.time() - seconds
        with self._state_lock:
            return [
                {k: v for k, v in entry.items() if k != "_t"}
                for entry in self.confidence_over_time
                if float(entry.get("_t", 0.0)) >= cutoff
            ]

    def get_performance(self) -> dict[str, object]:
        """FPS, per-stage latency, system telemetry and model timeline."""
        return {
            "fps": {
                "camera": self.perf.camera.snapshot(),
                "inference": self.perf.inference.snapshot(),
                "rendering": self.perf.rendering.snapshot(),
            },
            "latency": self.perf.latency.snapshot(),
            "system": self.perf.system.snapshot(),
            "timeline": self.perf.timeline.run_latest(),
        }


class CollectMouthProcessor(VideoProcessorBase):
    """Show the collection camera and save a timed 30-frame word burst."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.latest_crop: Optional[np.ndarray] = None
        self.burst_label: Optional[str] = None
        self.burst_crops: list[np.ndarray] = []
        self.burst_status = "Ready to record a word."

    def request_word_burst(self, label: str, frame_count: int = WORD_BURST_FRAME_COUNT) -> tuple[bool, str]:
        """Start collecting the next frames, so one click records one spoken word."""
        clean_label = _clean_dataset_label(label)
        if not clean_label:
            return False, "Enter the word label before recording."
        with self._lock:
            if self.burst_label is not None:
                return False, "A word recording is already in progress."
            self.burst_label = clean_label
            self.burst_crops = []
            self.burst_status = f"Recording '{clean_label}': 0/{frame_count} frames"
            self._burst_target = frame_count
        return True, f"Recording '{clean_label}' now—say the complete word."

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="bgr24")
        if image.shape[1] > 640:
            scale = 640 / image.shape[1]
            image = cv2.resize(image, (640, max(1, int(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        annotated, crop = annotate_live_frame_and_crop(image)
        completed_crops: Optional[list[np.ndarray]] = None
        completed_label: Optional[str] = None
        with self._lock:
            self.latest_crop = crop.copy()
            if self.burst_label is not None:
                self.burst_crops.append(crop.copy())
                captured = len(self.burst_crops)
                self.burst_status = f"Recording '{self.burst_label}': {captured}/{self._burst_target} frames"
                if captured >= self._burst_target:
                    completed_crops = self.burst_crops
                    completed_label = self.burst_label
                    self.burst_crops = []
                    self.burst_label = None
                    self.burst_status = f"Saving {self._burst_target} word frames..."
        if completed_crops is not None and completed_label is not None:
            ok, message = save_mouth_burst(completed_crops, completed_label)
            with self._lock:
                self.burst_status = message if ok else f"Recording failed: {message}"
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    def get_latest_crop(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self.latest_crop is None else self.latest_crop.copy()

    def get_burst_status(self) -> str:
        with self._lock:
            return self.burst_status


def save_frames_to_mp4(frames: list[np.ndarray], fps: int = 15) -> Path:
    """Write a list of BGR frames to a temporary MP4 file and return its path."""
    if not frames:
        raise ValueError("No frames to save.")
    h, w = frames[0].shape[:2]
    output = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    output_path = Path(output.name)
    output.close()
    fourcc = cv2.VideoWriter.fourcc(*"mp4v") if hasattr(cv2.VideoWriter, "fourcc") else 0x7634706D
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    return output_path


class RecordAnalyzeProcessor(VideoProcessorBase):
    """WebRTC processor that records full-resolution webcam frames when activated.

    Start recording with ``start_recording()``, then retrieve captured frames
    with ``stop_and_get_frames()``.  Frames are saved as BGR numpy arrays so
    they can be written to an MP4 or processed directly.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._recording_frames: list[np.ndarray] = []
        self._is_recording = False
        self._max_frames = 300  # ~20 seconds at 15 fps
        self.status = "Camera ready"
        self._preview: Optional[np.ndarray] = None

    def start_recording(self, max_frames: int = 900) -> None:
        """Begin accumulating webcam frames."""
        with self._lock:
            self._recording_frames = []
            self._is_recording = True
            self._max_frames = max_frames
            self.status = f"Recording… 0/{max_frames} frames"

    def stop_and_get_frames(self) -> tuple[bool, list[np.ndarray]]:
        """Stop recording and return (success, list_of_bgr_frames)."""
        with self._lock:
            self._is_recording = False
            frames = list(self._recording_frames)
            self._recording_frames = []
            count = len(frames)
            self.status = f"Captured {count} frames." if count else "No frames recorded."
            return (count > 0, frames)

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="bgr24")
        if image.shape[1] > 640:
            scale = 640 / image.shape[1]
            image = cv2.resize(
                image, (640, max(1, int(image.shape[0] * scale))), interpolation=cv2.INTER_AREA
            )

        with self._lock:
            self._preview = image.copy()
            if self._is_recording:
                self._recording_frames.append(image.copy())
                count = len(self._recording_frames)
                if count >= self._max_frames:
                    self._is_recording = False
                    self.status = f"Captured {count} frames. Click Stop & analyze."
                elif count % 15 == 0:
                    self.status = f"Recording… {count}/{self._max_frames} frames"

        # Overlay recording indicator
        display = image.copy()
        with self._lock:
            is_rec = self._is_recording
            status_text = self.status
        if is_rec:
            cv2.circle(display, (30, 30), 12, (0, 0, 255), -1)
            cv2.putText(display, "REC", (50, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            cv2.putText(display, status_text, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 2)

        return av.VideoFrame.from_ndarray(display, format="bgr24")

    def get_status(self) -> str:
        with self._lock:
            return self.status

    def is_recording(self) -> bool:
        with self._lock:
            return self._is_recording


st.set_page_config(
    page_title="LipNet-AI · Research Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get help": "https://github.com",
        "About": "LipNet-AI — Context-Aware Lip Reading Using Deep Learning",
    },
)
get_history()

# ─────────────────────────────────────────────────────────────────────────────
# PREMIUM DESIGN SYSTEM — the full stylesheet lives in app/ui.py
# (apply_custom_css). Theme switching (light/dark) is handled there too.
# ─────────────────────────────────────────────────────────────────────────────
ui.apply_custom_css(st.session_state.get("ui_theme", "dark"))



# ─────────────────────────────────────────────────────────────────────────────
# STYLED COMPONENT HELPERS




# ─────────────────────────────────────────────────────────────────────────────
# STYLED COMPONENT HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def render_hero():
    """Render the app hero header with live stats."""
    history = get_history()
    total_preds = len(history)
    avg_conf = float(np.mean([h["confidence"] * 100 for h in history])) if history else 0.0

    dataset_count = 0
    num_classes = 0
    if DATASET_ROOT.exists():
        label_dirs = _dataset_label_dirs()
        num_classes = len(label_dirs)
        dataset_count = sum(len([f for f in d.iterdir() if f.is_file() and f.suffix in {".jpg",".png",".jpeg"}]) for d in label_dirs)

    stats = "".join([
        ui.metric_card("🗂️", f"{dataset_count:,}", "Samples"),
        ui.metric_card("🏷️", f"{num_classes}", "Classes"),
        ui.metric_card("🎯", f"{avg_conf:.1f}%", "Avg Conf"),
        ui.metric_card("🧠", f"{total_preds}", "Predictions"),
    ])
    ui.emit(ui.hero(
        eyebrow="AI Research Dashboard",
        title="LipNet-AI",
        subtitle="Context-Aware Lip Reading Using Deep Learning",
        stats=stats,
    ))


def render_section_header(icon: str, title: str, subtitle: str = "") -> None:
    """Render a section header."""
    ui.emit(ui.section_header(icon, title, subtitle))


def render_confidence_bar(confidence: float) -> None:
    """Render a confidence gauge bar."""
    pct = min(max(confidence * 100, 0), 100)
    color = "#22c55e" if pct >= 70 else "#f59e0b" if pct >= 40 else "#ef4444"
    ui.emit(ui.progress_bar(pct, color=color))
    ui.emit(
        '<div style="display:flex;justify-content:space-between;font-size:0.7rem;color:var(--text-muted);margin-top:4px;">'
        f'<span>0%</span><span style="color:{color};font-weight:600;">{pct:.1f}%</span><span>100%</span>'
        "</div>"
    )


def render_state_badge(state: PipelineState) -> None:
    """Render the colored prediction state badge."""
    st.markdown(state_badge_html(state), unsafe_allow_html=True)


def render_quality_score(quality: QualityReport) -> None:
    """Render the mouth quality metric card plus actionable hints."""
    color = "#34D399" if quality.is_good else "#FBBF24" if quality.total >= 50 else "#F87171"
    hints = "<br>".join(quality.hints) if quality.hints else "Quality looks good"
    ui.emit(
        '<div class="lp-card" style="display:flex;align-items:center;gap:14px;padding:16px 18px;">'
        '<div style="font-size:1.7rem;filter:drop-shadow(0 0 10px var(--glow));">🎯</div>'
        '<div style="flex:1;">'
        '<div style="font-size:0.66rem;text-transform:uppercase;letter-spacing:0.08em;color:var(--text-muted);">Mouth Quality</div>'
        f'<div style="font-size:1.6rem;font-weight:800;color:{color};">{quality.total:.0f}%</div>'
        "</div>"
        f'<div style="font-size:0.72rem;color:var(--text-secondary);text-align:right;max-width:220px;">{hints}</div>'
        "</div>"
    )


def render_top5_chart(top5: list[tuple[str, float]]) -> None:
    """Render a live horizontal top-5 probability histogram."""
    if not top5:
        st.caption("Run the custom-label model to see the live top-5 probability histogram.")
        return
    st.markdown("**Top-5 probabilities**")
    for label, prob in top5:
        pct = min(max(prob * 100, 0), 100)
        color = "#22c55e" if pct >= 60 else "#f59e0b" if pct >= 30 else "#ef4444"
        st.markdown(
            f"""<div style="display:flex; align-items:center; gap:8px; margin-bottom:6px; font-size:0.8rem;">
                <span style="width:84px; font-weight:600; color:var(--text-secondary); font-family:var(--mono); font-size:0.74rem;">{label.upper()}</span>
                <div style="flex:1; height:10px; border-radius:100px; background:var(--surface-hover); overflow:hidden;">
                    <div style="width:{pct:.1f}%; height:100%; border-radius:100px; background:{color}; transition:width 0.3s ease;"></div>
                </div>
                <span style="width:48px; text-align:right; font-weight:700; color:{color}; font-family:var(--mono); font-size:0.76rem;">{pct:.1f}%</span>
            </div>""",
            unsafe_allow_html=True,
        )


def render_fps_cards(fps: dict[str, dict[str, float]]) -> None:
    """Render FPS cards with average and worst."""
    cols = st.columns(len(fps))
    for col, (name, data) in zip(cols, fps.items()):
        with col:
            st.metric(
                f"{name.title()} FPS",
                f"{data['avg_fps']:.1f}",
                delta=f"now {data['current_fps']:.1f}" if data["count"] > 1 else None,
            )


def render_latency_profiler(latency: dict[str, dict[str, float]]) -> None:
    """Render the per-stage latency profiler."""
    rows = []
    for stage in ("frame_capture", "mediapipe_detect", "mouth_crop", "preprocess", "conv3d", "bilstm", "softmax", "total_inference"):
        data = latency.get(stage)
        if data is None or data["count"] == 0:
            continue
        rows.append({
            "Stage": stage.replace("_", " ").title(),
            "Mean (ms)": round(data["mean_ms"], 1),
            "Min": round(data["min_ms"], 1),
            "Max": round(data["max_ms"], 1),
            "Current": round(data["current_ms"], 1),
        })
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)


def render_model_timeline(timeline: Optional[dict[str, float]]) -> None:
    """Render the model pipeline timeline with execution time per step."""
    st.markdown("#### Model pipeline timeline")
    if not timeline:
        st.caption("Run a GRID prediction to populate the pipeline timeline.")
        return
    steps = (
        ("Frame Capture", "📥"), ("MediaPipe", "😀"), ("Crop", "✂️"), ("Resize", "↔️"),
        ("Normalization", "🔢"), ("Conv3D", "🧱"), ("BiLSTM", "🔁"), ("Softmax", "🧮"),
        ("Prediction", "💡"),
    )
    blocks = []
    for name, icon in steps:
        ms = timeline.get(name, 0.0) or 0.0
        blocks.append(
            f'<div style="display:flex; align-items:center; gap:10px; padding:8px 12px; border-radius:10px; '
            f'background:var(--surface); border:1px solid var(--border); margin-bottom:6px;">'
            f'<span>{icon}</span>'
            f'<span style="flex:1; font-weight:600; color:var(--text-secondary); font-size:0.8rem;">{name}</span>'
            f'<span style="font-family:JetBrains Mono,monospace; font-size:0.78rem; color:#F43F5E;">{ms:.0f} ms</span>'
            f'</div>'
        )
    st.markdown("".join(blocks), unsafe_allow_html=True)


def render_live_log(max_lines: int = 40) -> None:
    """Render the recent application log lines in an expander."""
    from logging_setup import get_live_log_lines

    lines = get_live_log_lines(max_lines)
    with st.expander("📋 Live log", expanded=False):
        if not lines:
            st.caption("No log lines yet.")
            return
        st.code("\n".join(lines), language=None)


def render_footer():
    """Render the app footer."""
    ui.emit(ui.footer())

with st.sidebar:
    ui.emit(ui.sidebar_title("LipNet-AI", "Research Dashboard"))

    ui.emit(ui.section_label("Theme"))
    ui.theme_toggle()

    ui.emit(ui.section_label("Model Info"))
    ui.emit(ui.card("".join([
        ui.info_row("Checkpoint", CHECKPOINT_PATH.name, mono=True),
        ui.info_row("Vocabulary", "41 characters"),
        ui.info_row("Input Shape", str(INPUT_SHAPE), mono=True),
        ui.info_row("Decoder", "CTC Beam Search"),
    ])))

    # ── Hardware / GPU section ──
    ui.emit(ui.section_label("Hardware"))
    try:
        hw = get_hardware_info()
        gpu_tone = "green" if hw.has_gpu else "amber"
        device_label = hw.inference_device
        gpu_vram = format_bytes(hw.gpu_vram_bytes[0]) if hw.gpu_vram_bytes else "—"
        ui.emit(ui.card("".join([
            ui.info_row("Inference Device", device_label, tone=gpu_tone),
            ui.info_row("GPU", f"{hw.gpu_name} ({gpu_vram})"),
            ui.info_row("CUDA", hw.cuda_status),
            ui.info_row("TensorFlow", hw.tf_version, mono=True),
            ui.info_row("Runtime", f"XLA {'on' if hw.xla_enabled else 'off'} · {hw.mixed_precision_policy}"),
        ])))
        if not hw.has_gpu:
            st.caption("TF ≥2.11 ships without native-Windows CUDA, so inference runs on CPU here. The GPU path auto-activates under WSL2 / TensorFlow-DirectML; GPU/VRAM usage is still monitored live via nvidia-smi.")
    except Exception as exc:
        LOGGER.debug("Hardware info unavailable: %s", exc)
        st.caption("Hardware info unavailable")

    if st.button("🗑️ Clear History", key="sidebar_clear", use_container_width=True):
        st.session_state["history"] = []
        st.session_state["rolling_frames"] = []
        st.session_state.pop("last_capture_hash", None)
        st.session_state.pop("last_live_history_signature", None)
        st.rerun()

# ── HERO SECTION ─────────────────────────────────────────────────────────────
render_hero()

checkpoint_available = CHECKPOINT_PATH.exists()
if not checkpoint_available:
    ui.emit(ui.banner(
        '⚠️ <strong>Checkpoint Missing</strong> — Live video shows mouth tracking, but predictions need '
        "<code>models/checkpoint</code>.",
        tone="error",
    ))

dataset_tab, webcam_tab, research_tab, metrics_tab = st.tabs(
    ["🧠  Visual Speech Intelligence", "📹  Live Webcam", "🔬  Research & Training", "📊  Metrics Dashboard"]
)

with dataset_tab:
    render_section_header("🧠", "Visual Speech Intelligence", "Upload videos or use GRID dataset samples for lip reading inference")
    videos = sorted(DATA_DIR.glob("*.mpg")) if DATA_DIR.exists() else []
    bundled_video = APP_DIR / "test_video.mp4"
    if not DATA_DIR.exists():
        st.warning(f"GRID video directory not found at `{DATA_DIR}`. Use the bundled video or upload a clip below.")
    elif not videos:
        st.warning("No .mpg videos were found in data/s1.")
    else:
        selected_video = st.selectbox("Choose GRID video", videos, format_func=lambda item: item.name)
        if st.button("Run dataset inference", type="primary"):
            try:
                prediction, confidence, ground_truth, frames = run_dataset_prediction(selected_video)
                gif_path = APP_DIR / "animation.gif"
                make_crop_gif(frames, gif_path)
                video_column, crop_column = st.columns(2)
                with video_column:
                    st.subheader("Original video")
                    st.video(str(selected_video))
                with crop_column:
                    st.subheader("Annotated mouth crop sequence")
                    st.image(str(gif_path))
                render_attention_visualization(frames)
                ui.emit(ui.card(
                    '<div style="font-size:0.66rem;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.08em;margin-bottom:4px;">Prediction</div>'
                    f'<div style="font-size:1.5rem;font-weight:800;color:var(--green);margin-bottom:10px;">{prediction}</div>'
                    '<div style="font-size:0.66rem;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.08em;">Confidence</div>'
                ))
                render_confidence_bar(confidence)
                alignment_path = ALIGNMENT_DIR / f"{selected_video.stem}.align"
                wer = calculate_wer(prediction, ground_truth) if alignment_path.exists() else None
                if alignment_path.exists():
                    st.write(f"Ground truth: `{ground_truth}`")
                    st.metric("WER", f"{wer:.2%}" if wer is not None else "Unavailable")
                append_history(prediction, confidence, wer)
                st.session_state["latest_prediction"] = prediction
                render_tts_player(prediction, "dataset_tts")
                # Demo Visualization Panel
                render_nn_walkthrough()
            except (OSError, ValueError, tf.errors.OpError) as error:
                st.error(f"Dataset inference failed: {error}")

    if bundled_video.exists():
        st.caption("A short bundled test video is available, so you can demo prediction without downloading GRID data.")
        confirmed_demo = st.checkbox("I want to run the bundled video demo", key="confirm_bundled_demo")
        if st.button("Run bundled test video", key="bundled_video_prediction", disabled=not confirmed_demo):
            model = get_model()  # loaded on UI thread (cached); worker does the heavy loop
            start_async(
                "bundled_video",
                run_uploaded_video_prediction,
                bundled_video.read_bytes(), bundled_video.suffix, model,
            )
            st.rerun()

        _bundled_bg = get_async("bundled_video")
        if _bundled_bg["running"]:
            st.info("Predicting bundled video in the background… UI stays responsive.")
            time.sleep(0.3)
            st.rerun()
        elif _bundled_bg["done"]:
            clear_async("bundled_video")
            if _bundled_bg["error"]:
                st.error(f"Bundled video prediction failed: {_bundled_bg['error']}")
            else:
                prediction, confidence, exported_video = _bundled_bg["result"]
                append_history(prediction, confidence, None)
                st.session_state["latest_prediction"] = prediction
                st.success(f"Prediction: {prediction}")
                st.metric("Prefix-beam confidence", f"{confidence * 100:.2f}%")
                st.video(exported_video)
                st.download_button("Download bundled-video subtitles", exported_video, "lipnet_demo_subtitled.mp4", "video/mp4")
                render_tts_player(prediction, "bundled_video_tts")
                # Demo Visualization Panel
                render_nn_walkthrough()

    st.divider()
    st.subheader("Upload a video: predict your collected dataset labels")
    st.caption("Uploaded videos use only your trained labels (for example: hello, yes, no). They do not use the GRID sentence decoder.")
    uploaded_video = st.file_uploader("Choose an MP4/AVI/MOV clip", type=["mp4", "avi", "mov"], key="subtitle_video")
    if uploaded_video is not None and st.button("Predict and create subtitled MP4", type="primary"):
        suffix = Path(uploaded_video.name).suffix
        start_async(
            "uploaded_label_pred",
            run_uploaded_dataset_label_prediction,
            uploaded_video.getvalue(), suffix,
        )
        st.rerun()

    _label_bg = get_async("uploaded_label_pred")
    if _label_bg["running"]:
        st.info("Predicting uploaded video in the background… UI stays responsive.")
        time.sleep(0.3)
        st.rerun()
    elif _label_bg["done"]:
        clear_async("uploaded_label_pred")
        if _label_bg["error"]:
            st.error(f"Video prediction/export failed: {_label_bg['error']}")
        else:
            prediction, confidence, frame_agreement, segments, exported_video = _label_bg["result"]
            append_history(prediction, confidence, None)
            st.session_state["latest_prediction"] = prediction
            st.success(f"Predicted sentence: {prediction}")
            confidence_column, agreement_column, validation_column = st.columns(3)
            confidence_column.metric("Dataset-label confidence", f"{confidence * 100:.1f}%")
            agreement_column.metric("Frame agreement", f"{frame_agreement * 100:.1f}%")
            validation_accuracy = get_custom_validation_accuracy()
            validation_column.metric(
                "Model validation accuracy",
                "Not trained" if validation_accuracy is None else f"{validation_accuracy * 100:.1f}%",
            )
            st.caption("Frame agreement measures how consistently the video frames predict the same label. Validation accuracy is the saved result from custom-model training.")
            st.subheader("Detected sentence words (in time order)")
            st.dataframe(segments, use_container_width=True, hide_index=True)
            st.video(exported_video)
            st.download_button("Download subtitled MP4", exported_video, "lipnet_subtitled_prediction.mp4", "video/mp4")
            render_tts_player(prediction, "uploaded_video_tts")
            # Demo Visualization Panel
            render_nn_walkthrough()

    st.divider()
    st.subheader("🎬 Upload video for live captions")
    st.caption(
        "Upload any MP4/AVI/MOV clip. The app detects mouths frame by frame, runs "
        "LipNet inference on rolling windows, and shows a split-screen replay with "
        "a timestamped live-caption transcript."
    )

    uploaded_video = st.file_uploader(
        "Choose video for captioning",
        type=["mp4", "avi", "mov"],
        key="merged_video_upload",
    )
    enable_grid_merged = st.toggle(
        "Enable GRID sentence decoder (slower, richer predictions)",
        value=True,
        key="merged_grid_toggle",
    )

    if uploaded_video is not None and st.button(
        "Generate live captions", type="primary", key="merged_caption_btn"
    ):
        # Models are loaded here (UI thread, cached); the heavy loop runs in a
        # background worker so the app never freezes.
        content = uploaded_video.getvalue()
        suffix = Path(uploaded_video.name).suffix
        model = get_model()
        custom_model, custom_labels = load_custom_classifier()
        start_async(
            "merged_caption",
            run_video_captions_job,
            content, suffix, model, custom_model, custom_labels,
            enable_grid_merged,
        )
        st.rerun()

    merged_bg = get_async("merged_caption")
    if merged_bg["running"]:
        st.info("Processing video for live captions in the background… the UI stays responsive.")
        time.sleep(0.3)
        st.rerun()
    elif merged_bg["done"]:
        clear_async("merged_caption")
        if merged_bg["error"]:
            st.error(f"Live captioning failed: {merged_bg['error']}")
        else:
            segments, subtitled_video, _ = merged_bg["result"]
            replay_col, caption_col = st.columns([1, 1], gap="medium")
            with replay_col:
                st.caption("▶️ Video replay with burned-in subtitles")
                st.video(subtitled_video)
                st.download_button(
                    "Download captioned MP4",
                    subtitled_video,
                    "lipnet_captioned_replay.mp4",
                    "video/mp4",
                )
            with caption_col:
                st.caption("💬 Live-caption transcript (timestamped)")
                for seg in segments:
                    label = (seg.get("custom_prediction") or seg.get("grid_prediction") or "").strip()
                    conf = seg.get("custom_confidence") or seg.get("grid_confidence") or 0.0
                    if conf is None:
                        conf = 0.0
                    ui.emit(ui.caption_line(
                        label or "…",
                        f"{seg['start_time']:.1f}s – {seg['end_time']:.1f}s",
                        conf,
                    ))

            full_pred = " ".join(
                seg.get("custom_prediction") or seg.get("grid_prediction") or ""
                for seg in segments
            ).strip()
            if full_pred:
                render_tts_player(full_pred, "merged_tts")
                # Demo Visualization Panel
                render_nn_walkthrough()

with webcam_tab:
    # ── Hero section ──
    ui.emit(ui.card(
        '<div style="font-size:1.25rem;font-weight:800;color:var(--text-primary);margin-bottom:8px;">📹 Live Webcam Demo</div>'
        '<div style="font-size:0.86rem;color:var(--text-secondary);line-height:1.55;max-width:700px;">'
        "Test LipNet in real-time with your webcam. The app detects your mouth, tracks lip movements, "
        'and predicts what you\'re saying — either as <strong style="color:var(--accent);">individual words</strong> '
        'from your custom dataset or as <strong style="color:var(--accent);">full sentences</strong> using the GRID model.'
        "</div>"
    ))

    # ── Quick start guide ──
    with st.expander("🚀 Quick Start Guide", expanded=False):
        st.markdown("""
        **Step 1:** Make sure you have a trained custom classifier (go to Research tab → Train / refresh)

        **Step 2:** Enable the live webcam toggle below

        **Step 3:** Click the **START** button in the webcam component

        **Step 4:** Allow browser camera access when prompted

        **Step 5:** Say a word clearly (e.g., "hello", "yes", "no")

        **Step 6:** Watch the prediction appear in real-time!

        **Tips:**
        - Keep your face well-lit and centered in the frame
        - Speak clearly and at a normal pace
        - The green box should track your mouth — if it doesn't, adjust lighting or position
        - For best results, collect 100+ varied samples per word in the Research tab
        """)

    # ── Configuration panel ──
    st.markdown("### ⚙️ Configuration")
    config_col1, config_col2 = st.columns(2)

    with config_col1:
        ground_truth = st.text_input(
            "Ground truth (optional, for WER calculation)",
            placeholder="e.g., hello world",
            help="Enter the expected phrase to calculate Word Error Rate (WER)"
        )

    with config_col2:
        enable_grid = st.toggle(
            "Enable GRID sentence decoder",
            value=False,
            key="enable_grid_sentence",
            help="ON: slower but predicts full sentences. OFF: fast word-level predictions from your custom dataset."
        )

    st.caption(
        "💡 <strong>Tip:</strong> Keep GRID OFF for fast custom-label predictions (hello/yes/no). "
        "Turn it ON only when you need the heavier 75-frame sentence model.",
        unsafe_allow_html=True
    )

    # ── Main webcam section ──
    st.divider()
    st.markdown("### 🎥 Live Camera")

    # Status indicator
    status_col1, status_col2, status_col3 = st.columns(3)
    with status_col1:
        st.metric("Mode", "Sentence (GRID)" if enable_grid else "Word (Custom)", delta="Active" if enable_grid else "Fast")
    with status_col2:
        st.metric("Model", "LipNet Conv3D+BiLSTM" if enable_grid else "3D CNN Classifier")
    with status_col3:
        custom_model_exists = (APP_DIR.parent / "models" / "mouth_label_classifier.keras").exists()
        st.metric("Custom Model", "✅ Trained" if custom_model_exists else "⚠️ Not Trained",
                 delta="Ready" if custom_model_exists else "Train in Research tab")

    # Webcam toggle
    enable_live = st.toggle(
        "🔴 Enable live webcam",
        value=False,
        key="enable_live_webcam",
        help="Turn this ON to activate the webcam component"
    )

    if not enable_live:
        st.info("👆 Enable the toggle above to start the webcam")
        st.caption("The webcam will appear below once activated. Click START in the component and allow camera access.")
    else:
        st.success("✅ Webcam is enabled! Click START in the component below.")

    webcam_context = None
    if enable_live:
        st.caption("👇 Use the component's **START** button below. Turn the toggle OFF to stop and remove the webcam.")
        webcam_context = webrtc_streamer(
            key=f"lipnet-live-camera-v7-grid-{int(enable_grid)}",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=lambda: LiveMouthProcessor(enable_grid=enable_grid),
            media_stream_constraints={
                "video": {
                    "width": {"ideal": 640, "max": 640},
                    "height": {"ideal": 480, "max": 480},
                    "frameRate": {"ideal": 30, "max": 30},
                },
                "audio": False,
            },
            async_processing=True,
        )
    if webcam_context and webcam_context.video_processor:
        @st.fragment(run_every=1)
        def render_live_status() -> None:
            """Refresh camera status/history without restarting the webcam component."""
            if webcam_context.video_processor is None:
                return
            latest = webcam_context.video_processor
            prediction, confidence, custom_prediction, custom_confidence = latest.get_status()
            custom_sentence, custom_sentence_confidence = latest.get_custom_sentence()
            uses_custom_model = custom_confidence is not None
            active_prediction = (
                custom_sentence if custom_sentence else custom_prediction
            ) if uses_custom_model else prediction
            active_confidence = (
                custom_sentence_confidence
                if uses_custom_model and custom_sentence_confidence is not None
                else custom_confidence
            ) if uses_custom_model else confidence
            source = "Your collected-label model" if uses_custom_model else "GRID sentence model"
            snapshot = latest.get_snapshot()
            perf_data = latest.get_performance()

            # Store live data for the metrics dashboard to read
            st.session_state["live_pred"] = active_prediction
            st.session_state["live_conf"] = active_confidence
            st.session_state["live_custom_pred"] = custom_prediction
            st.session_state["live_custom_conf"] = custom_confidence

            # State machine badge + mouth quality score
            state_col, quality_col = st.columns([1, 2])
            with state_col:
                st.markdown("#### State")
                render_state_badge(snapshot["state"])
            with quality_col:
                render_quality_score(snapshot["quality"])

            st.subheader("Live prediction")
            caption_column, confidence_column, score_column = st.columns(3)
            caption_column.metric("Predicted sentence", active_prediction)
            confidence_column.metric(
                "Sentence confidence",
                "Collecting frames" if active_confidence is None else f"{active_confidence * 100:.1f}%",
            )
            live_wer = calculate_wer(prediction, ground_truth) if ground_truth.strip() and confidence is not None else None
            score_column.metric("WER" if live_wer is not None else "Prediction source", f"{live_wer:.2%}" if live_wer is not None else source)
            st.caption("For labels such as hello/yes/no, the app builds a sentence as confident label changes are detected. WER only applies to the separate GRID sentence model.")

            if uses_custom_model and st.button("Clear live sentence", key="clear_live_sentence"):
                latest.clear_custom_sentence()
                st.rerun()

            confidence_points = latest.get_confidence_history()
            if confidence_points:
                st.subheader("Live confidence over time")
                st.line_chart(
                    confidence_points,
                    x="Frame",
                    y=["GRID confidence (%)", "Label confidence (%)"],
                    y_label="Confidence (%)",
                )
                st.caption("Each point is one incoming webcam frame. The chart keeps the latest 120 frames.")

            # 30-second rolling confidence chart (X = wall-clock time)
            series = latest.get_confidence_series(seconds=30)
            if series:
                chart_cols = [c for c in ("Confidence (%)", "GRID Confidence (%)") if any(c in s for s in series)]
                st.subheader("Confidence — last 30 seconds")
                if chart_cols:
                    st.line_chart(series, x="time", y=chart_cols, y_label="Confidence (%)")
                st.caption("Rolling 30-second window of inference confidence.")

            if active_confidence is not None and active_prediction.strip():
                signature = f"{source}:{active_prediction.strip().lower()}"
                if st.session_state.get("last_live_history_signature") != signature:
                    grid_ms = perf_data["latency"].get("total_inference", {}).get("current_ms")
                    quality = snapshot.get("quality")
                    append_history(
                        active_prediction,
                        active_confidence,
                        live_wer,
                        inference_time_ms=grid_ms,
                        quality_score=quality.total if quality is not None else None,
                        latency_ms=grid_ms,
                        fps=perf_data["fps"]["camera"].get("current_fps"),
                        state=snapshot.get("state").value if snapshot.get("state") is not None else None,
                    )
                    st.session_state["last_live_history_signature"] = signature
                    st.session_state["latest_prediction"] = active_prediction
            if st.button("Use latest live prediction", key="capture_live_prediction"):
                st.session_state["latest_prediction"] = active_prediction

            # ── Live performance panels (top-5, FPS, latency, timeline) ──
            st.divider()
            top5_col, fps_col = st.columns([1, 1])
            with top5_col:
                render_top5_chart(snapshot["top5"])
            with fps_col:
                render_fps_cards(perf_data["fps"])
            render_latency_profiler(perf_data["latency"])
            render_model_timeline(perf_data["timeline"])
            st.divider()

            st.subheader("Prediction history (last 10)")
            st.dataframe(get_history()[-10:], use_container_width=True, hide_index=True)

            render_live_log(max_lines=40)

        render_live_status()
        if st.button("Visualize attention for current 75 frames", key="show_live_attention"):
            attention_frames = webcam_context.video_processor.get_live_attention_frames()
            if attention_frames is None:
                st.warning("Keep the camera running until 75 mouth frames have been collected, then try again.")
            else:
                st.session_state["live_attention_frames"] = attention_frames.numpy()
        if "live_attention_frames" in st.session_state:
            st.subheader("Live webcam attention heatmap")
            st.caption("This shows the mouth frames that most strongly activated LipNet's final Conv3D layer for the captured live window.")
            render_attention_visualization(
                tf.convert_to_tensor(st.session_state["live_attention_frames"], dtype=tf.float32),
                slider_key="live_attention_frame",
            )
    latest_prediction = st.session_state.get("latest_prediction", "")
    if latest_prediction:
        st.caption(f"Selected prediction for audio: `{latest_prediction}`")
        render_tts_player(latest_prediction, "live_tts")


with research_tab:
    render_section_header("🔬", "Research & Training Lab", "Collect mouth-crop data, train custom classifiers, and analyze results")
    st.subheader("Build your live mouth dataset")
    st.write("To add any new word: enter its label, save varied mouth samples while saying it, then use **Train / refresh** below. Every dataset folder is detected automatically — no code changes needed for future labels.")

    label = st.text_input("Target label", placeholder="e.g. a, hello, yes, no", key="collect_main_label")

    st.markdown("### 🎯 Two ways to collect samples")
    st.caption("Choose whichever is more convenient — you can mix both methods for the same label.")

    method_col1, method_col2 = st.columns(2, gap="medium")

    # ── Method 1: 120 rapid frames from webcam ──
    with method_col1:
        st.markdown("**🎥 Record 120 rapid frames (webcam)**")
        st.caption("Say the word clearly while the camera records. The next 120 frames are saved together.")
        collect_context = webrtc_streamer(
            key="lipnet-collect-camera-v3",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=CollectMouthProcessor,
            media_stream_constraints={
                "video": {
                    "width": {"ideal": 640, "max": 640},
                    "height": {"ideal": 480, "max": 480},
                    "frameRate": {"ideal": 15, "max": 15},
                },
                "audio": False,
            },
            async_processing=True,
        )
        if st.button("⏺ Record 120 frames", type="primary", key="collect_frames_btn"):
            processor = collect_context.video_processor if collect_context else None
            if processor is None:
                st.error("Start the camera preview first, then record.")
            else:
                ok, msg = processor.request_word_burst(label)
                (st.success if ok else st.error)(msg)

        if collect_context and collect_context.video_processor:
            @st.fragment(run_every=1)
            def render_word_recording_status() -> None:
                status = collect_context.video_processor.get_burst_status()
                if status.startswith("Recording"):
                    st.info(status)
                elif status.startswith("Saved"):
                    st.success(status)
                elif status.startswith("Recording failed"):
                    st.error(status)
                else:
                    st.caption(status)

            render_word_recording_status()

        st.caption("💡 Tip: Record the same word 3–5 times with different head angles for a robust dataset.")

    # ── Method 2: Production video upload (speech-gated + staged review) ──
    with method_col2:
        st.markdown("**📁 Upload video(s) → staged review**")
        st.caption("Speaking segments are detected automatically (mouth motion) and only "
                   "quality-passing crops are staged. Review them in the panel below before saving.")

        mp4_label = st.text_input(
            "Label (same as above, or enter a new one)",
            placeholder="e.g. hello, yes, no",
            key="mp4_collect_label",
        )
        mp4_uploads = st.file_uploader(
            "Choose one or more MP4 / AVI / MOV clips",
            type=["mp4", "avi", "mov"],
            accept_multiple_files=True,
            key="mp4_collect_upload",
        )
        with st.expander("Options", expanded=False):
            prod_speech_gate = st.checkbox(
                "Detect speaking segments (skip silent portions)", value=True,
                key="prod_speech_gate",
            )
            prod_auto_approve = st.checkbox(
                "Auto-approve quality-passing crops (skip review)", value=True,
                key="prod_auto_approve",
            )
            prod_stride = st.slider("Frame stride (higher = fewer, more varied frames)",
                                    1, 6, 1, key="prod_stride")

        if mp4_uploads:
            if mp4_label.strip():
                if st.button("📤 Ingest video(s)", type="primary", key="extract_mp4_btn"):
                    import tempfile

                    # Buffer uploads to temp files on the UI thread, then hand the
                    # heavy decode/quality loop to a background worker.
                    temp_files: list[Path] = []
                    try:
                        for up in mp4_uploads:
                            suffix = Path(up.name).suffix or ".mp4"
                            tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
                            tmp.write(up.getvalue())
                            tmp.close()
                            temp_files.append(Path(tmp.name))
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"Could not buffer uploads: {exc}")
                    else:
                        start_async(
                            "mp4_ingest",
                            mp4_ingest_job,
                            [str(t) for t in temp_files],
                            mp4_label.strip(), prod_stride, prod_speech_gate, prod_auto_approve,
                        )
                        st.rerun()

                _ingest_bg = get_async("mp4_ingest")
                if _ingest_bg["running"]:
                    st.info(f"Ingesting {len(mp4_uploads)} video(s) in the background… UI stays responsive.")
                    time.sleep(0.3)
                    st.rerun()
                elif _ingest_bg["done"]:
                    clear_async("mp4_ingest")
                    if _ingest_bg["error"]:
                        st.error(f"Ingestion failed: {_ingest_bg['error']}")
                    else:
                        staged = _ingest_bg["result"]
                        if staged is None:
                            st.warning("No crops passed the quality gates. "
                                       "Check `dataset/rejected/` for auto-rejected samples.")
                        elif prod_auto_approve:
                            st.success(f"Auto-approved {staged.staged} sample(s) into "
                                       f"`dataset/{mp4_label.strip()}/`.")
                        else:
                            st.success(
                                f"Ingested {staged.staged} candidate(s) "
                                f"(auto-rejected {staged.auto_rejected} on quality gates). "
                                f"Review them below.")
            else:
                st.caption("⚠️ Enter a label name above first.")

        st.caption("💡 Tip: A 5–10 second video at 15 fps yields 40–80 varied mouth crops; "
                   "silent portions are skipped automatically.")

    # ── Decode with trained model ──
    st.divider()
    st.subheader("🧪 Decode with your trained model")
    st.caption(
        "Test your trained custom-label classifier on **individual images**. "
        "For full-video captions use the *Upload a video* feature in the "
        "Visual Speech Intelligence tab."
    )

    decode_img_col = st.columns(1, gap="medium")[0]

    # ── Image decode ──
    with decode_img_col:
        st.markdown("**📷 Image / frame decode**")
        st.caption("Upload one or more mouth-crop JPG/PNG images and classify each one instantly.")

        uploaded_images = st.file_uploader(
            "Choose JPG / PNG mouth crops",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="img_decode_upload",
        )

        if uploaded_images and st.button("🔍 Decode images", key="btn_decode_images"):
            custom_model, custom_labels = load_custom_classifier()
            if custom_model is None or not custom_labels:
                st.warning("Train a custom classifier below first.")
            else:
                from custom_classifier import classify_crop

                results: list[dict[str, object]] = []
                for img_file in uploaded_images:
                    file_bytes = np.frombuffer(img_file.getvalue(), np.uint8)
                    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                    if img is None:
                        results.append({"File": img_file.name, "Prediction": "⚠️ unreadable", "Confidence": "—", "Size": "—"})
                        continue
                    print(f"[Decode] {img_file.name} -> size: {img.shape[1]} x {img.shape[0]} pixels, {img.shape[2]} channels")
                    label, conf, top3 = classify_crop(custom_model, custom_labels, img)
                    results.append(
                        {
                            "File": img_file.name,
                            "Prediction": label,
                            "Confidence": f"{conf * 100:.1f}%",
                            "Top-3": ", ".join(f"{l} ({c * 100:.1f}%)" for l, c in top3),
                            "Size": f"{img.shape[1]} x {img.shape[0]} px",
                        }
                    )
                st.dataframe(results, use_container_width=True, hide_index=True)
                avg_conf = float(
                    np.mean(
                        [
                            float(r["Confidence"].rstrip("%"))
                            for r in results
                            if r["Confidence"] != "—"
                        ]
                    )
                )
                st.metric("Average confidence", f"{avg_conf:.1f}%")
                st.caption("The model returns Top-3 predictions per image. Low confidence (< 60%) means the word needs more varied training samples.")

        # Quick test from dataset
        dataset_root = DATASET_ROOT
        if dataset_root.exists():
            test_labels = sorted([p.name for p in dataset_root.iterdir() if p.is_dir()])
            if len(test_labels) >= 2:
                st.caption("— or test a sample from the existing dataset —")
                test_label = st.selectbox(
                    "Pick a label to test",
                    test_labels,
                    key="img_decode_test_label",
                )
                test_samples = sorted((dataset_root / test_label).glob("*.jpg"))
                if test_samples:
                    num_test = min(5, len(test_samples))
                    test_selected = st.selectbox(
                        f"Choose a sample (showing {num_test} of {len(test_samples)} available)",
                        [p.name for p in test_samples[:num_test]],
                        key="img_decode_test_sample",
                    )
                    if st.button("🧪 Test this sample", key="btn_test_sample"):
                        custom_model, custom_labels = load_custom_classifier()
                        if custom_model and custom_labels:
                            from custom_classifier import classify_crop

                            img = cv2.imread(str(dataset_root / test_label / test_selected))
                            if img is not None:
                                label, conf, top3 = classify_crop(custom_model, custom_labels, img)
                                st.success(f"**Prediction:** {label}  ·  **Confidence:** {conf * 100:.1f}%")
                                st.caption(f"Image size: {img.shape[1]} x {img.shape[0]} px")
                                st.caption("Top-3: " + ", ".join(f"{l} ({c * 100:.1f}%)" for l, c in top3))
                            else:
                                st.error("Could not read the selected image.")

    # ── Record webcam video ──
    st.divider()
    st.subheader("🎥 Record webcam video for analysis & dataset")
    st.caption(
        "Record up to 60 seconds from your webcam, then extract dataset frames "
        "for training or run LipNet decoding on it."
    )

    record_ctx = webrtc_streamer(
        key="record-analyze-v3",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=RecordAnalyzeProcessor,
        media_stream_constraints={
            "video": {
                "width": {"ideal": 640, "max": 640},
                "height": {"ideal": 480, "max": 480},
                "frameRate": {"ideal": 15, "max": 15},
            },
            "audio": False,
        },
        async_processing=True,
    )

    record_label_input = st.text_input(
        "Dataset label (required for saving to dataset)",
        placeholder="e.g. hello, yes, no",
        key="record_dataset_label",
    )
    rec_left, rec_right = st.columns(2)
    with rec_left:
        if st.button("⏺ Start recording (60 s max)", key="btn_start_rec"):
            proc = record_ctx.video_processor if record_ctx else None
            if proc is not None:
                proc.start_recording(max_frames=900)
                st.success("Recording! Say your word clearly.")
            else:
                st.warning("Start the camera preview first, then record.")
    with rec_right:
        if st.button("⏹ Stop & analyze", key="btn_stop_rec"):
            proc = record_ctx.video_processor if record_ctx else None
            if proc is not None:
                ok, frames = proc.stop_and_get_frames()
                if ok and frames:
                    st.session_state["recorded_frames"] = frames
                    st.success(f"Captured {len(frames)} frames!")
                else:
                    st.warning("No frames captured — try recording again.")

    if st.session_state.get("recorded_frames"):
        recorded_frames = st.session_state["recorded_frames"]
        st.info(f"📹 {len(recorded_frames)} frames available.")

        act_a, act_b, act_c = st.columns(3)
        with act_a:
            if st.button("📥 Save frames to dataset", key="btn_save_dataset"):
                label = record_label_input.strip()
                if not label:
                    st.warning("Enter a dataset label first.")
                else:
                    mp4_temp = save_frames_to_mp4(recorded_frames)
                    try:
                        ok, msg, count = extract_mp4_to_dataset(
                            mp4_temp.read_bytes(), ".mp4", label
                        )
                        if ok:
                            st.success(f"Saved {count} frames → dataset/{label}/")
                            st.info("Now use **Train / refresh** below to include these new samples.")
                        else:
                            st.error(msg)
                    finally:
                        mp4_temp.unlink(missing_ok=True)

        with act_b:
            if st.button("🧠 Run LipNet decoder", key="btn_decode_rec"):
                mp4_temp = save_frames_to_mp4(recorded_frames)
                model = get_model()  # UI thread, cached
                custom_model, custom_labels = load_custom_classifier()
                data = mp4_temp.read_bytes()
                try:
                    start_async(
                        "rec_decode",
                        run_video_captions_job,
                        data, ".mp4", model, custom_model, custom_labels, True,
                    )
                finally:
                    mp4_temp.unlink(missing_ok=True)
                st.rerun()

            _rec_bg = get_async("rec_decode")
            if _rec_bg["running"]:
                st.info("Running LipNet inference on the recorded video in the background…")
                time.sleep(0.3)
                st.rerun()
            elif _rec_bg["done"]:
                clear_async("rec_decode")
                if _rec_bg["error"]:
                    st.error(f"Decoder failed: {_rec_bg['error']}")
                else:
                    segs, sub_video, _ = _rec_bg["result"]
                    st.session_state["rec_analysis"] = segs
                    st.session_state["rec_subtitled"] = sub_video
                    st.success("Analysis complete!")
                    st.rerun()

        with act_c:
            if st.button("🗑 Clear", key="btn_clear_rec"):
                st.session_state.pop("recorded_frames", None)
                st.session_state.pop("rec_analysis", None)
                st.session_state.pop("rec_subtitled", None)
                st.rerun()

        # Show decoder results
        if st.session_state.get("rec_analysis"):
            st.subheader("📊 Decoder analysis")
            rec_sub = st.session_state.get("rec_subtitled")
            if rec_sub:
                st.video(rec_sub)
            for seg in st.session_state["rec_analysis"]:
                label = (seg.get("custom_prediction") or seg.get("grid_prediction") or "").strip()
                conf = seg.get("custom_confidence") or seg.get("grid_confidence") or 0.0
                if conf is None:
                    conf = 0.0
                ui.emit(ui.caption_line(
                    label or "…",
                    f"{seg['start_time']:.1f}s – {seg['end_time']:.1f}s",
                    conf,
                ))

    # ── Shared dataset preview & training ──
    st.divider()
    dataset_rows, valid_samples, unreadable_files = inspect_custom_dataset()
    if dataset_rows:
        st.subheader("📊 Dataset check")
        st.caption("These are the exact `dataset/<label>` folders that `train_model.py` will use.")
        st.caption(f"Persistent storage: `{DATASET_ROOT}`. Saved samples remain here after closing or restarting the app.")
        st.dataframe(dataset_rows, use_container_width=True, hide_index=True)
        label_counts = {str(row["Label"]): int(row["Valid samples"]) for row in dataset_rows}
        st.bar_chart({"Valid mouth samples": label_counts}, x_label="Label", y_label="Valid samples")
        readiness_column, sample_column, file_column = st.columns(3)
        readiness_column.metric("Labels ready", len(dataset_rows))
        sample_column.metric("Valid samples", valid_samples)
        file_column.metric("Unreadable files", unreadable_files)
        if len(dataset_rows) < 2 or valid_samples < 10:
            st.error("Training needs at least two labels and ten valid images in total.")
        elif any(int(row["Valid samples"]) < 2 for row in dataset_rows):
            st.warning("Every label needs at least two valid images so both training and validation can include it.")
        elif unreadable_files:
            st.warning("Unreadable files will be ignored by training. Remove or replace them for a clean dataset.")
        else:
            st.success("Dataset structure is valid for training. For best results, collect 100+ varied samples per label.")
        if CUSTOM_MODEL_PATH.exists():
            if custom_model_needs_refresh():
                st.warning("New saved samples are waiting. Click **Train / refresh** so the live webcam includes them.")
            else:
                st.info("The trained model includes all currently saved samples and will be used by the live webcam after every restart.")
        else:
            st.warning("The dataset is ready, but the custom-label model has not been trained yet. Click **Train / refresh** below.")

        # ── Quality dashboard & audit ──
        render_dataset_stats()
        render_quality_thresholds()
        render_quality_audit_button()

        # ── Production pipeline panels ──
        st.divider()
        render_review_screen()
        render_autobuild_screen()
        render_versions_panel()

        preview_labels = [str(row["Label"]) for row in dataset_rows]
        selected_preview_label = st.selectbox("Preview collected samples", preview_labels)
        preview_files = sorted((APP_DIR.parent / "dataset" / selected_preview_label).glob("*.jpg"))[:12]
        if preview_files:
            st.image([str(path) for path in preview_files], caption=[path.name for path in preview_files], width=120)

        st.subheader("🧠 Train / refresh the custom classifier")
        st.caption("This trains a new model on ALL current dataset labels. The live webcam and video decoders will reload it automatically.")
        epochs = st.slider("Training epochs", 5, 50, 20, key="custom_training_epochs")
        if st.button("Train / refresh all collected labels", type="primary"):
            with st.spinner("Training every label currently in dataset/…"):
                trained, message = train_custom_classifier(epochs)
            if trained:
                st.session_state["custom_training_message"] = message
                st.rerun()
            else:
                st.error(message)
        if training_message := st.session_state.pop("custom_training_message", None):
            st.success(training_message)

        st.divider()
        render_training_report_viewer()
    else:
        st.info("No custom-label samples found yet. Use one of the two methods above to create `dataset/<label>` folders.")
        st.code("python train_model.py --epochs 20", language="bash")

    st.divider()
    st.subheader("Hugging Face large-scale lip-reading metadata")
    st.write("MultiVSR provides English-inclusive lip-reading clips and transcripts. This project downloads metadata only by default; the full video archive is about 43 GB and requires dataset access/preprocessing.")
    st.code("pip install -r requirements.txt\npython download_hf_metadata.py --limit 1000", language="bash")

with metrics_tab:
    render_section_header("📊", "AI Research Dashboard", "Real-time system telemetry · pipeline profiling · prediction analytics")

    # ════════════════════════════════════════════════════════════════════════
    #  Auto-refreshing fragment — all live metrics inside here
    # ════════════════════════════════════════════════════════════════════════
    @st.fragment(run_every=1)
    def _render_live_metrics() -> None:
        perf = get_perf_monitor()
        sys_m = perf.system.snapshot()
        cam = perf.camera.snapshot()
        inf = perf.inference.snapshot()
        rnd = perf.rendering.snapshot()
        lat = perf.latency.snapshot()
        timeline = perf.timeline.run_latest()

        # ── Row 1: System Health ──
        st.subheader("🖥️ System Health")
        c1, c2, c3, c4, c5 = st.columns(5)
        cpu_val = sys_m["cpu_percent"]
        c1.metric("CPU", f"{cpu_val:.0f}%",
                  delta=None,
                  help="psutil.cpu_percent — real-time, no fake data")
        ram_gb = sys_m["ram_used_bytes"] / 2**30
        ram_total = sys_m["ram_total_bytes"] / 2**30
        c2.metric("RAM", f"{ram_gb:.1f} GiB",
                  delta=f"{ram_total:.1f} total",
                  help="Physical RAM used / total")
        gpu_pct = sys_m["gpu_utilization_percent"]
        c3.metric("GPU", f"{gpu_pct:.0f}%",
                  delta=None,
                  help="nvidia-smi — real GPU utilization")
        vram_used = format_bytes(int(sys_m["vram_used_bytes"]))
        vram_total = format_bytes(int(sys_m["vram_total_bytes"]))
        c4.metric("VRAM", f"{vram_used}",
                  delta=f"{vram_total} total",
                  help="GPU VRAM used / total")
        temp = sys_m["gpu_temperature_c"]
        temp_str = f"{temp:.0f}°C" if temp >= 0 else "N/A"
        temp_delta = "⚠️ hot" if temp >= 80 else ("warm" if temp >= 65 else None)
        c5.metric("GPU Temp", temp_str, delta=temp_delta,
                  help="nvidia-smi temperature.gpu — 5s cache")

        # ── Row 2: Pipeline FPS ──
        st.subheader("📡 Pipeline FPS")
        fps_c1, fps_c2, fps_c3, fps_c4 = st.columns(4)
        fps_c1.metric("Camera", f"{cam['current_fps']:.1f}",
                      delta=f"avg {cam['avg_fps']:.1f}" if cam["count"] > 1 else None,
                      help="Webcam frame interval — real measurement")
        fps_c2.metric("Inference", f"{inf['current_fps']:.1f}",
                      delta=f"avg {inf['avg_fps']:.1f}" if inf["count"] > 1 else None,
                      help="Custom classifier + LipNet combined")
        fps_c3.metric("MediaPipe", f"{rnd['current_fps']:.1f}",
                      delta=f"avg {rnd['avg_fps']:.1f}" if rnd["count"] > 1 else None,
                      help="Face landmark detection + crop")
        fps_c4.metric("Rendering", f"{rnd['current_fps']:.1f}",
                      delta=f"avg {rnd['avg_fps']:.1f}" if rnd["count"] > 1 else None,
                      help="Preview composition thread")

        # ── Row 3: Current Prediction ──
        st.subheader("🎯 Current Prediction")
        try:
            # Try to get from the active webcam processor
            proc = None
            if "webcam_context" in dir() or True:
                # Access session state for the active processor
                pred, conf, custom_pred, custom_conf = "—", None, "—", None
                # Try to read from session state (set by the webcam tab)
                if "live_pred" in st.session_state:
                    pred = st.session_state.get("live_pred", "—")
                    conf = st.session_state.get("live_conf")
                if "live_custom_pred" in st.session_state:
                    custom_pred = st.session_state.get("live_custom_pred", "—")
                    custom_conf = st.session_state.get("live_custom_conf")
        except Exception:
            pred, conf, custom_pred, custom_conf = "—", None, "—", None

        pred_c1, pred_c2, pred_c3, pred_c4 = st.columns(4)
        display_pred = custom_pred if custom_conf is not None else pred
        pred_c1.metric("Prediction", display_pred if display_pred and display_pred != "—" else "Waiting…")
        if custom_conf is not None:
            pred_c2.metric("Confidence", f"{custom_conf * 100:.1f}%")
            pred_c3.metric("Source", "Custom Classifier")
        elif conf is not None:
            pred_c2.metric("Confidence", f"{conf * 100:.1f}%")
            pred_c3.metric("Source", "GRID LipNet")
        else:
            pred_c2.metric("Confidence", "—")
            pred_c3.metric("Source", "—")
        # Stability from history
        history = get_history()
        if len(history) >= 3:
            last3 = [h["prediction"] for h in history[-3:]]
            stable = len(set(last3)) == 1
            pred_c4.metric("Stability", "✅ Stable" if stable else "⚠️ Changing",
                           delta=f"last {len(last3)} predictions")
        else:
            pred_c4.metric("Stability", "—", delta="need 3+ predictions")

        # ── Row 4: Inference Timing ──
        st.subheader("⏱️ Inference Timing (ms)")
        timing_c1, timing_c2, timing_c3, timing_c4, timing_c5 = st.columns(5)
        for col, stage, label in [
            (timing_c1, "total_inference", "Total"),
            (timing_c2, "mediapipe_detect", "MediaPipe"),
            (timing_c3, "conv3d", "Conv3D"),
            (timing_c4, "bilstm", "BiLSTM"),
            (timing_c5, "softmax", "Softmax"),
        ]:
            stage_data = lat.get(stage, {})
            cur = stage_data.get("current_ms", 0.0)
            avg = stage_data.get("mean_ms", 0.0)
            col.metric(label, f"{cur:.1f} ms",
                       delta=f"avg {avg:.1f}" if avg > 0 else None,
                       help=f"Real-time {label} latency from the inference pipeline")

        # ── Row 5: Rolling Averages ──
        st.subheader("📉 Rolling Averages")
        avg_c1, avg_c2, avg_c3, avg_c4 = st.columns(4)
        avg_c1.metric("Camera Avg FPS", f"{cam['avg_fps']:.1f}",
                      help=f"Worst: {cam['worst_fps']:.1f} · Best: {cam['best_fps']:.1f}")
        avg_c2.metric("Inference Avg FPS", f"{inf['avg_fps']:.1f}",
                      help=f"Worst: {inf['worst_fps']:.1f} · Best: {inf['best_fps']:.1f}")
        avg_c3.metric("Avg Inference", f"{lat.get('total_inference', {}).get('mean_ms', 0):.1f} ms",
                      help=f"Min: {lat.get('total_inference', {}).get('min_ms', 0):.1f} · "
                           f"Max: {lat.get('total_inference', {}).get('max_ms', 0):.1f}")
        avg_conf = 0.0
        if history:
            avg_conf = float(np.mean([h["confidence"] * 100 for h in history]))
        avg_c4.metric("Avg Confidence", f"{avg_conf:.1f}%",
                      delta=f"{len(history)} predictions" if history else None,
                      help="Mean confidence across all stored predictions")

    _render_live_metrics()

    # ── Persistent Prediction Log (saved to disk) ──
    st.divider()
    st.subheader("💾 Persistent Prediction Log")
    st.caption(
        "Every prediction is appended to ``logs/predictions.jsonl`` with its "
        "confidence and a running average — so even after a restart you can "
        "see what the model predicted and how sure it was."
    )
    pl_summary = prediction_log_summary()
    if pl_summary["total"] == 0:
        st.info("No predictions saved yet. Run any prediction (Live Webcam / "
                "Visual Speech Intelligence) and it will appear here.")
    else:
        p1, p2, p3 = st.columns(3)
        p1.metric("Total saved", pl_summary["total"])
        avg_pct = None if pl_summary["avg_conf"] is None else pl_summary["avg_conf"] * 100
        p2.metric("Avg confidence (all time)", f"{avg_pct:.1f}%" if avg_pct is not None else "—")
        last = pl_summary["last"] or {}
        last_conf = last.get("confidence")
        p3.metric("Latest", f"{last.get('prediction', '—')}"
                             f"{' · ' + f'{last_conf * 100:.0f}%' if last_conf is not None else ''}")
        pl_records = load_prediction_log()
        conf_series = [float(r["confidence"]) * 100 for r in pl_records
                       if r.get("confidence") is not None]
        if len(conf_series) >= 2:
            st.line_chart({"Confidence (%)": conf_series[-200:]}, height=220)
            st.caption(f"Confidence of the last {min(len(conf_series), 200)} saved predictions.")
        st.markdown("**Recent saved predictions (newest first)**")
        st.dataframe(pl_records[-20:][::-1], use_container_width=True, hide_index=True)
        dl_col, clr_col = st.columns([3, 1])
        dl_col.download_button(
            "⬇️ Download log (CSV)",
            _prediction_log_csv(pl_records),
            "predictions_history.csv",
            "text/csv",
            key="dl_pred_log",
        )
        if clr_col.button("🗑 Clear log", key="clear_pred_log",
                          help="Empty logs/predictions.jsonl"):
            clear_prediction_log()
            st.rerun()

    # ════════════════════════════════════════════════════════════════════════
    #  Static sections (don't need per-second refresh)
    # ════════════════════════════════════════════════════════════════════════
    st.divider()

    # ── Pipeline Timeline ──
    st.subheader("🔬 Pipeline Timeline")
    perf = get_perf_monitor()
    timeline = perf.timeline.run_latest()
    if timeline:
        timeline_data = {step: timeline.get(step, 0) for step in TIMELINE_STEPS}
        st.bar_chart(timeline_data, x_label="Pipeline Step", y_label="Time (ms)", height=220)
        st.caption("Duration of each pipeline step in the most recent inference run. "
                   "Source: ``perf.timeline`` — measured with ``time.perf_counter()``.")
    else:
        st.info("Run a GRID LipNet prediction (toggle *Enable slower GRID sentence decoding* in the Webcam tab) to see the pipeline timeline.")

    # ── Prediction History Charts ──
    history = get_history()
    if history:
        st.divider()
        st.subheader("📈 Prediction Analytics")

        trend_col, dist_col = st.columns(2, gap="medium")

        with trend_col:
            conf_series = [h["confidence"] * 100 for h in history]
            trend_data = {"Confidence (%)": conf_series}
            if len(conf_series) >= 5:
                window = max(3, len(conf_series) // 5)
                ma = list(np.convolve(conf_series, np.ones(window) / window, mode="valid"))
                padding = [None] * (len(conf_series) - len(ma))
                trend_data["Rolling Avg"] = padding + ma
            st.line_chart(trend_data, y_label="Confidence (%)", height=250)
            st.caption("Per-prediction confidence with rolling average. "
                       "Only stabilised predictions are stored — no flicker noise.")

        with dist_col:
            if len(conf_series) >= 3:
                bins = [0, 20, 40, 60, 80, 100]
                labels = ["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"]
                counts, _ = np.histogram(conf_series, bins=bins)
                st.bar_chart({"Range": labels, "Count": counts},
                             x="Range", y="Count", height=250)
                st.caption("Confidence distribution — most predictions should be in 80–100%.")

        # ── Label frequency + WER ──
        freq_col, wer_col = st.columns(2, gap="medium")
        with freq_col:
            labels_in = [h["prediction"] for h in history if h["prediction"].strip()]
            if labels_in:
                from collections import Counter
                lc = Counter(labels_in)
                st.bar_chart({"Label": list(lc.keys()), "Count": list(lc.values())},
                             x="Label", y="Count", height=220)
                st.caption("Predicted label frequency across all runs.")

        with wer_col:
            known_wer = [h["wer"] for h in history if h["wer"] is not None]
            if known_wer:
                wer_vals = [float(w) * 100 for w in known_wer]
                st.line_chart({"WER (%)": wer_vals}, y_label="WER (%)", height=220)
                st.caption("Word Error Rate trend (lower = better).")
            else:
                st.info("Enter ground truth in the GRID prediction tab to track WER.")

        # ── Full history table ──
        st.divider()
        st.subheader("📋 Prediction History (newest first)")
        st.dataframe(history[::-1], use_container_width=True, hide_index=True)
        hc = sum(1 for h in history if h["confidence"] >= 0.8)
        mc = sum(1 for h in history if 0.5 <= h["confidence"] < 0.8)
        lc = sum(1 for h in history if h["confidence"] < 0.5)
        tc1, tc2, tc3 = st.columns(3)
        tc1.metric("🟢 High (≥80%)", hc)
        tc2.metric("🟡 Medium (50–80%)", mc)
        tc3.metric("🔴 Low (<50%)", lc)
    else:
        st.info("💡 Run predictions in the **Live Webcam** or **Visual Speech Intelligence** tab to populate analytics.")

    # ── Per-label training metrics ──
    per_label_path = APP_DIR.parent / "models" / "per_label_metrics.json"
    if per_label_path.exists():
        st.divider()
        st.subheader("🏷️ Per-Label Training Metrics")
        try:
            plm = json.loads(per_label_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            plm = []
        if plm:
            cl = set(d.name for d in _dataset_label_dirs())
            plm = [r for r in plm if r.get("Label") in cl]
            if not plm:
                st.info("Saved metrics match no current dataset labels.")
            else:
                st.dataframe(plm, use_container_width=True, hide_index=True)
                st.bar_chart(plm, x="Label",
                             y=["Validation accuracy (%)", "Average confidence (%)"],
                             height=250)
                st.caption("Held-out validation accuracy per label. Low values = need more varied samples.")

# ── PREMIUM FOOTER ───────────────────────────────────────────────────────────
render_footer()
