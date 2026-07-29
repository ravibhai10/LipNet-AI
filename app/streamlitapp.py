"""Streamlit interface for GRID LipNet dataset and webcam demonstrations."""

from datetime import datetime
from io import BytesIO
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

import cv2
import imageio
import numpy as np
import streamlit as st
import tensorflow as tf
import av
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer
import utils

from modelutil import CHECKPOINT_PATH, load_model
from mouth_detection import annotate_frame_and_crop, get_mouth_crop, predict_rolling_frames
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
from attention import get_frame_attention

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
WORD_BURST_FRAME_COUNT = 30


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
        values = json.loads(CUSTOM_HISTORY_PATH.read_text(encoding="utf-8")).get("val_accuracy", [])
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


def append_history(prediction: str, confidence: float, wer: Optional[float]) -> None:
    """Store one prediction using the common history record schema."""
    get_history().append(
        {
            "time": datetime.now().strftime("%H:%M:%S"),
            "prediction": prediction,
            "confidence": round(float(confidence), 4),
            "wer": None if wer is None else round(float(wer), 4),
        }
    )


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
    """Extract a mouth crop from a browser capture and add it to a label folder."""
    clean_label = "".join(char for char in label.lower().strip() if char.isalnum() or char in "_-")
    if not clean_label:
        return False, "Enter a letter or short label first."
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return False, "The camera image could not be decoded."
    _, crop = annotate_frame_and_crop(image)
    target = APP_DIR.parent / "dataset" / clean_label
    target.mkdir(parents=True, exist_ok=True)
    filename = target / f"live_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
    if not cv2.imwrite(str(filename), crop):
        return False, "Could not save the mouth crop."
    return True, f"Saved mouth sample: {filename.name}"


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
    """Save one complete word recording as consecutive mouth-frame samples."""
    clean_label = "".join(char for char in label.lower().strip() if char.isalnum() or char in "_-")
    if not clean_label:
        return False, "Enter a letter or short label first."
    valid_crops = [crop for crop in crops if crop is not None and crop.size]
    if not valid_crops:
        return False, "No mouth frames were detected during the recording."

    # A timestamp plus one shared recording ID preserves the 30-frame word
    # sequence in the otherwise image-per-sample dataset.
    recorded_at = datetime.now()
    recording_id = recorded_at.strftime("word_%Y%m%d_%H%M%S_%f")
    with DATASET_WRITE_LOCK:
        target = DATASET_ROOT / clean_label
        target.mkdir(parents=True, exist_ok=True)
        saved_files: list[Path] = []
        for frame_index, crop in enumerate(valid_crops, start=1):
            filename = target / f"{recording_id}_frame_{frame_index:02d}.jpg"
            if not cv2.imwrite(str(filename), crop):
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
    noun = "sample" if len(saved_files) == 1 else "word frames"
    return True, f"Saved {len(saved_files)} {noun} for '{clean_label}'."


def inspect_custom_dataset() -> tuple[list[dict[str, object]], int, int]:
    """Check the exact dataset/<label> folders consumed by train_model.py."""
    dataset_root = DATASET_ROOT
    rows: list[dict[str, object]] = []
    valid_total = 0
    invalid_total = 0
    if not dataset_root.exists():
        return rows, valid_total, invalid_total
    for folder in sorted(path for path in dataset_root.iterdir() if path.is_dir()):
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
    command = [sys.executable, str(APP_DIR.parent / "train_model.py"), "--epochs", str(epochs)]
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
    current_labels = {path.name for path in DATASET_ROOT.iterdir() if path.is_dir()} if DATASET_ROOT.exists() else set()
    if trained_labels != current_labels:
        return True
    newest_sample = max(
        (path.stat().st_mtime for path in DATASET_ROOT.glob("*/*") if path.is_file()),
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
    imageio.mimsave(output_path, scaled.squeeze(axis=-1), fps=10)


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
    mouth = cv2.normalize(mouth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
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
    scale = min(width / source_width, height / source_height)
    resized = cv2.resize(image, (max(1, int(source_width * scale)), max(1, int(source_height * scale))))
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
) -> np.ndarray:
    """Create an equal-width camera/mouth display with live caption overlays."""
    # A compact preview substantially reduces WebRTC encode/decode work.
    panel_height = 360
    panel_width = 480
    camera_panel = _fit_live_panel(annotated, panel_width, panel_height)
    mouth_panel = _fit_live_panel(crop, panel_width, panel_height)

    for panel, title in ((camera_panel, "LIVE CAMERA"), (mouth_panel, "MOUTH CROP")):
        cv2.rectangle(panel, (0, 0), (panel_width, 46), (20, 20, 20), -1)
        cv2.putText(panel, title, (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (90, 220, 120), 2)

    caption_box_top = panel_height - 112
    cv2.rectangle(mouth_panel, (0, caption_box_top), (panel_width, panel_height), (20, 20, 20), -1)
    if custom_confidence is not None:
        caption_title = "LIVE LABEL (YOUR DATASET)"
        caption_text = custom_prediction.replace("\n", " ")[:55]
        confidence_text = f"Label confidence: {custom_confidence * 100:.1f}%"
    else:
        caption_title = "GRID SENTENCE CAPTION"
        caption_text = prediction.replace("\n", " ")[:55]
        confidence_text = "Waiting for 75 frames" if confidence is None else f"LipNet confidence: {confidence * 100:.1f}%"
    cv2.putText(mouth_panel, caption_title, (16, caption_box_top + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (120, 190, 255), 2)
    cv2.putText(mouth_panel, caption_text, (16, caption_box_top + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2)
    cv2.putText(mouth_panel, confidence_text, (16, caption_box_top + 88), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (100, 235, 170), 2)

    custom_text = "Custom labels are loading..." if custom_confidence is None else "Custom model active"
    cv2.rectangle(camera_panel, (0, panel_height - 38), (panel_width, panel_height), (20, 20, 20), -1)
    cv2.putText(camera_panel, custom_text, (16, panel_height - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 100), 2)
    return np.hstack((camera_panel, mouth_panel))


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


def run_uploaded_video_prediction(content: bytes, suffix: str) -> tuple[str, float, bytes]:
    """Predict an arbitrary uploaded clip and return its subtitled MP4 bytes."""
    with tempfile.NamedTemporaryFile(suffix=suffix or ".mp4", delete=False) as source:
        source.write(content)
        source_path = Path(source.name)
    try:
        progress = st.progress(0, text="Detecting mouth frames in uploaded video...")
        frames = make_fixed_length_frames(load_video(str(source_path)))
        progress.progress(60, text="Running LipNet prefix-beam inference...")
        yhat = get_model().predict(tf.expand_dims(frames, axis=0), verbose=0)
        prediction, confidence = decode_prediction(yhat)
        progress.progress(85, text="Burning prediction subtitle into video...")
        exported_video = burn_subtitles(str(source_path), prediction)
        progress.progress(100, text="Video export ready.")
        return prediction, confidence, exported_video
    finally:
        source_path.unlink(missing_ok=True)


def summarize_label_windows(
    probabilities: np.ndarray, labels: list[str], window_size: int = 4
) -> tuple[list[dict[str, object]], float, float]:
    """Turn frame probabilities into a chronological sequence of dataset labels."""
    segments: list[dict[str, object]] = []
    agreements: list[float] = []
    for start in range(0, len(probabilities), window_size):
        window = probabilities[start:start + window_size]
        mean_probability = window.mean(axis=0)
        label_index = int(np.argmax(mean_probability))
        confidence = float(mean_probability[label_index])
        agreements.append(float(np.mean(np.argmax(window, axis=1) == label_index)))
        if segments and segments[-1]["Word"] == labels[label_index]:
            segments[-1]["End frame"] = start + len(window)
            segments[-1]["Confidence (%)"] = round(
                (float(segments[-1]["Confidence (%)"]) + confidence * 100) / 2, 1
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
    overall_confidence = float(np.mean([float(item["Confidence (%)"]) / 100 for item in segments]))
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
        batch = np.asarray([preprocess_crop(crop) for crop in crops], dtype=np.float32)
        probabilities = model.predict(batch, verbose=0)
        segments, confidence, frame_agreement = summarize_label_windows(probabilities, labels)
        prediction = " ".join(str(item["Word"]) for item in segments)
        exported_video = burn_subtitles(str(source_path), prediction)
        return prediction, confidence, frame_agreement, segments, exported_video
    finally:
        source_path.unlink(missing_ok=True)


def process_video_captions_demo(
    content: bytes,
    suffix: str,
    model,
    custom_model=None,
    custom_labels: list[str] = None,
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

            # --- Custom-label classifier ---
            custom_pred, custom_conf = None, None
            if custom_model is not None and custom_labels:
                batch = np.asarray(
                    [preprocess_crop(crop) for crop in window_crops], dtype=np.float32
                )
                probs = custom_model.predict(batch, verbose=0).mean(axis=0)
                label_index = int(np.argmax(probs))
                custom_pred = custom_labels[label_index]
                custom_conf = float(probs[label_index])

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
    """Extract mouth crops from an uploaded MP4 and save as dataset samples."""
    clean_label = _clean_dataset_label(label)
    if not clean_label:
        return False, "Enter a valid label first.", 0

    with tempfile.NamedTemporaryFile(suffix=suffix or ".mp4", delete=False) as f:
        f.write(content)
        source_path = Path(f.name)

    try:
        cap = cv2.VideoCapture(str(source_path))
        crops: list[np.ndarray] = []
        try:
            frame_number = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                # Sample every 2nd frame for varied angles without flooding
                if frame_number % 2 == 0:
                    crop = get_mouth_crop(frame)
                    if crop is not None and crop.size > 0:
                        crops.append(crop)
                frame_number += 1
                if len(crops) >= max_samples:
                    break
        finally:
            cap.release()

        if not crops:
            return False, "No mouth regions could be detected in the uploaded video.", 0

        ok, message = save_mouth_burst(crops, clean_label)
        extra = f" (extracted {len(crops)} frames from video)"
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
    """Process each browser webcam frame and render face tracking beside its mouth crop."""

    def __init__(self, enable_grid: bool = False) -> None:
        """Initialize the rolling frame buffer and displayed inference state."""
        self._status_lock = threading.Lock()
        self._frames_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lipnet-inference")
        self._inference_future: Optional[Future] = None
        self.enable_grid = enable_grid
        self.last_preview: Optional[np.ndarray] = None
        self.frames: list[np.ndarray] = []
        # A short rolling window follows word changes in normal speech better
        # than averaging a full second of mouth frames into one label.
        self.custom_frames: deque[np.ndarray] = deque(maxlen=6)
        self.confidence_history: deque[dict[str, object]] = deque(maxlen=120)
        self.prediction = "Collecting 75 frames..."
        self.confidence: Optional[float] = None
        self.frame_count = 0
        self.model = None
        self.custom_model = None
        self.custom_labels: list[str] = []
        self.custom_model_signature: Optional[tuple[int, int]] = None
        self.custom_prediction = "Custom model not trained"
        self.custom_confidence: Optional[float] = None
        self.custom_sentence_words: deque[str] = deque(maxlen=12)
        self.custom_sentence_scores: deque[float] = deque(maxlen=12)
        self.custom_sentence = ""
        self.custom_sentence_confidence: Optional[float] = None

    def _run_custom_inference(self, crops: list[np.ndarray], signature: tuple[int, int]):
        """Predict from a short mouth-frame window instead of one noisy frame."""
        if self.custom_model is None or self.custom_model_signature != signature:
            self.custom_model, self.custom_labels = load_custom_classifier()
            self.custom_model_signature = signature
        if self.custom_model is None:
            return "custom", ("Custom model unavailable", None)
        batch = np.asarray([preprocess_crop(crop) for crop in crops], dtype=np.float32)
        probabilities = self.custom_model.predict(batch, verbose=0).mean(axis=0)
        label_index = int(np.argmax(probabilities))
        prediction, confidence = self.custom_labels[label_index], float(probabilities[label_index])
        return "custom", (prediction, confidence)

    def _run_grid_inference(self, frames: list[np.ndarray]):
        """Run the slower 75-frame GRID model off the WebRTC frame thread."""
        if self.model is None:
            self.model = load_model()
        return "grid", predict_rolling_frames(self.model, frames)

    def _apply_finished_inference(self) -> None:
        """Pick up completed work without ever waiting for it in recv()."""
        if self._inference_future is None or not self._inference_future.done():
            return
        future, self._inference_future = self._inference_future, None
        try:
            kind, result = future.result()
            with self._status_lock:
                if kind == "custom":
                    self.custom_prediction, self.custom_confidence = result
                    # Keep every label change, even at low confidence. The
                    # displayed score makes uncertainty visible, but never
                    # hides a possible word from the live sentence.
                    if (
                        self.custom_confidence is not None
                        and (not self.custom_sentence_words or self.custom_sentence_words[-1] != self.custom_prediction)
                    ):
                        self.custom_sentence_words.append(self.custom_prediction)
                        self.custom_sentence_scores.append(self.custom_confidence)
                        self.custom_sentence = " ".join(self.custom_sentence_words)
                        self.custom_sentence_confidence = float(np.mean(self.custom_sentence_scores))
                else:
                    self.prediction, self.confidence = result
        except (OSError, ValueError, tf.errors.OpError):
            with self._status_lock:
                if CUSTOM_MODEL_PATH.exists():
                    self.custom_prediction = "Custom model unavailable"
                    self.custom_confidence = None
                else:
                    self.prediction = "Inference unavailable"
                    self.confidence = None

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        """Keep the camera responsive by dropping expensive work, never queuing it."""
        self.frame_count += 1
        self._apply_finished_inference()
        # Process every second input frame. Returning the last composed preview
        # drops stale work instead of allowing seconds of camera backlog.
        if self.last_preview is not None and self.frame_count % 2:
            return av.VideoFrame.from_ndarray(self.last_preview, format="bgr24")

        image = frame.to_ndarray(format="bgr24")
        if image.shape[1] > 640:
            scale = 640 / image.shape[1]
            image = cv2.resize(image, (640, max(1, int(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        annotated, crop = annotate_live_frame_and_crop(image)
        with self._frames_lock:
            self.frames.append(crop)
            del self.frames[:-75]
            self.custom_frames.append(crop.copy())
            rolling_frames = list(self.frames)
            custom_window = list(self.custom_frames)

        if self._inference_future is None:
            if self.frame_count % 10 == 0 and CUSTOM_MODEL_PATH.exists() and CUSTOM_LABELS_PATH.exists():
                signature = (CUSTOM_MODEL_PATH.stat().st_mtime_ns, CUSTOM_LABELS_PATH.stat().st_mtime_ns)
                self._inference_future = self._executor.submit(self._run_custom_inference, custom_window, signature)
            elif self.enable_grid and len(rolling_frames) == 75 and self.frame_count % 90 == 0 and CHECKPOINT_PATH.exists():
                self._inference_future = self._executor.submit(self._run_grid_inference, rolling_frames)

        with self._status_lock:
            prediction = self.prediction
            confidence = self.confidence
            custom_prediction = self.custom_prediction
            custom_confidence = self.custom_confidence
            # The preview should show the readable accumulated sentence when
            # the collected-label model has recognized more than one word.
            custom_caption = self.custom_sentence or custom_prediction
            custom_caption_confidence = (
                self.custom_sentence_confidence
                if self.custom_sentence_confidence is not None
                else custom_confidence
            )
            if confidence is not None or custom_confidence is not None:
                self.confidence_history.append(
                    {
                        "Frame": self.frame_count,
                        "GRID confidence (%)": None if confidence is None else confidence * 100,
                        "Label confidence (%)": None if custom_confidence is None else custom_confidence * 100,
                    }
                )
        self.last_preview = make_live_preview(
            annotated, crop, prediction, confidence, custom_caption, custom_caption_confidence
        )
        return av.VideoFrame.from_ndarray(self.last_preview, format="bgr24")

    def get_status(self) -> tuple[str, Optional[float], str, Optional[float]]:
        """Return a consistent snapshot for the Streamlit status cards."""
        with self._status_lock:
            return self.prediction, self.confidence, self.custom_prediction, self.custom_confidence

    def get_confidence_history(self) -> list[dict[str, object]]:
        """Return recent confidence values in display order for the live chart."""
        with self._status_lock:
            return list(self.confidence_history)

    def get_custom_sentence(self) -> tuple[str, Optional[float]]:
        """Return the ordered live dataset-label sentence and its mean confidence."""
        with self._status_lock:
            return self.custom_sentence, self.custom_sentence_confidence

    def clear_custom_sentence(self) -> None:
        """Start a fresh live phrase without restarting the camera."""
        with self._status_lock:
            self.custom_sentence_words.clear()
            self.custom_sentence_scores.clear()
            self.custom_sentence = ""
            self.custom_sentence_confidence = None

    def get_live_attention_frames(self) -> Optional[tf.Tensor]:
        """Return a normalized 75-frame copy suitable for LipNet attention maps."""
        with self._frames_lock:
            frames = list(self.frames)
        if len(frames) != 75:
            return None
        values = np.asarray(frames, dtype=np.float32)[..., np.newaxis]
        mean, std = values.mean(), values.std()
        return tf.convert_to_tensor((values - mean) / (std if std > 0 else 1.0))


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
                    self.burst_status = "Saving 30 word frames..."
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
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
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

    def start_recording(self, max_frames: int = 300) -> None:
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


st.set_page_config(page_title="LipNet GRID", page_icon="👄", layout="wide")
get_history()

with st.sidebar:
    st.header("Model information")
    st.write(f"Checkpoint: `{CHECKPOINT_PATH.name}`")
    st.write("Vocabulary size: 41")
    st.write(f"Input shape: `{INPUT_SHAPE}`")
    st.write("Decoder: `pyctcdecode prefix beam` (KenLM activates automatically if `models/grid_lm.arpa` or `.bin` is added.)")
    if st.button("Clear history"):
        st.session_state["history"] = []
        st.session_state["rolling_frames"] = []
        st.session_state.pop("last_capture_hash", None)
        st.session_state.pop("last_live_history_signature", None)
        st.rerun()

st.title("LipNet: GRID Lip Reading")
st.caption("MediaPipe mouth tracking, beam-search CTC decoding, and WER evaluation.")

checkpoint_available = CHECKPOINT_PATH.exists()
if not checkpoint_available:
    st.warning("LipNet checkpoint is missing: live video will show mouth tracking, but predictions need models/checkpoint.")

dataset_tab, webcam_tab, research_tab, metrics_tab = st.tabs(
    ["🧠 Visual Speech Intelligence", "Live webcam", "🔬 Research & Training Lab", "📊 Metrics"]
)

with dataset_tab:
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
                st.success(f"Prediction: {prediction}")
                st.metric("Confidence", f"{confidence * 100:.2f}%")
                alignment_path = ALIGNMENT_DIR / f"{selected_video.stem}.align"
                wer = calculate_wer(prediction, ground_truth) if alignment_path.exists() else None
                if alignment_path.exists():
                    st.write(f"Ground truth: `{ground_truth}`")
                    st.metric("WER", f"{wer:.2%}" if wer is not None else "Unavailable")
                append_history(prediction, confidence, wer)
                st.session_state["latest_prediction"] = prediction
                render_tts_player(prediction, "dataset_tts")
            except (OSError, ValueError, tf.errors.OpError) as error:
                st.error(f"Dataset inference failed: {error}")

    if bundled_video.exists():
        st.caption("A short bundled test video is available, so you can demo prediction without downloading GRID data.")
        confirmed_demo = st.checkbox("I want to run the bundled video demo", key="confirm_bundled_demo")
        if st.button("Run bundled test video", key="bundled_video_prediction", disabled=not confirmed_demo):
            try:
                prediction, confidence, exported_video = run_uploaded_video_prediction(
                    bundled_video.read_bytes(), bundled_video.suffix
                )
                append_history(prediction, confidence, None)
                st.session_state["latest_prediction"] = prediction
                st.success(f"Prediction: {prediction}")
                st.metric("Prefix-beam confidence", f"{confidence * 100:.2f}%")
                st.video(exported_video)
                st.download_button("Download bundled-video subtitles", exported_video, "lipnet_demo_subtitled.mp4", "video/mp4")
                render_tts_player(prediction, "bundled_video_tts")
            except (OSError, ValueError, tf.errors.OpError) as error:
                st.error(f"Bundled video prediction failed: {error}")

    st.divider()
    st.subheader("Upload a video: predict your collected dataset labels")
    st.caption("Uploaded videos use only your trained labels (for example: hello, yes, no). They do not use the GRID sentence decoder.")
    uploaded_video = st.file_uploader("Choose an MP4/AVI/MOV clip", type=["mp4", "avi", "mov"], key="subtitle_video")
    if uploaded_video is not None and st.button("Predict and create subtitled MP4", type="primary"):
        try:
            suffix = Path(uploaded_video.name).suffix
            prediction, confidence, frame_agreement, segments, exported_video = run_uploaded_dataset_label_prediction(
                uploaded_video.getvalue(), suffix
            )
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
        except (OSError, ValueError, tf.errors.OpError) as error:
            st.error(f"Video prediction/export failed: {error}")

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
        try:
            content = uploaded_video.getvalue()
            suffix = Path(uploaded_video.name).suffix
            model = get_model()
            custom_model, custom_labels = load_custom_classifier()

            with st.status("Processing video for live captions…", expanded=True) as status:
                progress_bar = st.progress(0, text="Starting…")
                segments, subtitled_video, _ = process_video_captions_demo(
                    content,
                    suffix,
                    model,
                    custom_model=custom_model,
                    custom_labels=custom_labels,
                    enable_grid=enable_grid_merged,
                    progress_bar=progress_bar,
                    status_text=status,
                )
                status.update(
                    label=f"Done — {len(segments)} segments processed.",
                    state="complete",
                    expanded=False,
                )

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
                    st.markdown(
                        f"**`{label or '…'}`**  \n"
                        f"⏱ {seg['start_time']:.1f}s – {seg['end_time']:.1f}s  ·  "
                        f"confidence: {conf * 100:.1f}%"
                    )
                    st.divider()

            full_pred = " ".join(
                seg.get("custom_prediction") or seg.get("grid_prediction") or ""
                for seg in segments
            ).strip()
            if full_pred:
                render_tts_player(full_pred, "merged_tts")

        except (OSError, ValueError, tf.errors.OpError) as error:
            st.error(f"Live captioning failed: {error}")

with webcam_tab:
    ground_truth = st.text_input("Ground truth for live WER (optional)")
    st.info("Click START below and allow browser camera access. The preview is split 50/50: live camera on the left and the mouth crop with the live caption on the right.")
    st.caption("Seeing `NotReadableError: Device in use`? Close other camera tabs/apps (Zoom, Teams, Windows Camera and another Streamlit tab), press STOP there, then use SELECT DEVICE here and START again. Browser security prevents this app from releasing a camera owned by another app.")
    enable_grid = st.toggle("Enable slower GRID sentence decoding", value=False, key="enable_grid_sentence")
    st.caption("Keep this off for fast custom-label predictions (hello/yes/no). Turn it on only when you need the heavier 75-frame GRID sentence model.")
    enable_live = st.toggle("Enable live webcam", value=False, key="enable_live_webcam")
    webcam_context = None
    if enable_live:
        st.caption("Now use the component's START button below. Turn this toggle off to remove and stop the webcam component.")
        webcam_context = webrtc_streamer(
            key=f"lipnet-live-camera-v7-grid-{int(enable_grid)}",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=lambda: LiveMouthProcessor(enable_grid=enable_grid),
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
    else:
        st.info("Live camera is off. Enable it only when you are ready to test.")
    if webcam_context and webcam_context.video_processor:
        @st.fragment(run_every=1)
        def render_live_status() -> None:
            """Refresh camera status/history without restarting the webcam component."""
            latest = webcam_context.video_processor
            prediction, confidence, custom_prediction, custom_confidence = latest.get_status()
            custom_sentence, custom_sentence_confidence = latest.get_custom_sentence()
            uses_custom_model = custom_confidence is not None
            active_prediction = (
                custom_sentence if uses_custom_model and custom_sentence else custom_prediction
            ) if uses_custom_model else prediction
            active_confidence = (
                custom_sentence_confidence
                if uses_custom_model and custom_sentence_confidence is not None
                else custom_confidence
            ) if uses_custom_model else confidence
            source = "Your collected-label model" if uses_custom_model else "GRID sentence model"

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

            if active_confidence is not None and active_prediction.strip():
                signature = f"{source}:{active_prediction.strip().lower()}"
                if st.session_state.get("last_live_history_signature") != signature:
                    append_history(active_prediction, active_confidence, live_wer)
                    st.session_state["last_live_history_signature"] = signature
                    st.session_state["latest_prediction"] = active_prediction
            if st.button("Use latest live prediction", key="capture_live_prediction"):
                st.session_state["latest_prediction"] = active_prediction
            st.subheader("Prediction history (last 10)")
            st.dataframe(get_history()[-10:], use_container_width=True, hide_index=True)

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
    st.subheader("Build your live mouth dataset")
    st.write("To add any new word: enter its label, save varied mouth samples while saying it, then use **Train / refresh** below. Every dataset folder is detected automatically — no code changes needed for future labels.")

    label = st.text_input("Target label", placeholder="e.g. a, hello, yes, no", key="collect_main_label")

    st.markdown("### 🎯 Two ways to collect samples")
    st.caption("Choose whichever is more convenient — you can mix both methods for the same label.")

    method_col1, method_col2 = st.columns(2, gap="medium")

    # ── Method 1: 30 rapid frames from webcam ──
    with method_col1:
        st.markdown("**🎥 Record 30 rapid frames (webcam)**")
        st.caption("Say the word clearly while the camera records. The next 30 frames are saved together.")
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
        if st.button("⏺ Record 30 frames", type="primary", key="collect_frames_btn"):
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

    # ── Method 2: Upload MP4 video ──
    with method_col2:
        st.markdown("**📁 Upload MP4 video (extract frames)**")
        st.caption("Upload a short clip of someone saying your target word. Mouth crops are extracted from every 2nd frame.")

        mp4_label = st.text_input(
            "Label (same as above, or enter a new one)",
            placeholder="e.g. hello, yes, no",
            key="mp4_collect_label",
        )
        mp4_upload = st.file_uploader(
            "Choose an MP4 / AVI / MOV clip",
            type=["mp4", "avi", "mov"],
            key="mp4_collect_upload",
        )

        if mp4_upload is not None:
            if mp4_label.strip():
                if st.button("📤 Extract frames from MP4", type="primary", key="extract_mp4_btn"):
                    with st.spinner(f"Extracting mouth crops from video for '{mp4_label.strip()}'…"):
                        ok, msg, count = extract_mp4_to_dataset(
                            mp4_upload.getvalue(), Path(mp4_upload.name).suffix, mp4_label.strip()
                        )
                    if ok:
                        st.success(msg)
                        st.info("Now click **Train / refresh** below to include these new samples.")
                    else:
                        st.error(msg)
            else:
                st.caption("⚠️ Enter a label name above first.")

        st.caption("💡 Tip: A 5–10 second video at 15 fps yields 40–80 varied mouth crops.")

    # ── Decode with trained model ──
    st.divider()
    st.subheader("🧪 Decode with your trained model")
    st.caption(
        "Test your trained custom-label classifier on **individual images** or on "
        "**full videos**. Both methods use the same model trained below."
    )

    decode_img_col, decode_vid_col = st.columns(2, gap="medium")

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
                        results.append({"File": img_file.name, "Prediction": "⚠️ unreadable", "Confidence": "—"})
                        continue
                    label, conf, top3 = classify_crop(custom_model, custom_labels, img)
                    results.append(
                        {
                            "File": img_file.name,
                            "Prediction": label,
                            "Confidence": f"{conf * 100:.1f}%",
                            "Top-3": ", ".join(f"{l} ({c * 100:.1f}%)" for l, c in top3),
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
                                st.caption("Top-3: " + ", ".join(f"{l} ({c * 100:.1f}%)" for l, c in top3))
                            else:
                                st.error("Could not read the selected image.")

    # ── Video decode ──
    with decode_vid_col:
        st.markdown("**🎬 Video decode (full captions)**")
        st.caption("Upload a short MP4/AVI/MOV clip and get a timestamped caption transcript.")

        decode_video_file = st.file_uploader(
            "Choose a video clip",
            type=["mp4", "avi", "mov"],
            key="decode_video_upload",
        )
        if decode_video_file is not None and st.button("▶️ Decode video", key="btn_decode_video"):
            try:
                model = get_model()
                custom_model, custom_labels = load_custom_classifier()

                with st.status("Decoding video…", expanded=True) as status:
                    pbar = st.progress(0)
                    segs, sub_video, _ = process_video_captions_demo(
                        decode_video_file.getvalue(),
                        Path(decode_video_file.name).suffix,
                        model,
                        custom_model=custom_model,
                        custom_labels=custom_labels,
                        enable_grid=True,
                        progress_bar=pbar,
                        status_text=status,
                    )
                    status.update(label=f"Decoded {len(segs)} segments", state="complete", expanded=False)

                vcol, tcol = st.columns(2)
                with vcol:
                    st.caption("▶️ Subtitled replay")
                    st.video(sub_video)
                    st.download_button("Download MP4", sub_video, "decoded.mp4", "video/mp4")
                with tcol:
                    st.caption("💬 Timestamped transcript")
                    for s in segs:
                        lbl = (s.get("custom_prediction") or s.get("grid_prediction") or "").strip()
                        cf = s.get("custom_confidence") or s.get("grid_confidence") or 0.0
                        if cf is None:
                            cf = 0.0
                        st.markdown(f"**`{lbl or '…'}`**  ·  {s['start_time']:.1f}s–{s['end_time']:.1f}s  ·  {cf*100:.1f}%")
                        st.divider()

            except (OSError, ValueError, tf.errors.OpError) as error:
                st.error(f"Video decoding failed: {error}")

    # ── Record webcam video ──
    st.divider()
    st.subheader("🎥 Record webcam video for analysis & dataset")
    st.caption(
        "Record a short clip from your webcam, then extract dataset frames for "
        "training or run LipNet decoding on it."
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
        if st.button("⏺ Start recording (20 s max)", key="btn_start_rec"):
            proc = record_ctx.video_processor if record_ctx else None
            if proc is not None:
                proc.start_recording(max_frames=300)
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
                try:
                    with st.spinner("Running LipNet inference on recorded video…"):
                        model = get_model()
                        custom_model, custom_labels = load_custom_classifier()
                        segs, sub_video, _ = process_video_captions_demo(
                            mp4_temp.read_bytes(),
                            ".mp4",
                            model,
                            custom_model=custom_model,
                            custom_labels=custom_labels,
                            enable_grid=True,
                        )
                        st.session_state["rec_analysis"] = segs
                        st.session_state["rec_subtitled"] = sub_video
                        st.success("Analysis complete!")
                finally:
                    mp4_temp.unlink(missing_ok=True)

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
                st.markdown(
                    f"**`{label or '…'}`**  ·  "
                    f"{seg['start_time']:.1f}s – {seg['end_time']:.1f}s  ·  "
                    f"{conf * 100:.1f}%"
                )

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
    else:
        st.info("No custom-label samples found yet. Use one of the two methods above to create `dataset/<label>` folders.")
        st.code("python train_model.py --epochs 20", language="bash")

    st.divider()
    st.subheader("Hugging Face large-scale lip-reading metadata")
    st.write("MultiVSR provides English-inclusive lip-reading clips and transcripts. This project downloads metadata only by default; the full video archive is about 43 GB and requires dataset access/preprocessing.")
    st.code("pip install -r requirements.txt\npython download_hf_metadata.py --limit 1000", language="bash")

with metrics_tab:
    st.subheader("📊 Accuracy & Prediction Dashboard")
    st.caption("All metrics update automatically as you run predictions.")

    per_label_metrics_path = APP_DIR.parent / "models" / "per_label_metrics.json"
    per_label_graph_path = APP_DIR.parent / "models" / "per_label_metrics.png"
    graph_path = APP_DIR.parent / "models" / "training_accuracy.png"
    history = get_history()

    # ── Top-level summary cards ──
    if history:
        conf_values = [item["confidence"] * 100 for item in history]
        known_wer = [item["wer"] for item in history if item["wer"] is not None]
        avg_conf = float(np.mean(conf_values))

        row1a, row1b, row1c, row1d = st.columns(4)
        row1a.metric("🔢 Total predictions", len(history))
        row1b.metric("⭐ Average confidence", f"{avg_conf:.1f}%")
        row1c.metric(
            "📉 Avg WER",
            f"{np.mean(known_wer):.1%}" if known_wer else "—",
            help="Word Error Rate — lower is better. Needs ground truth input.",
        )
        best_idx = int(np.argmax(conf_values))
        row1d.metric(
            "🏆 Best prediction",
            f"{history[best_idx]['prediction'][:20]}",
            help=f"Confidence: {conf_values[best_idx]:.1f}%",
        )
    else:
        st.info("💡 Run a prediction in **Visual Speech Intelligence** or **Live webcam** to see metrics here.")

    # ── Row 2: label metrics / training graph side by side ──
    col_left, col_right = st.columns(2, gap="medium")

    with col_left:
        # Per-label validation accuracy & confidence
        if per_label_metrics_path.exists():
            try:
                per_label_metrics = json.loads(per_label_metrics_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                per_label_metrics = []
            if per_label_metrics:
                st.subheader("🏷️ Per-label accuracy & confidence")
                st.caption("Held-out images from each `dataset/<label>` folder. Low values = need more varied samples.")
                st.dataframe(per_label_metrics, use_container_width=True, hide_index=True)
                st.bar_chart(
                    per_label_metrics,
                    x="Label",
                    y=["Validation accuracy (%)", "Average confidence (%)"],
                    x_label="Label",
                    y_label="Percent (%)",
                    height=280,
                )
                if per_label_graph_path.exists():
                    with st.expander("📈 Per-label comparison chart"):
                        st.image(str(per_label_graph_path), caption="Validation accuracy vs average confidence per label")

    with col_right:
        # Training accuracy graph
        if graph_path.exists():
            st.subheader("🧠 Classifier training history")
            st.caption("Training vs validation accuracy over epochs — the gap shows overfitting.")
            st.image(str(graph_path), caption="Training accuracy (blue) vs validation accuracy (orange)")
        elif per_label_metrics_path.exists():
            st.caption("📉 Train the classifier in **Research & Training Lab** to see its accuracy graph here.")

    # ── Row 3: Prediction history charts ──
    if history:
        st.divider()
        st.subheader("📈 Prediction confidence trends")

        trend_col, dist_col = st.columns(2, gap="medium")

        with trend_col:
            # Confidence trend with moving average
            conf_series = [item["confidence"] * 100 for item in history]
            trend_data = {"Confidence (%)": conf_series}
            # Simple moving average (window = max(3, len/5))
            if len(conf_series) >= 5:
                window = max(3, len(conf_series) // 5)
                ma = list(np.convolve(conf_series, np.ones(window) / window, mode="valid"))
                # Pad front to align length
                padding = [None] * (len(conf_series) - len(ma))
                trend_data["Trend (avg)"] = padding + ma

            st.line_chart(trend_data, y_label="Confidence (%)", height=250)
            st.caption("Blue line = per-prediction confidence. Orange line = moving average trend.")

        with dist_col:
            # Confidence distribution histogram
            if len(conf_series) >= 3:
                bins = [0, 20, 40, 60, 80, 100]
                labels = ["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"]
                counts, _ = np.histogram(conf_series, bins=bins)
                hist_data = {"Confidence range": labels, "Predictions": counts}
                st.bar_chart(
                    hist_data,
                    x="Confidence range",
                    y="Predictions",
                    x_label="Confidence range",
                    y_label="Count",
                    height=250,
                )
                st.caption("Confidence distribution — most predictions should fall in the 80–100% bar for a well-trained model.")
            else:
                st.info("📊 Run at least 3 predictions to see the confidence distribution chart.")

        # ── Row 4: Label frequency + WER trend ──
        st.divider()
        freq_col, wer_col = st.columns(2, gap="medium")

        with freq_col:
            # Label prediction frequency
            labels_in_history = [str(item["prediction"]) for item in history if item["prediction"].strip()]
            if labels_in_history:
                from collections import Counter
                label_counts = Counter(labels_in_history)
                freq_data = {"Label": list(label_counts.keys()), "Count": list(label_counts.values())}
                st.subheader("🔤 Predicted label frequency")
                st.caption("How often each word was predicted across all runs.")
                st.bar_chart(freq_data, x="Label", y="Count", x_label="Label", y_label="Times predicted", height=250)

        with wer_col:
            # WER trend
            if known_wer:
                wer_values = [float(w) * 100 for w in known_wer]
                st.subheader("📉 WER trend (lower is better)")
                st.line_chart({"WER (%)": wer_values}, y_label="WER (%)", height=250)
                st.caption("Word Error Rate trend across predictions with ground truth.")
            else:
                st.subheader("📉 WER trend")
                st.info("✏️ Enter ground truth text during GRID predictions to track WER here.")
                st.caption("WER measures how many word errors LipNet makes vs the true sentence.")

        # ── Row 5: Full history table ──
        st.divider()
        st.subheader("📋 Full prediction history")
        if history:
            # Color-code confidence in the table
            display_history = history[::-1]  # newest first
            st.dataframe(display_history, use_container_width=True, hide_index=True)
            # Quick stats row
            high_conf = sum(1 for h in history if h["confidence"] >= 0.8)
            mid_conf = sum(1 for h in history if 0.5 <= h["confidence"] < 0.8)
            low_conf = sum(1 for h in history if h["confidence"] < 0.5)
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("🟢 High confidence (≥80%)", high_conf)
            col_b.metric("🟡 Medium (50–80%)", mid_conf)
            col_c.metric("🔴 Low (<50%)", low_conf)
            st.caption("🟢 High = model is confident  ·  🟡 Medium = may need more data  ·  🔴 Low = retrain with more samples")
    else:
        # Show per-label even without prediction history
        if not per_label_metrics_path.exists() and not graph_path.exists():
            pass  # already showed the info message above
        else:
            st.info("💡 Run predictions to populate the charts above. Per-label accuracy is shown regardless.")
