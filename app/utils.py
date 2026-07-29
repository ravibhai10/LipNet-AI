"""GRID dataset loading, CTC decoding, and evaluation helpers."""

from pathlib import Path
from typing import List, Optional, Tuple
import warnings
from functools import lru_cache
import tempfile

import cv2
import numpy as np
import tensorflow as tf

from mouth_detection import get_mouth_crop


APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR.parent / "data" / "s1"
ALIGNMENT_DIR = APP_DIR.parent / "data" / "alignments" / "s1"
vocab = [character for character in "abcdefghijklmnopqrstuvwxyz'?!123456789 "]
char_to_num = tf.keras.layers.StringLookup(vocabulary=vocab, oov_token="")
num_to_char = tf.keras.layers.StringLookup(
    vocabulary=char_to_num.get_vocabulary(), oov_token="", invert=True
)

# The first output is unused/OOV, indexes 1..39 map to this project's
# characters, and the final output is the CTC blank.  Keeping all 41 entries
# aligned with the trained model is essential for pyctcdecode.
PYCTC_LABELS = ["<unk>"] + vocab + [""]
KENLM_PATHS = (APP_DIR.parent / "models" / "grid_lm.bin", APP_DIR.parent / "models" / "grid_lm.arpa")


@lru_cache(maxsize=1)
def get_prefix_decoder():
    """Build the optional pyctcdecode prefix-beam decoder.

    If a GRID KenLM binary/ARPA file is later placed in ``models/``, it is
    automatically used for word-level language-model rescoring.
    """
    try:
        from pyctcdecode import build_ctcdecoder
    except ImportError:
        return None
    lm_path = next((path for path in KENLM_PATHS if path.exists()), None)
    try:
        return build_ctcdecoder(PYCTC_LABELS, kenlm_model_path=str(lm_path) if lm_path else None)
    except (OSError, ValueError, ImportError) as error:
        warnings.warn(f"pyctcdecode is unavailable: {error}", RuntimeWarning)
        return None


def load_video(path: str) -> tf.Tensor:
    """Load a video as normalized 75-style grayscale MediaPipe mouth crops."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(get_mouth_crop(frame)[..., tf.newaxis])
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"No readable frames found in video: {path}")
    frames_tensor = tf.convert_to_tensor(frames, dtype=tf.float32)
    mean = tf.math.reduce_mean(frames_tensor)
    std = tf.math.reduce_std(frames_tensor)
    return (frames_tensor - mean) / tf.maximum(std, tf.constant(1e-6, tf.float32))


def load_alignments(path: str) -> tf.Tensor:
    """Convert a GRID alignment file to its character-token tensor."""
    with Path(path).open("r", encoding="utf-8") as alignment_file:
        lines = alignment_file.readlines()
    tokens: List[str] = []
    for line in lines:
        parts = line.split()
        if len(parts) >= 3 and parts[2] != "sil":
            tokens.extend([" ", parts[2]])
    characters = tf.reshape(tf.strings.unicode_split(tokens, input_encoding="UTF-8"), (-1,))
    return char_to_num(characters)[1:]


def load_data(path: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """Load GRID video and alignment tensors using paths anchored to this module."""
    raw_path = path.numpy().decode("utf-8")
    file_name = Path(raw_path).stem
    video_path = DATA_DIR / f"{file_name}.mpg"
    alignment_path = ALIGNMENT_DIR / f"{file_name}.align"
    return load_video(str(video_path)), load_alignments(str(alignment_path))


def decode_prediction(yhat: tf.Tensor, beam_width: int = 25, use_prefix_beam: bool = True) -> Tuple[str, float]:
    """Decode LipNet probabilities using prefix beam search when available.

    The returned confidence remains the model's CTC beam score; it is not a
    calibrated probability after optional language-model rescoring.
    """
    probabilities = tf.convert_to_tensor(yhat)
    if use_prefix_beam:
        decoder = get_prefix_decoder()
        if decoder is not None:
            # pyctcdecode expects logits. Log-probabilities preserve the model's
            # softmax ranking and avoid a second, lossy conversion.
            logits = np.log(np.clip(probabilities[0].numpy(), 1e-8, 1.0))
            # pyctcdecode renders the unused <unk> class as U+2047. It is not
            # part of LipNet's visible vocabulary, so omit it from the UI text.
            text = decoder.decode(logits, beam_width=beam_width).replace("⁇", "").strip()
            # Use Keras CTC's score for a consistent, bounded UI confidence.
            _, confidence = decode_prediction(probabilities, beam_width=beam_width, use_prefix_beam=False)
            return text, confidence
    batch_size = tf.shape(probabilities)[0]
    input_length = tf.fill([batch_size], tf.shape(probabilities)[1])
    decoded, log_probs = tf.keras.backend.ctc_decode(
        probabilities, input_length=input_length, greedy=False, beam_width=beam_width, top_paths=1
    )
    tokens = decoded[0][0]
    text = tf.strings.reduce_join(num_to_char(tokens)).numpy().decode("utf-8")
    confidence_tensor = tf.exp(log_probs[0])
    confidence = float(tf.clip_by_value(confidence_tensor[0], 0.0, 1.0).numpy())
    return text, confidence


def make_fixed_length_frames(frames: tf.Tensor, target_length: int = 75) -> tf.Tensor:
    """Uniformly sample/pad any mouth-crop sequence to LipNet's 75 frames."""
    frame_count = int(tf.shape(frames)[0].numpy())
    if frame_count < 1:
        raise ValueError("The uploaded video contains no readable frames.")
    if frame_count == target_length:
        return frames
    indices = tf.cast(tf.linspace(0.0, float(frame_count - 1), target_length), tf.int32)
    return tf.gather(frames, indices)


def burn_subtitles(input_path: str, text: str) -> bytes:
    """Return an MP4 copy with a readable predicted-text subtitle overlay."""
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("The uploaded video could not be read for subtitle export.")
    output_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise OSError("OpenCV could not create the subtitle video.")
    try:
        subtitle = text[:100] or "(no prediction)"
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            baseline = height - 28
            cv2.rectangle(frame, (0, height - 70), (width, height), (0, 0, 0), -1)
            cv2.putText(frame, subtitle, (20, baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2, cv2.LINE_AA)
            writer.write(frame)
    finally:
        cap.release()
        writer.release()
    try:
        return Path(output_path).read_bytes()
    finally:
        Path(output_path).unlink(missing_ok=True)


def calculate_wer(prediction: str, ground_truth: str) -> Optional[float]:
    """Return lowercase, stripped word error rate or None when jiwer is unavailable."""
    try:
        from jiwer import wer
    except ImportError:
        warnings.warn("jiwer is not installed; WER is unavailable.", RuntimeWarning)
        return None
    return float(wer(ground_truth.strip().lower(), prediction.strip().lower()))
