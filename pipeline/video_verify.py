"""Video verification for the automatic dataset builder (pipeline v2).

Before any expensive processing, every input video is verified structurally.
If verification fails the build stops immediately with a *human-readable*
error — a corrupt file, a video with no frames, no usable FPS, a tiny
resolution, or a video that contains no face at all can never produce mouth
crops, so there is no point decoding it.

Design notes
------------
- **Hard failures** (stop the whole build with a clear message): unreadable
  container, no video stream, no/unknown FPS, resolution below 64x64, zero
  frames, near-zero duration, no face anywhere in a generous sample.
- **Soft warnings** (never stop the build): no audio stream, no speech
  detected.  These are surfaced to the user and the builder falls back to
  scoring every frame.  A speech-detection miss must never be allowed to
  discard a whole video — that was a root cause of the old
  "build finished but produced no candidates" failure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import av
import cv2

from training.utils import log

_MIN_WIDTH = 64
_MIN_HEIGHT = 64
_MIN_DURATION_S = 0.5
_FACE_SAMPLE_FRAMES = 60          # frames sampled for the face-presence check
_FACE_SAMPLE_STEP_CAP = 8         # at most every Nth frame is sampled


class VideoVerificationError(Exception):
    """Raised when a video fails structural verification."""

    def __init__(self, message: str, *, path: Optional[Path] = None) -> None:
        self.message = message
        self.path = str(path) if path is not None else ""
        super().__init__(self.message)

    @property
    def human_readable(self) -> str:
        where = f" ({self.path})" if self.path else ""
        return f"Video verification failed{where}: {self.message}"


@dataclass
class VideoInfo:
    """Verified metadata about one input video."""

    path: Path
    fps: float
    width: int
    height: int
    frame_count: int
    codec: str
    duration_s: float
    has_audio: bool
    audio_codec: str = ""
    estimated_frame_count: bool = False
    face_detected: bool = True
    warnings: List[str] = field(default_factory=list)

    @property
    def resolution(self) -> str:
        return f"{self.width}x{self.height}"

    def summary_line(self) -> str:
        return (
            f"{self.path.name}: {self.resolution} @ {self.fps:.2f} fps, "
            f"{self.frame_count} frames, {self.duration_s:.1f}s, "
            f"codec={self.codec}, audio={'yes' if self.has_audio else 'no'}"
        )


# ---------------------------------------------------------------------------
# Metadata probing (PyAV)
# ---------------------------------------------------------------------------

def _probe_video(path: Path) -> VideoInfo:
    """Open with PyAV and pull codec / container metadata (no frame decode)."""
    try:
        container = av.open(str(path))
    except Exception as exc:  # noqa: BLE001
        raise VideoVerificationError(
            "the file could not be opened by the video decoder "
            f"({type(exc).__name__}: {exc}). It may be corrupt, truncated, "
            "or not a video file at all.", path=path) from exc

    try:
        streams = [s for s in container.streams if s.type == "video"]
        if not streams:
            raise VideoVerificationError(
                "no video stream found — the file contains no playable video.",
                path=path)
        stream = streams[0]
        ctx = stream.codec_context
        codec = (getattr(ctx, "name", None) or getattr(stream, "name", None)
                 or "unknown")
        width = int(getattr(ctx, "width", 0) or getattr(stream, "width", 0) or 0)
        height = int(getattr(ctx, "height", 0) or getattr(stream, "height", 0) or 0)

        fps = 0.0
        avg_rate = stream.average_rate
        if avg_rate and float(avg_rate) > 0:
            fps = float(avg_rate)
        elif getattr(stream, "guessed_rate", None):
            fps = float(stream.guessed_rate)
        if fps <= 0:
            raise VideoVerificationError(
                "could not determine the video FPS — the stream has no usable "
                "frame rate.", path=path)

        duration_s = 0.0
        if stream.duration:
            tb = float(stream.time_base or 0)
            if tb > 0:
                duration_s = float(stream.duration) * tb
        if duration_s <= 0 and container.duration:
            # container.duration is in AV_TIME_BASE units (1e-6 s).
            duration_s = float(container.duration) / 1_000_000.0

        frame_count = int(stream.frames or 0)
        estimated = False
        if frame_count <= 0 and duration_s > 0:
            frame_count = int(round(duration_s * fps))
            estimated = True

        has_audio = any(s.type == "audio" for s in container.streams)
        audio_codec = ""
        if has_audio:
            for s in container.streams:
                if s.type == "audio" and getattr(s.codec_context, "name", None):
                    audio_codec = s.codec_context.name
                    break

        # Structural checks (hard failures).
        if width < _MIN_WIDTH or height < _MIN_HEIGHT:
            raise VideoVerificationError(
                f"resolution {width}x{height} is too small — at least "
                f"{_MIN_WIDTH}x{_MIN_HEIGHT} is required for usable mouth crops.",
                path=path)
        if frame_count <= 0:
            raise VideoVerificationError(
                "video reports zero frames — nothing to process.", path=path)
        if duration_s < _MIN_DURATION_S:
            raise VideoVerificationError(
                f"video is too short ({duration_s:.2f}s) — at least "
                f"{_MIN_DURATION_S:.1f}s is required.", path=path)
        if not codec or codec == "unknown":
            raise VideoVerificationError(
                "video has no readable codec.", path=path)

        return VideoInfo(
            path=Path(path), fps=fps, width=width, height=height,
            frame_count=frame_count, codec=codec, duration_s=duration_s,
            has_audio=has_audio, audio_codec=audio_codec,
            estimated_frame_count=estimated,
        )
    finally:
        container.close()


# ---------------------------------------------------------------------------
# Face-presence sample check
# ---------------------------------------------------------------------------

def _check_face_present(video: Path, frame_count: int, num_faces: int,
                        landmarker=None) -> bool:
    """Sample a sparse set of frames and look for at least one face."""
    step = max(1, min(frame_count // _FACE_SAMPLE_FRAMES, _FACE_SAMPLE_STEP_CAP))
    from pipeline.face_tracking import LargestFaceLandmarker, extract_face_frame
    if landmarker is None:
        landmarker = LargestFaceLandmarker(num_faces=num_faces).landmarker
    cap = cv2.VideoCapture(str(video))
    try:
        idx = 0
        checked = 0
        while idx < frame_count and checked < _FACE_SAMPLE_FRAMES:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                break
            checked += 1
            if extract_face_frame(frame, landmarker=landmarker,
                                  frame_index=idx) is not None:
                return True
            idx += step
        return False
    finally:
        cap.release()


# ---------------------------------------------------------------------------
# Public verification entry point
# ---------------------------------------------------------------------------

def verify_video(
    path: Path,
    *,
    num_faces: int = 5,
    landmarker=None,
    sample_frames: int = _FACE_SAMPLE_FRAMES,
) -> VideoInfo:
    """Verify one video; raise :class:`VideoVerificationError` on hard failure.

    Returns a :class:`VideoInfo` with metadata and soft ``warnings`` (e.g.
    "no audio stream", "no speech detected") — warnings never abort the build.
    """
    path = Path(path)
    info = _probe_video(path)

    # Face presence: hard stop when the video genuinely has no face.
    info.face_detected = _check_face_present(
        path, info.frame_count, num_faces, landmarker=landmarker)
    if not info.face_detected:
        raise VideoVerificationError(
            "no face was detected in any sampled frame — a video without a "
            "visible face cannot produce mouth crops.", path=path)

    # Speech presence: soft warning only (a speech-detection miss must never
    # reject the whole video).
    if not info.has_audio:
        info.warnings.append(
            "no audio track — speech will be detected visually from mouth motion.")
    else:
        try:
            from pipeline.audio_vad import AudioVAD
            mask = AudioVAD().extract_mask(path, info.fps, info.frame_count)
            if mask is not None and not mask.any():
                info.warnings.append(
                    "no speech detected in the audio track — the builder will "
                    "score all frames instead of gating on speech.")
        except Exception as exc:  # noqa: BLE001
            log.warning("Audio VAD probe failed during verification: %s", exc)

    log.info("Verified %s", info.summary_line())
    return info


__all__ = ["VideoInfo", "VideoVerificationError", "verify_video"]
