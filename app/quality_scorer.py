"""Mouth-crop quality scoring for the live webcam pipeline.

Computes a 0-100 composite quality score from independent signals:

- **Blur**          — variance of the Laplacian (focus sharpness)
- **Brightness**    — mean intensity, penalising both too-dark and blown-out
- **Contrast**      — standard deviation of intensity (dynamic range)
- **Face visibility** — whether MediaPipe actually located the face and how
  much of the frame the mouth box occupies
- **Motion blur**   — inter-frame intensity difference as a proxy for motion

A score below :data:`GOOD_QUALITY_THRESHOLD` returns actionable hints such as
"Move closer", "Increase lighting" or "Face not centered".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import cv2
import numpy as np

GOOD_QUALITY_THRESHOLD = 70.0

# Weights must sum to 1.0.
_WEIGHTS = {
    "blur": 0.30,
    "brightness": 0.15,
    "contrast": 0.15,
    "face_visibility": 0.25,
    "motion": 0.15,
}

_HINTS_MOVE_CLOSER = "Move closer to the camera"
_HINTS_LIGHTING = "Increase lighting"
_HINTS_FACE_CENTER = "Face not centered"


@dataclass(frozen=True)
class QualityReport:
    """Result of one quality evaluation."""

    total: float = 0.0
    blur: float = 0.0
    brightness: float = 0.0
    contrast: float = 0.0
    face_visibility: float = 0.0
    motion: float = 0.0
    hints: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_good(self) -> bool:
        return self.total >= GOOD_QUALITY_THRESHOLD


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return min(max(float(value), low), high)


def _laplacian_blur_score(gray: np.ndarray) -> float:
    """Sharpness score from Laplacian variance, normalised to 0-100."""
    if gray.size == 0:
        return 0.0
    variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Empirically good crops sit above ~80-120; map 0..200 -> 0..100.
    return _clamp(variance * 0.6)


def _brightness_score(gray: np.ndarray) -> float:
    """Centered-peak score: ideal mean 128, penalising both extremes."""
    if gray.size == 0:
        return 0.0
    mean = float(gray.mean())
    # Distance from the sweet spot of 128, scaled so a 90-unit swing -> 0.
    return _clamp(100.0 - abs(mean - 128.0) * (100.0 / 90.0))


def _contrast_score(gray: np.ndarray) -> float:
    """Contrast from intensity std; 0-255 scale maps linearly to 0-100."""
    if gray.size == 0:
        return 0.0
    std = float(gray.std())
    return _clamp(std * (100.0 / 60.0))


class MouthQualityScorer:
    """Evaluate crop quality; cheap enough to run per MediaPipe frame."""

    def __init__(self) -> None:
        self._previous_gray: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._previous_gray = None

    def score(
        self,
        crop: np.ndarray,
        *,
        used_fallback: bool,
        box: Optional[Sequence[int]] = None,
        frame_shape: Optional[Sequence[int]] = None,
    ) -> QualityReport:
        """Score a grayscale/BGR mouth crop.

        Parameters
        ----------
        crop:
            Mouth crop (BGR or grayscale). Grayscale is expected from the
            normal pipeline (140x46).
        used_fallback:
            True when MediaPipe found no face and the legacy crop box was used.
        box:
            ``(left, top, right, bottom)`` mouth box in the original frame.
        frame_shape:
            ``(height, width)`` of the original frame, used to judge how much
            of the frame the mouth occupies.
        """
        gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        blur = _laplacian_blur_score(gray)
        brightness = _brightness_score(gray)
        contrast = _contrast_score(gray)

        # Face visibility: hard 0 when no face was detected.
        if used_fallback:
            face_visibility = 0.0
        else:
            face_visibility = 100.0
            if box is not None and frame_shape is not None:
                left, top, right, bottom = box
                frame_area = float(frame_shape[0]) * float(frame_shape[1])
                mouth_area = float(max(right - left, 1)) * float(max(bottom - top, 1))
                coverage = mouth_area / max(frame_area, 1.0)
                # Mouth should occupy a reasonable fraction of the frame; both
                # too small (far away) and oversized (too close) reduce score.
                face_visibility = _clamp(100.0 * (1.0 - abs(coverage - 0.08) * 5.0))

        # Motion: mean abs diff vs the previous crop, normalised.
        motion = 100.0
        if self._previous_gray is not None and self._previous_gray.shape == gray.shape:
            diff = float(np.mean(np.abs(gray.astype(np.int16) - self._previous_gray.astype(np.int16))))
            motion = _clamp(100.0 - diff * 2.5)
        self._previous_gray = gray.copy()

        total = (
            blur * _WEIGHTS["blur"]
            + brightness * _WEIGHTS["brightness"]
            + contrast * _WEIGHTS["contrast"]
            + face_visibility * _WEIGHTS["face_visibility"]
            + motion * _WEIGHTS["motion"]
        )

        hints: list[str] = []
        if face_visibility == 0.0:
            # A missing face is disqualifying for lip-reading; cap the score so
            # a high blur/contrast on a non-face crop can never look "good".
            total = min(total, 60.0)
            hints.append("Face not detected — center your face in the frame")
        if total < GOOD_QUALITY_THRESHOLD:
            if 0.0 < face_visibility < 60:
                hints.append(_HINTS_MOVE_CLOSER)
            if brightness < 60:
                hints.append(_HINTS_LIGHTING)
            if blur < 55:
                hints.append(_HINTS_FACE_CENTER)
            if not hints:
                hints.append("Improve lighting and keep steady")

        return QualityReport(
            total=round(total, 1),
            blur=round(blur, 1),
            brightness=round(brightness, 1),
            contrast=round(contrast, 1),
            face_visibility=round(face_visibility, 1),
            motion=round(motion, 1),
            hints=tuple(hints),
        )


__all__ = ["GOOD_QUALITY_THRESHOLD", "MouthQualityScorer", "QualityReport"]
