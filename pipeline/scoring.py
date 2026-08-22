"""Score-based frame quality model for the automatic dataset builder (v2).

This replaces the old *hard-gate* assessment (``pipeline.quality``) where a
single failing check rejected the frame outright.  Hard gates were the root
cause of "build finished but produced no candidates": any one weak signal —
a slightly low sharpness, a small mouth, a modest head turn — killed an
otherwise useful crop.

The new model is **score-only**.  Every frame that shows a face receives
eight 0-100 component scores and one weighted **Overall** score:

- ``blur``        Laplacian sharpness of the mouth crop
- ``brightness``  distance of mean intensity from the 128 midpoint
- ``pose``        head yaw/roll (0 = camera-facing, upright)
- ``speech``      lip-motion activity relative to the adaptive threshold
- ``mouth_size``  mouth box height in source pixels (face proximity)
- ``occlusion``   fraction of mouth landmarks clipped by the frame edge
- ``motion``      inter-frame displacement (motion-blur proxy)
- ``face``        confidence that a real face-mesh landmark was found

Nothing is rejected here.  Selection and rejection happen later, by *ranking*
against these scores (``pipeline.ranking``), so a video can always produce
its top-K best frames instead of being zeroed out by one weak signal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import cv2
import numpy as np

# Component scores in the order they appear in reports / sidecars.
COMPONENT_KEYS: tuple = (
    "blur", "brightness", "pose", "speech",
    "mouth_size", "occlusion", "motion", "face",
)

# Weights for the Overall score (must sum to 1.0).
WEIGHTS: Dict[str, float] = {
    "blur": 0.18,
    "brightness": 0.10,
    "pose": 0.14,
    "speech": 0.18,
    "mouth_size": 0.12,
    "occlusion": 0.10,
    "motion": 0.10,
    "face": 0.08,
}

# Tuning knobs for the component scorers.
_OPTIMAL_MEAN = 128.0
_BRIGHTNESS_SPAN = 90.0
_POSE_FREE_YAW_DEG = 10.0
_POSE_FREE_ROLL_DEG = 8.0
_POSE_PENALTY_PER_DEG = 1.5
_MOUTH_H_SCALE = 2.0               # mouth_h_px * this -> score
_MOTION_PENALTY_PER_DIFF = 2.5
_MOTION_DIFF_HIGH = 15.0           # crop diff above which low sharpness adds penalty
_TENENGRAD_LOW = 40.0
_MOTION_SHARP_PENALTY = 20.0
_SPEECH_MID = 50.0                 # neutral speech score when no threshold yet
_SPEECH_GAIN = 40.0                # excess-over-threshold -> score gain
_FACE_NO_FACE_SCORE = 25.0
_FALLBACK_OVERALL_CAP = 45.0       # no real face can never rank high


@dataclass
class FrameScore:
    """One frame's complete quality assessment (scores + raw metrics)."""

    overall: float
    components: Dict[str, float]          # the 8 named 0-100 scores
    metrics: Dict[str, float]             # raw signals behind the scores
    face_detected: bool = True

    @property
    def weakest_component(self) -> str:
        """Name of the lowest-scoring component (used as the reject reason)."""
        if not self.components:
            return "quality"
        return min(self.components, key=self.components.get)


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return min(max(float(value), low), high)


def _tenengrad(gray: np.ndarray) -> float:
    """Sobel-based edge energy (mean squared gradient magnitude)."""
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))


# ---------------------------------------------------------------------------
# Component scorers (each returns 0-100)
# ---------------------------------------------------------------------------

def blur_score(lap_var: float) -> float:
    return _clamp(lap_var * 0.6)


def brightness_score(mean: float) -> float:
    return _clamp(100.0 - abs(mean - _OPTIMAL_MEAN) * (100.0 / _BRIGHTNESS_SPAN))


def pose_score(yaw: float, roll: float) -> float:
    penalty = (
        max(0.0, abs(yaw) - _POSE_FREE_YAW_DEG)
        + max(0.0, abs(roll) - _POSE_FREE_ROLL_DEG)
    ) * _POSE_PENALTY_PER_DEG
    return _clamp(100.0 - penalty)


def speech_score(activity: Optional[float], threshold: Optional[float]) -> float:
    """Map lip-motion activity relative to the adaptive threshold onto 0-100.

    ``activity == threshold`` -> 50 (borderline); well above -> ~100;
    below -> lower.  With no threshold yet a neutral 50 is returned so the
    component never zeroes a frame by itself.
    """
    if activity is None or threshold is None or threshold <= 0:
        return _SPEECH_MID
    excess = (float(activity) - float(threshold)) / float(threshold)
    return _clamp(_SPEECH_MID + excess * _SPEECH_GAIN)


def mouth_size_score(mouth_h_px: float) -> float:
    return _clamp(mouth_h_px * _MOUTH_H_SCALE)


def occlusion_score(occlusion_frac: float) -> float:
    return _clamp((1.0 - occlusion_frac) * 100.0)


def motion_score(diff: Optional[float], tenengrad: Optional[float]) -> float:
    if diff is None:
        return 100.0
    score = 100.0 - diff * _MOTION_PENALTY_PER_DIFF
    if diff > _MOTION_DIFF_HIGH and tenengrad is not None and tenengrad < _TENENGRAD_LOW:
        score -= _MOTION_SHARP_PENALTY
    return _clamp(score)


def face_confidence_score(face_detected: bool) -> float:
    return 100.0 if face_detected else _FACE_NO_FACE_SCORE


# ---------------------------------------------------------------------------
# Main scoring entry point
# ---------------------------------------------------------------------------

def score_frame(
    crop: Optional[np.ndarray],
    *,
    face: object = None,
    frame_shape: Optional[Sequence[int]] = None,
    activity: Optional[float] = None,
    speech_threshold: Optional[float] = None,
    prev_gray: Optional[np.ndarray] = None,
    face_detected: bool = True,
) -> FrameScore:
    """Score one mouth crop. Never raises and never rejects.

    Parameters mirror what the streaming builder already has per frame: the
    crop array, the ``FaceFrameResult`` (for pose / mouth box / occlusion) and
    the causal speech gate's current activity + threshold.
    """
    face_detected = bool(face_detected and face is not None)

    # Raw signals that do not depend on the face being present.
    gray = None
    mean = 0.0
    lap_var = 0.0
    std = 0.0
    ten = 0.0
    saturated = 0.0
    if crop is not None and crop.size:
        gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        mean = float(np.mean(gray))
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        std = float(np.std(gray))
        ten = _tenengrad(gray)
        saturated = float(np.mean(gray >= 250))

    # Face-derived raw signals.
    yaw = roll = 0.0
    occlusion_frac = 0.0
    mouth_h = 0.0
    if face is not None:
        yaw = float(getattr(face, "pose_yaw", 0.0))
        roll = float(getattr(face, "pose_roll", 0.0))
        occlusion_frac = float(getattr(face, "occlusion_score", 0.0)
                               or (1.0 if getattr(face, "occluded", False) else 0.0))
        box = getattr(face, "mouth_box", None)
        if box is not None:
            mouth_h = float(max(0, box[3] - box[1]))
        else:
            mouth_h = float(gray.shape[0]) if gray is not None else 0.0

    diff = None
    if gray is not None and prev_gray is not None and prev_gray.shape == gray.shape:
        diff = float(np.mean(np.abs(gray.astype(np.int16)
                                    - prev_gray.astype(np.int16))))

    components = {
        "blur": round(blur_score(lap_var), 1),
        "brightness": round(brightness_score(mean), 1),
        "pose": round(pose_score(yaw, roll), 1),
        "speech": round(speech_score(activity, speech_threshold), 1),
        "mouth_size": round(mouth_size_score(mouth_h), 1),
        "occlusion": round(occlusion_score(occlusion_frac), 1),
        "motion": round(motion_score(diff, ten), 1),
        "face": round(face_confidence_score(face_detected), 1),
    }
    overall = sum(components[k] * WEIGHTS[k] for k in COMPONENT_KEYS)
    if not face_detected:
        # A crop with no real face-mesh is never "good", whatever the pixels say.
        overall = min(overall, _FALLBACK_OVERALL_CAP)

    metrics = {
        "brightness": mean,
        "blur": lap_var,
        "contrast": std,
        "tenengrad": ten,
        "saturated_fraction": saturated,
        "pose_yaw": yaw,
        "pose_roll": roll,
        "occlusion": occlusion_frac,
        "mouth_h": mouth_h,
        "face_detected": 1.0 if face_detected else 0.0,
    }
    if diff is not None:
        metrics["motion_diff"] = diff

    return FrameScore(
        overall=round(overall, 1),
        components=components,
        metrics=metrics,
        face_detected=face_detected,
    )


__all__ = [
    "COMPONENT_KEYS",
    "WEIGHTS",
    "FrameScore",
    "score_frame",
]
