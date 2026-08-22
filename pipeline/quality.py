"""Extended crop-quality assessment for the automatic dataset builder.

Composes the existing ``DatasetValidator`` gates (empty / dark / blur / no-face /
partial / duplicate) with the gates a production lip-reading dataset needs:

- **pose_rotation** — face yaw or roll beyond a threshold (head turned / tilted)
- **over_exposed** — blown-out highlights (fraction of saturated pixels)
- **occlusion** — mouth landmarks clipped by the frame edge (face leaving frame)
- **tiny_mouth** — mouth region too small in source pixels (face too far away)
- **motion_blur** — large inter-frame displacement with low edge sharpness

Every assessed crop also receives a 0-100 composite ``score`` with a
per-component breakdown, so the orchestrator can keep only the *highest quality*
samples (top-K per segment) rather than merely passing/failing a threshold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from dataset_validator import DatasetValidator, ValidationReport
from training.utils import log

# ─── New-gate thresholds (tunable) ───────────────────────────────────────────

MAX_YAW_DEG: float = 40.0            # reject |yaw| beyond this
MAX_ROLL_DEG: float = 30.0           # reject |roll| beyond this
MAX_SATURATED_FRACTION: float = 0.25  # fraction of pixels >= 250
MAX_MEAN_BRIGHTNESS: float = 240.0    # mean intensity considered blown out
MIN_MOUTH_W_PX: float = 28.0          # tiny-mouth gate (source px)
MIN_MOUTH_H_PX: float = 10.0
MOTION_DIFF_HIGH: float = 15.0        # mean abs diff (0-255 scale)
MOTION_TENENGRAD_LOW: float = 40.0    # Sobel sharpness below this + high diff

# Composite score soft-thresholds (below the hard reject thresholds).
_SOFT_YAW_DEG = 18.0
_SOFT_ROLL_DEG = 14.0
_POSE_PENALTY_PER_DEG = 2.0

# Component weights (sum = 1.0).
_WEIGHTS = {
    "blur": 0.20,
    "brightness": 0.15,
    "contrast": 0.10,
    "coverage": 0.20,
    "pose": 0.15,
    "exposure": 0.10,
    "motion": 0.10,
}

_REASON_POSE = "pose_rotation"
_REASON_OVEREXPOSED = "over_exposed"
_REASON_OCCLUSION = "occlusion"
_REASON_TINY_MOUTH = "tiny_mouth"
_REASON_MOTION_BLUR = "motion_blur"


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class Assessment:
    """Outcome of assessing one mouth crop."""

    accepted: bool
    reasons: List[str] = field(default_factory=list)
    score: float = 0.0
    components: Dict[str, float] = field(default_factory=dict)
    metrics: Dict[str, float] = field(default_factory=dict)
    base_report: Optional[ValidationReport] = None

    @property
    def first_reason(self) -> str:
        return self.reasons[0] if self.reasons else "accepted"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return min(max(float(value), low), high)


def _tenengrad(gray: np.ndarray) -> float:
    """Sobel-based edge energy (mean squared gradient magnitude)."""
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))


# ---------------------------------------------------------------------------
# Main assessment
# ---------------------------------------------------------------------------

def assess_crop(
    crop: np.ndarray,
    *,
    validator: DatasetValidator,
    used_fallback: bool = False,
    box: Optional[Sequence[int]] = None,
    frame_shape: Optional[Sequence[int]] = None,
    pose_yaw: float = 0.0,
    pose_roll: float = 0.0,
    occluded: bool = False,
    prev_gray: Optional[np.ndarray] = None,
    label: str = "",
) -> Assessment:
    """Assess one mouth crop: existing gates + new gates + composite score.

    Does not save or register anything — the orchestrator decides what to do
    with the result.
    """
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    metrics: Dict[str, float] = {}
    reasons: List[str] = []

    # 1. Existing gates (empty / dark / blur / no-face / partial / duplicate).
    base = validator.validate_single(
        crop,
        used_fallback=used_fallback,
        box=box,
        frame_shape=frame_shape,
        label=label,
    )
    metrics.update({k: v for k, v in base.metrics.items() if not k.startswith("_")})
    accepted = base.accepted
    reasons.extend(r.reason for r in base.rejections)

    # Raw signals used by the new gates and the composite score.
    mean = float(np.mean(gray))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    std = float(np.std(gray))
    saturated = float(np.mean(gray >= 250))
    coverage = 0.0
    mouth_w = float(gray.shape[1])
    mouth_h = float(gray.shape[0])
    if box is not None and frame_shape is not None:
        left, top, right, bottom = (int(v) for v in box)
        mouth_w = float(right - left)
        mouth_h = float(bottom - top)
        frame_area = float(frame_shape[0]) * float(frame_shape[1])
        coverage = (mouth_w * mouth_h) / max(frame_area, 1.0)
    if used_fallback:
        coverage = 0.0

    diff = None
    if prev_gray is not None and prev_gray.shape == gray.shape:
        diff = float(np.mean(np.abs(gray.astype(np.int16) - prev_gray.astype(np.int16))))
    tenengrad = _tenengrad(gray)

    metrics.update({
        "brightness": mean,
        "blur": lap_var,
        "contrast": std,
        "coverage": coverage,
        "saturated_fraction": saturated,
        "pose_yaw": pose_yaw,
        "pose_roll": pose_roll,
        "occlusion": 1.0 if occluded else 0.0,
        "mouth_w": mouth_w,
        "mouth_h": mouth_h,
        "tenengrad": tenengrad,
    })
    if diff is not None:
        metrics["motion_diff"] = diff

    # 2. New gates.
    if abs(pose_yaw) > MAX_YAW_DEG or abs(pose_roll) > MAX_ROLL_DEG:
        reasons.append(_REASON_POSE)
        accepted = False

    if saturated > MAX_SATURATED_FRACTION or mean > MAX_MEAN_BRIGHTNESS:
        reasons.append(_REASON_OVEREXPOSED)
        accepted = False

    if occluded:
        reasons.append(_REASON_OCCLUSION)
        accepted = False

    if box is not None and (
        mouth_w < MIN_MOUTH_W_PX or mouth_h < MIN_MOUTH_H_PX
    ):
        reasons.append(_REASON_TINY_MOUTH)
        accepted = False

    if diff is not None and diff > MOTION_DIFF_HIGH and tenengrad < MOTION_TENENGRAD_LOW:
        reasons.append(_REASON_MOTION_BLUR)
        accepted = False

    # 3. Composite 0-100 score.
    blur_score = _clamp(lap_var * 0.6)
    brightness_score = _clamp(100.0 - abs(mean - 128.0) * (100.0 / 90.0))
    contrast_score = _clamp(std * (100.0 / 60.0))
    if used_fallback:
        coverage_score = 0.0
    else:
        coverage_score = _clamp(100.0 * (1.0 - abs(coverage - 0.08) * 5.0))
    pose_penalty = (
        max(0.0, abs(pose_yaw) - _SOFT_YAW_DEG)
        + max(0.0, abs(pose_roll) - _SOFT_ROLL_DEG)
    ) * _POSE_PENALTY_PER_DEG
    pose_score = _clamp(100.0 - pose_penalty)
    exposure_score = _clamp(100.0 - saturated * 300.0 - max(0.0, mean - 200.0) * 0.8)
    motion_score = 100.0 if diff is None else _clamp(100.0 - diff * 2.5)

    components = {
        "blur": round(blur_score, 1),
        "brightness": round(brightness_score, 1),
        "contrast": round(contrast_score, 1),
        "coverage": round(coverage_score, 1),
        "pose": round(pose_score, 1),
        "exposure": round(exposure_score, 1),
        "motion": round(motion_score, 1),
    }
    score = sum(components[k] * _WEIGHTS[k] for k in _WEIGHTS)
    if used_fallback:
        # A missing face is disqualifying: cap so a high blur/contrast can't
        # make a non-face crop look "good".
        score = min(score, 60.0)

    return Assessment(
        accepted=accepted,
        reasons=reasons,
        score=round(score, 1),
        components=components,
        metrics=metrics,
        base_report=base,
    )


# ---------------------------------------------------------------------------
# Cheap early-skip prefilter
# ---------------------------------------------------------------------------
# Conservative thresholds — only *clear-cut* failures are rejected here, so a
# good frame can never be dropped by the prefilter.  Everything it accepts
# still goes through the full ``assess_crop`` (the authoritative gate).

_PREFILTER_LAPLACE_LOW = 12.0      # validator rejects < 30.0 -> keep a 2.5x margin
_PREFILTER_DARK_LOW = 15.0         # validator rejects < 25.0 -> keep a 1.7x margin


def free_face_checks(
    *,
    box: Optional[Sequence[int]] = None,
    frame_shape: Optional[Sequence[int]] = None,
    pose_yaw: float = 0.0,
    pose_roll: float = 0.0,
    occluded: bool = False,
) -> Optional[str]:
    """Cheapest prefilter — no image processing at all.

    Rejects pose / occlusion / tiny-mouth straight from the face-mesh metadata
    (all already computed), so it can run on *every* frame in the reader loop
    without touching the crop pixels.
    """
    if abs(pose_yaw) > MAX_YAW_DEG or abs(pose_roll) > MAX_ROLL_DEG:
        return _REASON_POSE
    if occluded:
        return _REASON_OCCLUSION
    if box is not None and frame_shape is not None:
        left, top, right, bottom = (int(v) for v in box)
        if (right - left) < MIN_MOUTH_W_PX or (bottom - top) < MIN_MOUTH_H_PX:
            return _REASON_TINY_MOUTH
    return None


def prefilter_image(
    crop: np.ndarray,
    *,
    prev_gray: Optional[np.ndarray] = None,
) -> Optional[str]:
    """Pixel-based early-skip (brightness / dark / blur / motion-blur).

    Runs on *sampled* frames only, just before the authoritative
    ``assess_crop``.  Conservative thresholds — a good frame is never dropped
    here, it only saves the expensive pHash / registry / report path.
    """
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if gray.shape[1] > 100 or gray.shape[0] > 46:
        small = cv2.resize(gray, (70, 23), interpolation=cv2.INTER_AREA)
    else:
        small = gray

    mean = float(np.mean(small))
    if mean > MAX_MEAN_BRIGHTNESS or float(np.mean(small >= 250)) > MAX_SATURATED_FRACTION:
        return _REASON_OVEREXPOSED
    if mean < _PREFILTER_DARK_LOW:
        return "dark_frame"

    lap = float(cv2.Laplacian(small, cv2.CV_64F).var())
    if lap < _PREFILTER_LAPLACE_LOW:
        return "blurry"

    if prev_gray is not None and prev_gray.shape == gray.shape:
        diff = float(np.mean(np.abs(gray.astype(np.int16) - prev_gray.astype(np.int16))))
        if diff > MOTION_DIFF_HIGH and _tenengrad(gray) < MOTION_TENENGRAD_LOW:
            return _REASON_MOTION_BLUR
    return None


__all__ = [
    "Assessment",
    "MAX_ROLL_DEG",
    "MAX_SATURATED_FRACTION",
    "MAX_YAW_DEG",
    "MIN_MOUTH_H_PX",
    "MIN_MOUTH_W_PX",
    "MOTION_DIFF_HIGH",
    "MOTION_TENENGRAD_LOW",
    "assess_crop",
    "free_face_checks",
    "prefilter_image",
]
