"""Largest-face detection, pose estimation and speaker tracking.

Extends the single-face pipeline (``app.mouth_detection``) with what an
industrial annotation system needs on a video:

- **Largest face** — the landmarker runs with ``num_faces > 1`` and the face
  with the biggest bounding box is selected, so a background face never wins.
- **Pose** — yaw / roll / pitch estimated from the face-mesh landmarks
  (eye-line angle, nose-to-cheek asymmetry, nose-to-eye/chin ratio).  These are
  geometric estimates, not a head-pose network; they are accurate enough to
  gate out heavily rotated frames.
- **Occlusion** — a face is flagged occluded when any mouth landmark is
  clipped by the frame edge (the classic "face drifting out of frame" case).
- **Speaker identity** — consecutive frames are joined into *tracklets* by
  box IoU + landmark-descriptor cosine similarity, then tracklets are merged
  globally by descriptor distance into a stable ``speaker_id``.  This is an
  estimate (the same caveat the dataset inspector already documents) but it is
  far better than nothing for session-level metadata and split hygiene.

The mouth crop itself is produced by :func:`crop_mouth_from_box` using the same
140x46 grayscale convention as ``app.mouth_detection.get_mouth_crop``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from mouth_detection import MOUTH_LANDMARKS, ensure_model
from training.utils import log

CROP_SIZE = (140, 46)  # (width, height), matches app.mouth_detection

# Face-mesh landmark indices used for pose / descriptors.
_LANDMARK_NOSE = 1
_LANDMARK_RIGHT_EYE_OUTER = 33
_LANDMARK_LEFT_EYE_OUTER = 263
_LANDMARK_RIGHT_CHEEK = 234
_LANDMARK_LEFT_CHEEK = 454
_LANDMARK_CHIN = 152
_LANDMARK_FOREHEAD = 10

# Tuning for the speaker tracker.
_TRACKLET_MIN_SCORE = 0.55   # combined (IoU + cos) match score to continue a tracklet
_TRACKLET_MERGE_COS = 0.92   # cosine to merge two tracklets into one speaker
_EMA_ALPHA = 0.3


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class FaceFrameResult:
    """Everything extracted from one video frame for the largest face."""

    frame_index: int
    mouth_box: Tuple[int, int, int, int]     # padded mouth box (left, top, right, bottom)
    face_box: Tuple[int, int, int, int]      # full-face bounding box
    pose_yaw: float = 0.0
    pose_roll: float = 0.0
    pose_pitch: float = 0.0
    occluded: bool = False
    occlusion_score: float = 0.0
    descriptor: Optional[np.ndarray] = None  # normalized landmark vector (936,)
    num_faces: int = 0
    mouth_landmarks: Optional[np.ndarray] = None  # normalized (N,2) mouth-ring points, 0..1

    @property
    def mouth_size(self) -> Tuple[int, int]:
        """(width, height) of the mouth region in source pixels."""
        left, top, right, bottom = self.mouth_box
        return (right - left, bottom - top)


# ---------------------------------------------------------------------------
# Landmarker (largest-face aware)
# ---------------------------------------------------------------------------

class LargestFaceLandmarker:
    """Cached FaceLandmarker configured to detect several faces."""

    def __init__(self, num_faces: int = 5) -> None:
        self._num_faces = max(1, int(num_faces))
        self._landmarker = None

    @property
    def landmarker(self):
        if self._landmarker is None:
            options = vision.FaceLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(ensure_model())),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=self._num_faces,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
        return self._landmarker

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None


# ---------------------------------------------------------------------------
# Pose estimation
# ---------------------------------------------------------------------------

def _estimate_pose(landmarks: np.ndarray) -> Tuple[float, float, float]:
    """Return ``(yaw_deg, roll_deg, pitch_deg)`` from face-mesh landmarks.

    ``landmarks`` is an ``(N, 2)`` array of ``(x, y)`` pixel coordinates.
    All three axes are zero for a camera-facing, upright face.
    """
    nose = landmarks[_LANDMARK_NOSE]
    reye = landmarks[_LANDMARK_RIGHT_EYE_OUTER]
    leye = landmarks[_LANDMARK_LEFT_EYE_OUTER]
    rcheek = landmarks[_LANDMARK_RIGHT_CHEEK]
    lcheek = landmarks[_LANDMARK_LEFT_CHEEK]
    chin = landmarks[_LANDMARK_CHIN]
    forehead = landmarks[_LANDMARK_FOREHEAD]

    # Roll: angle of the eye line vs horizontal.
    eye_vec = leye - reye
    roll = float(np.degrees(np.arctan2(eye_vec[1], eye_vec[0])))

    # Yaw: nose-to-cheek asymmetry. Frontal -> symmetric -> 0.
    d_left = float(np.linalg.norm(nose - lcheek))
    d_right = float(np.linalg.norm(nose - rcheek))
    denom = d_left + d_right
    yaw = ((d_left - d_right) / denom * 90.0) if denom > 1e-6 else 0.0

    # Pitch: nose position between the eye line and the chin.
    eye_mid = 0.5 * (reye + leye)
    d_top = float(np.linalg.norm(nose - eye_mid))
    d_bot = float(np.linalg.norm(eye_mid - chin))
    denom_p = d_top + d_bot
    pitch = ((d_top - d_bot) / denom_p * 90.0) if denom_p > 1e-6 else 0.0

    # Ignore the forehead var (kept for symmetry with the landmark set).
    _ = forehead
    return yaw, roll, pitch


def _face_descriptor(landmarks: np.ndarray) -> np.ndarray:
    """Normalized identity descriptor: landmarks relative to chin, scaled by eye span."""
    if landmarks.ndim != 2 or landmarks.shape[0] < 300:
        return np.zeros(0, dtype=np.float32)
    ref = landmarks[_LANDMARK_CHIN]
    eye_span = float(np.linalg.norm(
        landmarks[_LANDMARK_LEFT_EYE_OUTER] - landmarks[_LANDMARK_RIGHT_EYE_OUTER]))
    span = eye_span if eye_span > 1e-6 else 1.0
    normalized = (landmarks - ref) / span
    return normalized.reshape(-1).astype(np.float32)


# ---------------------------------------------------------------------------
# Per-frame extraction
# ---------------------------------------------------------------------------

def extract_face_frame(
    frame: np.ndarray,
    landmarker: Optional[vision.FaceLandmarker] = None,
    *,
    padding: int = 10,
    frame_index: int = 0,
    detector: Optional[LargestFaceLandmarker] = None,
) -> Optional[FaceFrameResult]:
    """Detect the largest face and return pose / occlusion / mouth box.

    Returns ``None`` when no face is visible in the frame.
    """
    landmarker = landmarker or (detector.landmarker if detector is not None else None)
    if landmarker is None:
        raise ValueError("extract_face_frame needs a landmarker or LargestFaceLandmarker.")

    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)
    if not result.face_landmarks:
        return None

    # Pick the largest face by bounding-box area.
    best_area = -1
    best_idx = -1
    best_face_box: Optional[Tuple[int, int, int, int]] = None
    for i, lm in enumerate(result.face_landmarks):
        pts = np.array([(p.x * width, p.y * height) for p in lm], dtype=np.float32)
        xs, ys = pts[:, 0], pts[:, 1]
        left, right = int(xs.min()), int(np.ceil(xs.max()))
        top, bottom = int(ys.min()), int(np.ceil(ys.max()))
        area = (right - left) * (bottom - top)
        if area > best_area:
            best_area = area
            best_idx = i
            best_face_box = (max(left, 0), max(top, 0), min(right, width), min(bottom, height))

    if best_idx < 0:
        return None

    lm = result.face_landmarks[best_idx]
    pts = np.array([(p.x * width, p.y * height) for p in lm], dtype=np.float32)
    yaw, roll, pitch = _estimate_pose(pts)

    # Occlusion: any mouth landmark clipped by the frame edge.
    margin = 0.03 * min(width, height)
    clipped = 0
    for idx in MOUTH_LANDMARKS:
        px, py = pts[idx]
        if px < margin or px > width - margin or py < margin or py > height - margin:
            clipped += 1
    occlusion_score = clipped / len(MOUTH_LANDMARKS) if MOUTH_LANDMARKS else 0.0

    # Padded mouth box (same convention as app.mouth_detection).
    mouth_pts = pts[list(MOUTH_LANDMARKS)]
    xs, ys = mouth_pts[:, 0], mouth_pts[:, 1]
    left = max(int(xs.min()) - padding, 0)
    right = min(int(np.ceil(xs.max())) + padding, width)
    top = max(int(ys.min()) - padding, 0)
    bottom = min(int(np.ceil(ys.max())) + padding, height)
    mouth_box = (left, top, right, bottom)

    # Normalized mouth-ring landmarks (0..1 in frame space).  Kept so the
    # temporal ingestion pipeline can cluster frames by *mouth shape* instead
    # of by pixel hash — the whole point of keyframe-style selection.
    mouth_landmarks = None
    if len(MOUTH_LANDMARKS):
        mouth_landmarks = np.asarray(
            pts[list(MOUTH_LANDMARKS)] / np.asarray([width, height], dtype=np.float32),
            dtype=np.float32,
        )

    return FaceFrameResult(
        frame_index=frame_index,
        mouth_box=mouth_box,
        face_box=best_face_box,
        pose_yaw=float(yaw),
        pose_roll=float(roll),
        pose_pitch=float(pitch),
        occluded=occlusion_score > 0.0,
        occlusion_score=float(occlusion_score),
        descriptor=_face_descriptor(pts),
        num_faces=len(result.face_landmarks),
        mouth_landmarks=mouth_landmarks,
    )


def crop_mouth_from_box(
    frame: np.ndarray,
    box: Sequence[int],
    size: Tuple[int, int] = CROP_SIZE,
) -> np.ndarray:
    """Crop the mouth box to a ``size`` grayscale array (INTER_AREA downscale)."""
    left, top, right, bottom = (int(v) for v in box)
    height, width = frame.shape[:2]
    left = max(left, 0)
    top = max(top, 0)
    right = min(right, width)
    bottom = min(bottom, height)
    if right <= left or bottom <= top:
        return np.zeros((size[1], size[0]), dtype=np.uint8)
    crop = frame[top:bottom, left:right]
    if crop.ndim == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if crop.shape[0] != size[1] or crop.shape[1] != size[0]:
        crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    return crop


# ---------------------------------------------------------------------------
# Speaker tracking
# ---------------------------------------------------------------------------

class _Tracklet:
    """One run of the same face across consecutive (or near) frames."""

    __slots__ = ("frames", "last_box", "mean_descriptor", "id")

    def __init__(self, frame_index: int, box: Sequence[int],
                 descriptor: np.ndarray, tracklet_id: int) -> None:
        self.frames: List[int] = [frame_index]
        self.last_box: Tuple[int, int, int, int] = tuple(int(v) for v in box)
        self.mean_descriptor: np.ndarray = descriptor.astype(np.float64)
        self.id: int = tracklet_id

    def extend(self, frame_index: int, box: Sequence[int],
               descriptor: np.ndarray) -> None:
        self.frames.append(frame_index)
        self.last_box = tuple(int(v) for v in box)
        self.mean_descriptor = ((1.0 - _EMA_ALPHA) * self.mean_descriptor
                                + _EMA_ALPHA * descriptor.astype(np.float64))


def _iou(a: Sequence[int], b: Sequence[int]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    area_a = max(0, (ax1 - ax0) * (ay1 - ay0))
    area_b = max(0, (bx1 - bx0) * (by1 - by0))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        return 0.0
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class SpeakerTracker:
    """Assign a stable ``speaker_id`` to every frame that shows a face.

    Frames are joined into tracklets by (box IoU + descriptor cosine); when a
    tracklet ends it stays eligible for re-joining on descriptor similarity, so
    the same person leaving and re-entering the frame keeps one id.  A final
    pass merges tracklets that describe the same face.  Frames with no face
    map to speaker id ``-1``.
    """

    def __init__(
        self,
        *,
        tracklet_min_score: float = _TRACKLET_MIN_SCORE,
        merge_cos: float = _TRACKLET_MERGE_COS,
    ) -> None:
        self._min_score = tracklet_min_score
        self._merge_cos = merge_cos
        self._tracklets: List[_Tracklet] = []
        self._frame_speaker: List[int] = []  # parallel to frame order
        self._n_faces_seen = 0

    # ------------------------------------------------------------------
    # Incremental update
    # ------------------------------------------------------------------

    def update(self, frame_index: int, result: Optional[FaceFrameResult]) -> int:
        """Record one frame; returns its speaker id (or -1 when no face)."""
        if result is None or result.descriptor is None or result.descriptor.size == 0:
            self._frame_speaker.append(-1)
            return -1
        self._n_faces_seen += 1

        best: Optional[_Tracklet] = None
        best_score = self._min_score
        for tracklet in self._tracklets:
            score = 0.5 * _iou(tracklet.last_box, result.mouth_box) \
                + 0.5 * _cosine(tracklet.mean_descriptor, result.descriptor)
            if score > best_score:
                best = tracklet
                best_score = score

        if best is None:
            tracklet = _Tracklet(frame_index, result.mouth_box,
                                 result.descriptor, len(self._tracklets))
            self._tracklets.append(tracklet)
            best = tracklet
        else:
            best.extend(frame_index, result.mouth_box, result.descriptor)

        # Provisional id (final id assigned in finalize()).
        self._frame_speaker.append(best.id)
        return best.id

    # ------------------------------------------------------------------
    # Finalisation / lookup
    # ------------------------------------------------------------------

    def finalize(self) -> None:
        """Merge tracklets that likely describe the same speaker and re-map ids."""
        # Greedy clustering by descriptor similarity, preserving order.
        representatives: List[int] = []  # tracklet ids chosen as cluster seeds
        tracklet_to_speaker: dict[int, int] = {}
        next_speaker = 0
        for tracklet in self._tracklets:
            merged = None
            for rep_id in representatives:
                rep = self._tracklets[rep_id]
                if _cosine(tracklet.mean_descriptor, rep.mean_descriptor) >= self._merge_cos:
                    merged = tracklet_to_speaker[rep_id]
                    break
            if merged is None:
                merged = next_speaker
                next_speaker += 1
                representatives.append(tracklet.id)
            tracklet_to_speaker[tracklet.id] = merged

        self._frame_speaker = [
            tracklet_to_speaker.get(tracklet_id, -1) for tracklet_id in self._frame_speaker
        ]
        log.info("SpeakerTracker: %d tracklet(s) -> %d speaker(s) across %d face frames.",
                 len(self._tracklets), next_speaker, self._n_faces_seen)

    def speaker_for_frame(self, frame_index: int) -> int:
        """Return the speaker id for a frame, or -1 when it had no face."""
        if 0 <= frame_index < len(self._frame_speaker):
            return int(self._frame_speaker[frame_index])
        return -1

    @property
    def n_speakers(self) -> int:
        distinct = {s for s in self._frame_speaker if s >= 0}
        return len(distinct)


__all__ = [
    "FaceFrameResult",
    "LargestFaceLandmarker",
    "SpeakerTracker",
    "crop_mouth_from_box",
    "extract_face_frame",
]
