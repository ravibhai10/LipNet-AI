"""Temporal (whole-video) dataset extraction — the v3 ingestion algorithm.

The v1/v2 pipelines scored and rejected frames **one-by-one**.  A single weak
signal (mouth coverage < 0.012, a slightly blurry crop, a near-duplicate pixel
hash) hard-rejected an otherwise perfect frame, so a real recording routinely
produced 0-2 images out of 100+ speaking frames.

This module replaces that with a **temporal video-analysis pipeline** that
mirrors video summarization / keyframe extraction:

    Video
      -> read the ENTIRE video first
      -> detect a valid face in every frame
      -> track the same speaker across the whole video
      -> extract the mouth crop + mouth-ring landmarks for every frame
      -> compute mouth-motion energy and speaking segments
      -> group consecutive *similar mouth shapes* into clusters
      -> score every frame (blur/brightness/contrast/face/mouth-visibility/
         pose/occlusion/motion-sharpness) — quality gates reduce the score,
         they never reject
      -> pick the best representative frame per cluster
      -> keep temporal diversity (one rep per distinct mouth shape, evenly
         spaced across time; never 20 identical frames)
      -> write the representative crops to the dataset

**Hard reject list (the ONLY things that discard a frame):**

- ``no_face``          — no face landmarks at all
- ``no_mouth``         — invalid/empty mouth box or crop
- ``corrupted``        — unreadable / zero-size crop
- ``extreme_blur``     — Laplacian variance < EXTREME_BLUR_LAPLACE
- ``black_frame``      — mean intensity < BLACK_MEAN
- ``low_confidence``   — face-mesh fell back (legacy box)

Everything else stays eligible.  ``partial_visibility``, ``blurry``,
``duplicate``, ``dark_frame`` etc. are *components of the score*, not gates.

Every run prints a plain-text debug summary (total / face / speaking frames,
clusters, kept / rejected with per-reason counts, top-20 selected and top-20
rejected with full component scores) so you can see exactly why any frame did
or did not make the dataset.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from training.utils import log

from pipeline.face_tracking import (
    FaceFrameResult,
    SpeakerTracker,
    crop_mouth_from_box,
    extract_face_frame,
)
from pipeline.cache import get_landmarker
from pipeline.speech_segments import SpeechSegmentDetector

# ---------------------------------------------------------------------------
# Tuning constants (all "reduce score" except the six hard rejects below)
# ---------------------------------------------------------------------------

MAX_FRAMES_DEFAULT = 6000            # safety cap on decoded frames per video
CROP_W, CROP_H = 140, 46             # mouth crop convention (matches the rest)

# --- hard reject thresholds (only these discard a frame) ---
EXTREME_BLUR_LAPLACE = 5.0           # truly unusable, not "a bit soft"
BLACK_MEAN = 5.0                     # completely black, not "dim"
_LAPLACE_SOFT = 12.0                 # below this the *blur score* drops hard

# --- clustering ---
CLUSTER_TOL_K = 1.6                  # cluster tolerance = K * median adjacent
                                     # mouth-shape distance (noise floor).  Tight
                                     # enough that a distinct mouth position
                                     # becomes its own cluster (temporal
                                     # diversity), loose enough that ~25 fps
                                     # duplicates merge into one cluster.
_CLUSTER_TOL_MIN = 0.04              # absolute floor on the tolerance
_DEDUP_TOL = 0.05                    # two representatives closer than this share
                                     # a mouth shape -> keep only the better one
                                     # ("never keep 20 identical frames")

# --- scoring weights (sum = 1.0) ---
_WEIGHTS = {
    "blur": 0.18,
    "brightness": 0.08,
    "contrast": 0.10,
    "face": 0.12,
    "mouth_visibility": 0.16,
    "pose": 0.12,
    "occlusion": 0.08,
    "motion": 0.16,
}
_COMPONENT_KEYS = tuple(_WEIGHTS.keys())

_OPTIMAL_MEAN = 128.0
_BRIGHTNESS_SPAN = 90.0
_FREE_YAW_DEG = 10.0
_FREE_ROLL_DEG = 8.0
_POSE_PENALTY_PER_DEG = 2.0
_MOUTH_H_REF = 26.0                  # ~ this many px of mouth height = full mark
_MOTION_PENALTY_PER_DIFF = 2.5
_MOTION_DIFF_HIGH = 15.0
_TENENGRAD_LOW = 40.0
_MOTION_SHARP_PENALTY = 20.0

# The six hard-reject reasons (everything else only lowers the score).
HARD_REJECT_REASONS = (
    "no_face", "no_mouth", "corrupted",
    "extreme_blur", "black_frame", "low_confidence",
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class FrameRec:
    """Everything the temporal pipeline keeps about one decoded frame."""

    frame_index: int
    crop: Optional[np.ndarray]            # (46, 140) uint8 grayscale mouth crop
    face: Optional[FaceFrameResult]
    face_verified: bool = False           # True when a live recorder already
                                          # verified the mouth (crops-only mode)
    speaker_id: int = -1
    activity: float = 0.0
    timestamp_s: float = 0.0
    cluster_id: int = -1                  # assigned during clustering
    score: float = 0.0
    components: Dict[str, float] = field(default_factory=dict)
    metrics: Dict[str, float] = field(default_factory=dict)
    hard_reason: Optional[str] = None     # one of HARD_REJECT_REASONS
    disposition: str = ""                 # rejected/speaking frames reason


@dataclass
class Cluster:
    """One group of temporally-consecutive, near-identical mouth shapes."""

    id: int
    frames: List[FrameRec]
    start_frame: int
    end_frame: int
    mean_desc: np.ndarray
    representative: Optional[FrameRec] = None


@dataclass
class IngestionStats:
    """Plain-text debug counters for one video."""

    total_frames: int = 0
    face_frames: int = 0
    speaking_frames: int = 0
    segments_found: int = 0
    clusters_found: int = 0
    frames_kept: int = 0
    frames_rejected: int = 0
    reason_counts: Counter = field(default_factory=Counter)
    selected: List[FrameRec] = field(default_factory=list)
    rejected: List[FrameRec] = field(default_factory=list)

    @property
    def kept_ratio(self) -> float:
        return (self.frames_kept / self.speaking_frames) if self.speaking_frames else 0.0


# ---------------------------------------------------------------------------
# Shape descriptor: mouth-ring landmarks, centered + scale-normalized
# ---------------------------------------------------------------------------

def shape_descriptor(face: FaceFrameResult) -> Optional[np.ndarray]:
    """Return a translation/scale-invariant embedding of the mouth shape.

    Uses the normalized mouth-ring landmarks (already stored on the face
    result).  Centering by the ring centroid and dividing by the ring width
    makes the descriptor insensitive to head position and face distance while
    preserving the actual *shape* (open/closed, wide/narrow, lip curvature).
    """
    lm = getattr(face, "mouth_landmarks", None)
    if lm is None or lm.shape[0] < 3:
        return None
    xs = lm[:, 0]
    ys = lm[:, 1]
    cx, cy = float(xs.mean()), float(ys.mean())
    scale = float(xs.max() - xs.min())
    if scale < 1e-4:
        return None
    geom = np.concatenate([(xs - cx) / scale, (ys - cy) / scale])
    return geom.astype(np.float32)


def appearance_descriptor(crop: np.ndarray) -> Optional[np.ndarray]:
    """Low-dim z-scored appearance embedding of a mouth crop.

    Used for shape clustering when the frame has no face landmarks (the
    crops-only / live-word-recording path).  The crop is already position and
    size normalised, so a downscaled z-scored patch is a reasonable stand-in
    for the landmark shape descriptor.
    """
    if crop is None or crop.size == 0:
        return None
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (20, 7), interpolation=cv2.INTER_AREA)
    v = small.astype(np.float32)
    v = (v - v.mean()) / (v.std() + 1e-6)
    return v.ravel().astype(np.float32)


def _frame_descriptor(rec: FrameRec) -> Optional[np.ndarray]:
    """Best available mouth-shape descriptor for a frame."""
    if rec.face is not None:
        d = shape_descriptor(rec.face)
        if d is not None:
            return d
    return appearance_descriptor(rec.crop)


def _desc_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


# ---------------------------------------------------------------------------
# Scoring: every frame gets a 0-100 Overall.  Gates only subtract.
# ---------------------------------------------------------------------------

def _clamp(v: float, low: float = 0.0, high: float = 100.0) -> float:
    return float(min(max(v, low), high))


def _tenengrad(gray: np.ndarray) -> float:
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))


def hard_reject_for(rec: FrameRec) -> Optional[str]:
    """Return the hard-reject reason for a frame, or None if it stays eligible.

    This is the ONLY function in the pipeline allowed to discard a frame.
    Everything else the old validator called a "gate" (partial visibility,
    blur, duplicate, dark) is deliberately *not* here.
    """
    if rec.face is None and not rec.face_verified:
        return "no_face"
    if rec.crop is None or rec.crop.size == 0:
        return "corrupted"
    if rec.face is not None:
        box = rec.face.mouth_box
        if box is None or box[2] <= box[0] or box[3] <= box[1]:
            return "no_mouth"
        if getattr(rec.face, "occluded", False) and rec.crop.mean() < BLACK_MEAN + 5:
            # Face is leaving the frame AND the crop is garbage -> unusable.
            return "no_mouth"
        # Low-confidence face: landmarker fell back to a legacy box (no real
        # mesh) while reporting a maximal occlusion score.
        if (getattr(rec.face, "occlusion_score", 0.0) >= 1.0
                and getattr(rec.face, "mouth_landmarks", None) is None):
            return "low_confidence"

    gray = rec.crop if rec.crop.ndim == 2 else cv2.cvtColor(rec.crop, cv2.COLOR_BGR2GRAY)
    mean = float(np.mean(gray))
    if mean < BLACK_MEAN:
        return "black_frame"
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if lap_var < EXTREME_BLUR_LAPLACE:
        return "extreme_blur"
    return None


def score_frame(rec: FrameRec, prev_crop: Optional[np.ndarray]) -> FrameRec:
    """Score one frame.  Never raises; fills rec.score/components/metrics."""
    crop = rec.crop
    face = rec.face
    if crop is None or crop.size == 0:
        rec.score = 0.0
        rec.components = {k: 0.0 for k in _COMPONENT_KEYS}
        rec.metrics = {}
        return rec
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    mean = float(np.mean(gray))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    std = float(np.std(gray))
    ten = _tenengrad(gray)

    face_present = face is not None or rec.face_verified
    yaw = float(getattr(face, "pose_yaw", 0.0)) if face else 0.0
    roll = float(getattr(face, "pose_roll", 0.0)) if face else 0.0
    occ_frac = float(getattr(face, "occlusion_score", 0.0)) if face else 0.0

    # --- components (0-100) ---
    blur = _clamp(lap_var)                                  # lap 40 -> 40
    if lap_var < _LAPLACE_SOFT:
        blur = _clamp(blur * 0.4)                           # soft focus drops hard
    brightness = _clamp(100.0 - abs(mean - _OPTIMAL_MEAN) * (100.0 / _BRIGHTNESS_SPAN))
    contrast = _clamp(std * (100.0 / 60.0))
    face_conf = 100.0 if face_present else 30.0
    mouth_vis = _clamp((1.0 - occ_frac) * 100.0)
    box = face.mouth_box if face else None
    if box is not None and (box[3] - box[1]) > 0:
        mouth_vis = _clamp(0.6 * mouth_vis + 0.4 * _clamp((box[3] - box[1]) / _MOUTH_H_REF * 100.0))
    pose_penalty = (max(0.0, abs(yaw) - _FREE_YAW_DEG)
                    + max(0.0, abs(roll) - _FREE_ROLL_DEG)) * _POSE_PENALTY_PER_DEG
    pose = _clamp(100.0 - pose_penalty)
    occlusion = _clamp((1.0 - occ_frac) * 100.0)

    diff = None
    if prev_crop is not None and prev_crop.shape == gray.shape:
        diff = float(np.mean(np.abs(gray.astype(np.int16) - prev_crop.astype(np.int16))))
    motion = 100.0 if diff is None else _clamp(100.0 - diff * _MOTION_PENALTY_PER_DIFF)
    if diff is not None and diff > _MOTION_DIFF_HIGH and ten < _TENENGRAD_LOW:
        motion = _clamp(motion - _MOTION_SHARP_PENALTY)

    components = {
        "blur": round(blur, 1),
        "brightness": round(brightness, 1),
        "contrast": round(contrast, 1),
        "face": round(face_conf, 1),
        "mouth_visibility": round(mouth_vis, 1),
        "pose": round(pose, 1),
        "occlusion": round(occlusion, 1),
        "motion": round(motion, 1),
    }
    overall = sum(components[k] * _WEIGHTS[k] for k in _COMPONENT_KEYS)

    rec.score = round(overall, 1)
    rec.components = components
    rec.metrics = {
        "brightness": mean, "blur": lap_var, "contrast": std, "tenengrad": ten,
        "pose_yaw": yaw, "pose_roll": roll, "occlusion": occ_frac,
        "mouth_h": (box[3] - box[1]) if box else 0.0,
        "activity": rec.activity,
    }
    if diff is not None:
        rec.metrics["motion_diff"] = diff
    return rec


# ---------------------------------------------------------------------------
# Stage 1-4: read the whole video, detect + track faces, crop mouths
# ---------------------------------------------------------------------------

def read_video(
    video_path: Path,
    *,
    num_faces: int = 1,
    max_frames: int = MAX_FRAMES_DEFAULT,
) -> Tuple[List[FrameRec], float]:
    """Decode every frame, detect the largest face, track the speaker, crop."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 15.0
    landmarker = get_landmarker(num_faces).landmarker
    tracker = SpeakerTracker()
    frames: List[FrameRec] = []

    idx = 0
    while idx < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        face = extract_face_frame(frame, landmarker=landmarker, frame_index=idx)
        speaker = tracker.update(idx, face)
        crop = None
        if face is not None:
            crop = crop_mouth_from_box(frame, face.mouth_box)
        frames.append(FrameRec(
            frame_index=idx,
            crop=crop,
            face=face,
            speaker_id=speaker,
            timestamp_s=idx / fps,
        ))
        idx += 1
    cap.release()
    tracker.finalize()
    for rec in frames:
        rec.speaker_id = tracker.speaker_for_frame(rec.frame_index)
    if idx >= max_frames:
        log.warning("Reached max_frames=%d while reading %s; truncating.",
                    max_frames, video_path.name)
    return frames, fps


# ---------------------------------------------------------------------------
# Stage 5: mouth-motion energy + speaking segments
# ---------------------------------------------------------------------------

def detect_speaking_segments(
    frames: List[FrameRec], fps: float,
) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    """Return (segments, activity_signal).  Segments are inclusive (s,e) pairs.

    The speech threshold is **robust to bursty motion**: it uses the
    inter-quartile range of the smoothed mouth-motion signal rather than
    ``mean + k*std`` (which the bursty signal inflates and lets it reject real,
    softer speech — the exact failure that excluded frames 310-345 in the
    original recording).  Two safety nets then make the gate *inclusive*:

    - the threshold is floored at ``min_activity`` so true silence (activity
      near 0) is the only thing ever cut;
    - if the detector ends up with suspiciously little speech (< ~30% of the
      face frames), it is treated as a failed gate and **every face frame is
      kept**.  A speech-gate miss can therefore never zero out a video.
    """
    crops = [rec.crop for rec in frames]
    detector = SpeechSegmentDetector(fps=fps)
    activity = detector.activity_signal(crops)
    signal = detector._smooth(activity)  # noqa: SLF001  (reuse the smoothing)

    # Robust threshold: Q1 + 0.5 * IQR, floored at min_activity.
    q1, q3 = np.percentile(signal, 25), np.percentile(signal, 75)
    threshold = max(float(detector.min_activity), q1 + 0.5 * (q3 - q1))

    active = signal > threshold
    gap = max(2, round(fps * 0.4))
    segments = _merge_runs(active, gap, len(signal))

    face_idx = [i for i, r in enumerate(frames)
                if r.face is not None or (r.face_verified and r.crop is not None)]
    speaking = sum(e - s + 1 for s, e in segments)
    if face_idx and speaking < max(12, 0.30 * len(face_idx)):
        log.warning("Speech detection kept only %d/%d face frames "
                    "(threshold=%.2f); treating the gate as failed and keeping "
                    "all face frames.", speaking, len(face_idx), threshold)
        segments = [(min(face_idx), max(face_idx))]
    return segments, activity


def _merge_runs(active: np.ndarray, gap: int, n: int) -> List[Tuple[int, int]]:
    """Inclusive (start, end) runs of True, with runs closer than ``gap`` merged.

    Vectorised as a distance transform (O(n)) instead of the old
    ``idx[idx <= i]`` / ``idx[idx >= i]`` scan per frame (O(n * #True)).
    """
    if n == 0 or not np.any(active):
        return []
    idx = np.flatnonzero(active)
    pos = np.arange(n)
    prev_true = np.searchsorted(idx, pos, side="right") - 1   # index of prev True
    next_true = np.searchsorted(idx, pos, side="left")        # index of next True
    d_left = np.where(prev_true >= 0, pos - idx[np.clip(prev_true, 0, None)], n + 1)
    d_right = np.where(next_true < len(idx), idx[np.clip(next_true, 0, len(idx) - 1)] - pos, n + 1)
    dist = np.minimum(d_left, d_right)
    expanded = active | (dist <= gap)

    runs: List[Tuple[int, int]] = []
    start: Optional[int] = None
    for i in range(n):
        if expanded[i]:
            if start is None:
                start = i
        elif start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, n - 1))
    return runs


# ---------------------------------------------------------------------------
# Stage 6: cluster consecutive similar mouth shapes (keyframe summarization)
# ---------------------------------------------------------------------------

def cluster_frames(frames: List[FrameRec], segment: Tuple[int, int]) -> List[Cluster]:
    """Group temporally-consecutive similar mouth shapes into clusters.

    Walks the segment in order and extends the current cluster while the next
    frame's mouth-shape descriptor stays within ``tolerance`` of the running
    mean.  When the shape changes enough, a new cluster begins.  Adjacent
    clusters whose means end up within tolerance are merged.  This gives one
    cluster per *distinct mouth position* and merges every identical frame into
    the same cluster — the temporal-diversity guarantee.
    """
    start, end = segment
    idxs = [i for i in range(start, end + 1)
            if frames[i].crop is not None
            and (frames[i].face is not None or frames[i].face_verified)
            and _frame_descriptor(frames[i]) is not None]
    if not idxs:
        return []

    descs = {i: _frame_descriptor(frames[i]) for i in idxs}

    # Noise floor: median distance between consecutive frames.
    adjacent = [_desc_distance(descs[idxs[k]], descs[idxs[k + 1]])
                for k in range(len(idxs) - 1)]
    floor = float(np.median(adjacent)) if adjacent else 0.0
    tolerance = max(_CLUSTER_TOL_MIN, floor * CLUSTER_TOL_K)
    log.info("Cluster tolerance = %.4f (median adjacent shape dist %.4f)",
             tolerance, floor)

    clusters: List[List[int]] = []
    cur: List[int] = []
    cur_sum: Optional[np.ndarray] = None
    for i in idxs:
        d = descs[i]
        if not cur:
            cur = [i]
            cur_sum = d.astype(np.float64)
            continue
        mean = cur_sum / len(cur)
        if _desc_distance(d, mean) <= tolerance:
            cur.append(i)
            cur_sum = cur_sum + d.astype(np.float64)
        else:
            clusters.append(cur)
            cur = [i]
            cur_sum = d.astype(np.float64)
    if cur:
        clusters.append(cur)

    # Merge adjacent clusters with near-identical means.
    merged: List[List[int]] = []
    for cl in clusters:
        mean = np.mean([descs[i] for i in cl], axis=0)
        if merged:
            prev_mean = np.mean([descs[i] for i in merged[-1]], axis=0)
            if _desc_distance(mean, prev_mean) <= tolerance:
                merged[-1].extend(cl)
                continue
        merged.append(cl)

    out: List[Cluster] = []
    for cid, cl in enumerate(merged):
        mean = np.mean([descs[i] for i in cl], axis=0)
        cl_frames = [frames[i] for i in cl]
        out.append(Cluster(
            id=cid,
            frames=cl_frames,
            start_frame=cl[0],
            end_frame=cl[-1],
            mean_desc=mean.astype(np.float32),
        ))
    return out


# ---------------------------------------------------------------------------
# Stage 7-8: score every frame, pick one representative per cluster
# ---------------------------------------------------------------------------

def _representative_for(cluster: Cluster) -> Optional[FrameRec]:
    """Best frame in the cluster: highest Overall, tie-broken by typicality.

    Quality gates have already *reduced* scores, so the best-scoring frame is
    simply the least-penalised one.  Among near-tied frames the one closest to
    the cluster mean (the most "typical" mouth shape) wins, so the dataset
    image represents the whole cluster rather than a blink of the mouth.
    """
    best: Optional[FrameRec] = None
    for rec in cluster.frames:
        if rec.hard_reason is not None:
            continue                      # only the six hard rejects opt out
        if best is None or rec.score > best.score:
            best = rec
    if best is None:
        return None
    # Tie-break: among frames within 3 points of the best, prefer cluster-typical.
    best_score = best.score
    mean = cluster.mean_desc
    best_dist = float("inf")
    winner = best
    for rec in cluster.frames:
        if rec.hard_reason is not None:
            continue
        if rec.score >= best_score - 3.0:
            desc = _frame_descriptor(rec)
            d = _desc_distance(desc, mean) if desc is not None else float("inf")
            if d < best_dist:
                best_dist = d
                winner = rec
    return winner


def _dedup_shape(reps: List[FrameRec]) -> List[FrameRec]:
    """Drop representatives that duplicate a *kept* mouth shape.

    A cluster is one mouth shape, but a sustained mouth position can split
    across two adjacent clusters, so two representatives can still be the same
    shape.  This pass guarantees "never keep identical frames": reps are
    considered best-first and any rep whose shape descriptor matches an already
    kept rep within ``_DEDUP_TOL`` is dropped (its cluster's *other* shapes
    are untouched).  Returns representatives in temporal order.
    """
    best_first = sorted(reps, key=lambda r: r.score, reverse=True)
    kept: List[FrameRec] = []
    for rep in best_first:
        desc = _frame_descriptor(rep)
        if desc is None:
            kept.append(rep)
            continue
        dup = False
        for k in kept:
            kdesc = _frame_descriptor(k)
            if kdesc is not None and _desc_distance(desc, kdesc) <= _DEDUP_TOL:
                dup = True
                break
        if dup:
            rep.disposition = "duplicate_shape"
            continue
        kept.append(rep)
    return sorted(kept, key=lambda r: r.frame_index)


def _temporal_subset(reps: List[FrameRec], cap: int) -> List[FrameRec]:
    """Keep <= cap representatives spread evenly across time, best-per-bin.

    Preserves temporal diversity: when a long recording yields more distinct
    mouth-shape clusters than the per-video cap, the time axis is cut into
    ``cap`` bins and the highest-scoring representative in each bin survives.
    """
    if len(reps) <= cap:
        return reps
    reps = sorted(reps, key=lambda r: r.frame_index)
    chosen: List[FrameRec] = []
    n = len(reps)
    for b in range(cap):
        lo = int(b * n / cap)
        hi = max(lo + 1, int((b + 1) * n / cap))
        bin_frames = reps[lo:hi]
        best = max(bin_frames, key=lambda r: r.score)
        chosen.append(best)
    return sorted(chosen, key=lambda r: r.frame_index)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def ingest_video(
    video_path: Path,
    *,
    label: str = "unknown",
    out_dir: Optional[Path] = None,
    max_frames: int = MAX_FRAMES_DEFAULT,
    max_per_video: int = 60,
    num_faces: int = 1,
    speech_gate: bool = True,
    write_images: bool = True,
    preserve_sequence: bool = True,
) -> IngestionStats:
    """Run the full temporal extraction on one video and (optionally) save.

    Returns ``IngestionStats`` carrying every debug counter plus the selected /
    rejected frame records (with full component scores) for inspection.
    """
    frames, fps = read_video(video_path, num_faces=num_faces, max_frames=max_frames)
    if not frames:
        stats = IngestionStats()
        stats.reason_counts["corrupted"] = 1
        return stats
    return _select_and_write(
        frames, fps,
        label=label, out_dir=out_dir,
        max_per_video=max_per_video,
        speech_gate=speech_gate,
        write_images=write_images,
        source_name=video_path.name,
        preserve_sequence=preserve_sequence,
    )


def ingest_crops(
    crops: Sequence[Optional[np.ndarray]],
    *,
    label: str = "unknown",
    fps: float = 25.0,
    out_dir: Optional[Path] = None,
    max_per_video: int = 60,
    speech_gate: bool = False,
    write_images: bool = True,
    frame_indices: Optional[Sequence[int]] = None,
    preserve_sequence: bool = True,
) -> IngestionStats:
    """Temporal extraction over a *live* webcam burst of mouth crops.

    This is the entry point for the on-device word-recording path, where each
    crop was already verified by the live face detector (so there is no per-frame
    face metadata to carry).

    With ``preserve_sequence=True`` (the default) the whole burst is kept as a
    COMPLETE temporal sequence in original frame order.  No clustering, no shape
    dedup, no keyframe collapse — consecutive mouth shapes are exactly what an
    LSTM needs.  Only the six hard rejects may drop a frame.  The speech gate is
    off by default because a word burst is the word itself.
    """
    n = len(crops)
    frames = [
        FrameRec(
            frame_index=frame_indices[i] if frame_indices else i,
            crop=crops[i],
            face=None,
            face_verified=crops[i] is not None,
        )
        for i in range(n)
    ]
    if not frames:
        return IngestionStats()
    return _select_and_write(
        frames, fps,
        label=label, out_dir=out_dir,
        max_per_video=max_per_video,
        speech_gate=speech_gate,
        write_images=write_images,
        source_name="live-word-recording",
        preserve_sequence=preserve_sequence,
    )


def _select_and_write(
    frames: List[FrameRec],
    fps: float,
    *,
    label: str,
    out_dir: Optional[Path],
    max_per_video: int,
    speech_gate: bool,
    write_images: bool,
    source_name: str,
    preserve_sequence: bool = True,
) -> IngestionStats:
    """Shared selection core.

    With ``preserve_sequence=True`` (default) every frame that survives the six
    hard rejects is kept in ORIGINAL temporal order — no clustering, no shape
    dedup, no keyframe collapse.  Consecutive mouth shapes are exactly the
    trajectory a Conv3D/BiLSTM needs, so temporal continuity is never destroyed.

    With ``preserve_sequence=False`` the legacy keyframe-summarization path
    runs (segment -> cluster -> one representative per cluster -> temporal
    diversity cap -> shape dedup).
    """
    stats = IngestionStats(total_frames=len(frames))
    stats.face_frames = sum(1 for r in frames
                            if r.face is not None or r.face_verified)
    stats.reason_counts["total_frames"] = len(frames)

    if stats.face_frames == 0:
        stats.reason_counts["no_face"] = len(frames)
        stats.frames_rejected = len(frames)
        log.error("No face found in %s across %d frames.", source_name, len(frames))
        return stats

    # --- speech segments + activity ---
    segments, activity = detect_speaking_segments(frames, fps)
    stats.segments_found = len(segments)
    for rec, act in zip(frames, activity):
        rec.activity = float(act)

    speaking_mask = np.zeros(len(frames), dtype=bool)
    for s, e in segments:
        speaking_mask[s:e + 1] = True
    face_mask = np.array([r.face is not None or r.face_verified for r in frames])
    stats.speaking_frames = int((speaking_mask & face_mask).sum())

    # --- score every frame; assign hard-reject dispositions ---
    prev_crop: Optional[np.ndarray] = None
    for rec in frames:
        rec.hard_reason = hard_reject_for(rec)
        if rec.hard_reason is not None:
            rec.disposition = rec.hard_reason
            stats.reason_counts[rec.hard_reason] += 1
        score_frame(rec, prev_crop)
        prev_crop = rec.crop if rec.crop is not None else prev_crop

    if preserve_sequence:
        # =============================================================
        # SEQUENCE-PRESERVING MODE
        # =============================================================
        # Keep EVERY frame that passes the six hard rejects, in original
        # frame order.  No clustering, no dedup, no cap — the recording is
        # the word, and the word is a full temporal sequence.
        sel_mask = speaking_mask if speech_gate else np.ones(len(frames), dtype=bool)
        selected: List[FrameRec] = [
            rec for i, rec in enumerate(frames)
            if rec.hard_reason is None and sel_mask[i]
        ]
        for i, rec in enumerate(frames):
            if rec.hard_reason is not None:
                continue
            if not sel_mask[i]:
                rec.disposition = "not_speaking"
                stats.reason_counts["not_speaking"] += 1

        stats.clusters_found = 0
        stats.selected = selected
        stats.frames_kept = len(selected)
        stats.reason_counts["sequence_kept"] = len(selected)
        stats.frames_rejected = len(frames) - len(selected)
        selected_ids = {id(r) for r in selected}
        stats.rejected = sorted(
            [rec for rec in frames if id(rec) not in selected_ids],
            key=lambda r: r.score, reverse=True,
        )

        if write_images:
            out = Path(out_dir) if out_dir else Path("dataset") / label
            out.mkdir(parents=True, exist_ok=True)
            written = 0
            for i, rec in enumerate(selected, start=1):
                # Sequential _frame_NN name keeps clip ordering (same pattern
                # the live recorder uses, so scan_word_clips regroups frames).
                name = f"{label}_frame_{i:02d}.jpg"
                crop = rec.crop
                if crop is None:
                    continue
                cv2.imwrite(str(out / name), crop)
                written += 1
            log.info("Wrote %d dataset image(s) to %s", written, out)
        return stats

    # =============================================================
    # LEGACY KEYFRAME-SUMMARIZATION MODE (preserve_sequence=False)
    # =============================================================
    # --- cluster the speaking frames ---
    clusters: List[Cluster] = []
    for seg in segments:
        clusters.extend(cluster_frames(frames, seg))
    stats.clusters_found = len(clusters)
    for cl in clusters:
        for rec in cl.frames:
            rec.cluster_id = cl.id

    # --- one representative per cluster ---
    representatives: List[FrameRec] = []
    for cl in clusters:
        rep = _representative_for(cl)
        cl.representative = rep
        if rep is not None:
            representatives.append(rep)
        for rec in cl.frames:
            if rec is rep:
                continue
            if rec.hard_reason is not None:
                continue               # already counted as a hard reject
            rec.disposition = "cluster_non_rep"
            stats.reason_counts["cluster_non_rep"] += 1

    # --- temporal diversity cap ---
    selected = _temporal_subset(representatives, max(1, int(max_per_video)))
    for rep in representatives:
        if id(rep) not in {id(r) for r in selected}:
            rep.disposition = "temporal_cap"
            stats.reason_counts["temporal_cap"] += 1

    # --- global shape-dedup: never keep two reps with the same mouth shape ---
    selected = _dedup_shape(selected)
    selected_ids = {id(r) for r in selected}
    for rep in representatives:
        if id(rep) in selected_ids:
            continue
        if rep.disposition == "temporal_cap":
            continue                       # already counted above
        rep.disposition = "duplicate_shape"
        stats.reason_counts["duplicate_shape"] += 1

    stats.selected = selected
    stats.frames_kept = len(selected)

    # --- frames outside any cluster (non-speaking / already hard-rejected) ---
    clustered_ids = {id(rec) for cl in clusters for rec in cl.frames}
    for rec in frames:
        if rec.hard_reason is not None:
            continue                       # already counted
        if id(rec) in clustered_ids:
            continue                       # already counted as non_rep/temporal_cap
        rec.disposition = "not_speaking" if speech_gate else "not_clustered"
        stats.reason_counts[rec.disposition] += 1

    stats.frames_rejected = len(frames) - len(stats.selected)
    # Rejected list = every non-selected frame, sorted by score desc (best first).
    stats.rejected = sorted(
        [rec for rec in frames if id(rec) not in selected_ids],
        key=lambda r: r.score, reverse=True,
    )

    # --- write dataset images ---
    if write_images:
        out = Path(out_dir) if out_dir else Path("dataset") / label
        out.mkdir(parents=True, exist_ok=True)
        written = 0
        for rec in stats.selected:
            name = f"{label}_f{rec.frame_index:05d}_c{rec.cluster_id:03d}_s{rec.score:03.0f}.jpg"
            crop = rec.crop
            if crop is None:
                continue
            cv2.imwrite(str(out / name), crop)
            written += 1
        log.info("Wrote %d dataset image(s) to %s", written, out)

    return stats


# ---------------------------------------------------------------------------
# Legacy-path simulation (for the "why did only 2 frames survive?" diagnosis)
# ---------------------------------------------------------------------------

def simulate_legacy_gates(
    video_path: Path,
    *,
    num_faces: int = 1,
    max_frames: int = MAX_FRAMES_DEFAULT,
) -> Dict[str, int]:
    """Re-run the OLD one-frame-at-a-time hard-gate validation on the same video.

    Reproduces exactly what the previous pipeline did — the per-frame
    ``DatasetValidator`` hard gates (empty / dark / blur / no-face / partial /
    duplicate) applied to every sampled speaking frame — and returns the reason
    counts.  Used purely to explain *why* the old pipeline accepted so few
    frames, so the numbers can be contrasted with the temporal pipeline.
    """
    from dataset_validator import DatasetValidator

    frames, fps = read_video(video_path, num_faces=num_faces, max_frames=max_frames)
    crops = [rec.crop for rec in frames]
    boxes = [rec.face.mouth_box if rec.face else None for rec in frames]
    frame_shape = None
    # A real frame shape: read the header once.
    cap = cv2.VideoCapture(str(video_path))
    if cap.isOpened():
        frame_shape = (int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                       int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    cap.release()

    _, activity = detect_speaking_segments(frames, fps)
    detector = SpeechSegmentDetector(fps=fps)
    mask = detector.frame_mask(crops) if any(f.face is not None for f in frames) else np.ones(len(crops), bool)

    validator = DatasetValidator(Path("dataset"))
    counts: Counter = Counter()
    sampled = [i for i in range(len(crops)) if mask[i] and i % 2 == 0]
    for i in sampled:
        if crops[i] is None:
            counts["no_face"] += 1
            continue
        report = validator.validate_single(
            crops[i], used_fallback=False,
            box=boxes[i], frame_shape=frame_shape, label="")
        if report.accepted:
            counts["accepted"] += 1
        else:
            counts[report.first_rejection_reason] += 1
    return dict(counts)


# ---------------------------------------------------------------------------
# Plain-text debug report
# ---------------------------------------------------------------------------

def format_debug_report(stats: IngestionStats, video_name: str,
                        legacy: Optional[Dict[str, int]] = None) -> str:
    """Render the debugging summary the user asked for (text only)."""
    lines: List[str] = []
    lines.append("=" * 78)
    lines.append(f"TEMPORAL INGESTION — {video_name}")
    lines.append("=" * 78)
    lines.append(f"  Total frames        : {stats.total_frames}")
    lines.append(f"  Valid face frames   : {stats.face_frames}")
    lines.append(f"  Speaking frames     : {stats.speaking_frames}")
    lines.append(f"  Speaking segments   : {stats.segments_found}")
    lines.append(f"  Mouth-shape clusters: {stats.clusters_found}")
    lines.append(f"  Frames KEPT         : {stats.frames_kept}")
    lines.append(f"  Frames rejected     : {stats.frames_rejected}")

    lines.append("")
    lines.append("  Reason counts (rejected / non-representative):")
    for reason, n in sorted(stats.reason_counts.items(), key=lambda kv: -kv[1]):
        tag = "  [HARD REJECT]" if reason in HARD_REJECT_REASONS else ""
        lines.append(f"    {reason:<20} {n:>5}{tag}")

    if legacy is not None:
        lines.append("")
        lines.append("  OLD per-frame pipeline on the SAME video (diagnosis):")
        for reason, n in sorted(legacy.items(), key=lambda kv: -kv[1]):
            lines.append(f"    {reason:<20} {n:>5}")

    lines.append("")
    lines.append("  Top selected frames (score | components):")
    lines.append("    " + " | ".join(
        f"{k}:{'blur' if k=='blur' else k[:4]}" for k in _COMPONENT_KEYS))
    for rec in sorted(stats.selected, key=lambda r: r.score, reverse=True)[:20]:
        comp = " ".join(f"{c:3.0f}" for c in rec.components.values())
        lines.append(f"    f{rec.frame_index:05d} c{rec.cluster_id:03d} "
                     f"score={rec.score:5.1f}  [{comp}]  spk={rec.speaker_id}")

    lines.append("")
    lines.append("  Top rejected frames (best-scoring frames NOT kept, with why):")
    for rec in stats.rejected[:20]:
        comp = " ".join(f"{c:3.0f}" for c in rec.components.values())
        lines.append(f"    f{rec.frame_index:05d} score={rec.score:5.1f} "
                     f"reason={rec.disposition:<16} [{comp}]")
    lines.append("=" * 78)
    return "\n".join(lines)


__all__ = [
    "Cluster", "FrameRec", "HARD_REJECT_REASONS", "IngestionStats",
    "ingest_video", "ingest_crops", "shape_descriptor",
    "simulate_legacy_gates", "format_debug_report",
]
