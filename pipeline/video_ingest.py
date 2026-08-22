"""Batch video ingestion -> speech-gated, quality-gated candidate samples.

Turns one or more uploaded/recorded videos into a list of ``Candidate`` mouth
crops that are **staged, not saved**.  Every candidate carries full quality
metadata so the human review step (``pipeline.review.ReviewQueue``) can
approve or reject it before anything is committed to ``dataset/<label>/``.

The flow per video:

1. Read every frame and extract the mouth crop via ``get_mouth_crop``.
2. Detect speaking segments from mouth motion (``SpeechSegmentDetector``).
3. Sample frames *inside* the speaking segments at ``stride``.
4. Run every sampled crop through the existing quality gates
   (``DatasetValidator.validate_batch``: blur / dark / empty / no-face /
   partial / duplicate).
5. Quality-passing crops become candidates for review; failing crops become
   ``RejectedSample`` records (auto-rejected, never shown by default).
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from mouth_detection import get_mouth_crop
from dataset_validator import DatasetValidator, ValidationReport
from training.utils import log

from pipeline.speech_segments import SpeechSegmentDetector

# Safety cap on how many frames we scan from any single video.
MAX_FRAMES_PER_VIDEO = 3000


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

# Canonical sample definition lives in pipeline.samples (single source of
# truth).  Candidate / RejectedSample / ProcessResult are re-exported here so
# every existing ``from pipeline.video_ingest import ...`` keeps working.
from pipeline.samples import Candidate, MouthSample, RejectedSample  # noqa: F401
from pipeline.samples import to_dict  # noqa: F401


@dataclass
class ProcessResult:
    """Combined result of processing one or more videos."""

    candidates: List[Candidate] = field(default_factory=list)
    rejected: List[RejectedSample] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)


# Canonical thresholds from pipeline.temporal_ingest (the v4 6-reject policy).
_V4_BLACK_MEAN = 5.0
_V4_EXTREME_BLUR_LAPLACE = 5.0


def _v4_disposition(crop: Optional[np.ndarray], used_fallback: bool) -> Optional[str]:
    """v4 accept/reject policy for the crops-only build path.

    Mirrors ``pipeline.temporal_ingest.hard_reject_for`` for crops that carry no
    face metadata.  Only the six hard rejects can drop a frame: no_face,
    no_mouth, corrupted, extreme_blur, black_frame, low_confidence.  Soft blur,
    dimness, partial visibility and near-duplicates NEVER reject — they only
    lower the quality score for the review step.
    """
    if crop is None or crop.size == 0:
        return "no_mouth"
    if used_fallback:
        return "no_face"
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if float(np.mean(gray)) < _V4_BLACK_MEAN:
        return "black_frame"
    if float(cv2.Laplacian(gray, cv2.CV_64F).var()) < _V4_EXTREME_BLUR_LAPLACE:
        return "extreme_blur"
    return None


# ---------------------------------------------------------------------------
# Per-video processing
# ---------------------------------------------------------------------------

def _process_one_video(
    video_path: Path,
    label: str,
    validator: DatasetValidator,
    *,
    stride: int,
    speech_gate: bool,
    include_rejected: bool,
    max_samples: Optional[int],
) -> ProcessResult:
    """Process a single video file into candidates + auto-rejected samples."""
    result = ProcessResult()
    video_name = video_path.name

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        result.summary[video_name] = {"error": "Could not open video file."}
        return result

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 15.0
        crops: List[np.ndarray] = []
        boxes: List[Optional[Tuple[int, int, int, int]]] = []
        fallbacks: List[bool] = []
        frame_shape: Optional[Tuple[int, int]] = None

        t0 = time.perf_counter()
        frame_index = 0
        while frame_index < MAX_FRAMES_PER_VIDEO:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_shape is None:
                frame_shape = frame.shape[:2]
            crop, box, used_fallback = get_mouth_crop(frame, return_metadata=True)
            crops.append(crop)
            boxes.append(box)
            fallbacks.append(bool(used_fallback))
            frame_index += 1
        read_seconds = time.perf_counter() - t0
    finally:
        cap.release()

    if not crops:
        result.summary[video_name] = {"error": "No readable frames in video."}
        return result

    # ── Speech segmentation ──
    detector = SpeechSegmentDetector(fps=fps)
    activity = detector.activity_signal(crops)
    if speech_gate:
        mask = detector.frame_mask(crops)
        segments = detector.detect(crops)
    else:
        mask = np.ones(len(crops), dtype=bool)
        segments = []

    # ── Frames inside speaking segments (or all frames) ──
    # stride=1 keeps EVERY frame — no sub-sampling.  Temporal continuity is
    # never destroyed here (a sequence of mouth frames is exactly what the
    # BiLSTM/Conv3D needs).
    sampled_idx = [i for i in range(len(crops)) if mask[i] and i % max(1, stride) == 0]
    if not sampled_idx:
        result.summary[video_name] = {
            "frames": len(crops),
            "fps": round(fps, 2),
            "segments": len(segments),
            "error": "No speaking frames found (try --no-speech-gate).",
        }
        return result

    sampled_crops = [crops[i] for i in sampled_idx]
    sampled_boxes = [boxes[i] for i in sampled_idx]
    sampled_fallbacks = [fallbacks[i] for i in sampled_idx]

    # Metrics come from the per-frame validator, but the accept/reject decision
    # is the v4 policy: ONLY the six hard rejects may drop a frame.  Everything
    # the legacy gates called a failure (soft blur, dim, partial visibility,
    # near-duplicate) reduces the quality score — it never discards a usable
    # frame.  ``validate_single`` (not ``validate_batch``) is used so no
    # O(n^2) intra-burst pHash dedup runs and near-duplicates are never dropped.
    rejection_counts: Counter = Counter()
    for idx, crop, box, fb in zip(sampled_idx, sampled_crops, sampled_boxes,
                                  sampled_fallbacks):
        report = validator.validate_single(
            crop, used_fallback=fb, box=box,
            frame_shape=frame_shape, label=label,
        )
        if box is not None:
            mouth_size = (int(box[2] - box[0]), int(box[3] - box[1]))
        else:
            mouth_size = (int(crop.shape[1]), int(crop.shape[0]))

        metrics = dict(report.metrics)
        metrics["_frame"] = float(idx)
        base = dict(
            label=label,
            source_video=video_name,
            frame_index=int(idx),
            mouth_size=mouth_size,
            used_fallback=bool(fallbacks[idx]),
            metrics=metrics,
            activity=float(activity[idx]),
        )

        reason = _v4_disposition(crop, fb)
        if reason is None:
            result.candidates.append(Candidate(
                crop=crop,
                quality_pass=True,
                reasons=[],
                **base,
            ))
        else:
            rejection_counts[reason] += 1
            detail = f"v4 hard reject: {reason}"
            if include_rejected:
                result.candidates.append(Candidate(
                    crop=crop,
                    quality_pass=False,
                    reasons=[reason],
                    **base,
                ))
            else:
                result.rejected.append(RejectedSample(
                    crop=crop,
                    reason=reason,
                    detail=detail,
                    **base,
                ))

    # Cap candidates if requested.
    if max_samples and len(result.candidates) > max_samples:
        # Keep an evenly-spaced subset so the whole utterance stays represented.
        keep = np.linspace(0, len(result.candidates) - 1, max_samples).astype(int)
        result.candidates = [result.candidates[i] for i in keep]

    seg_info = [
        {"start_frame": s.start_frame, "end_frame": s.end_frame, "frames": s.frames}
        for s in segments
    ]
    result.summary[video_name] = {
        "frames": len(crops),
        "fps": round(fps, 2),
        "read_seconds": round(read_seconds, 2),
        "segments": seg_info,
        "sampled": len(sampled_idx),
        "candidates": len(result.candidates),
        "auto_rejected": dict(rejection_counts),
    }
    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def process_videos(
    video_paths: Sequence[Path],
    label: str,
    *,
    dataset_root: Path,
    stride: int = 2,
    speech_gate: bool = True,
    include_rejected: bool = False,
    max_samples_per_video: Optional[int] = None,
    validator: Optional[DatasetValidator] = None,
) -> ProcessResult:
    """Process one or more videos into review-ready candidate crops.

    Parameters
    ----------
    video_paths:
        Video files to process (any format OpenCV can read).
    label:
        Dataset label (folder) the crops belong to.
    dataset_root:
        Root dataset directory (used to build the quality validator).
    stride:
        Sample every Nth frame *inside* speaking segments (dedup + speed).
    speech_gate:
        When True only frames inside detected speaking segments are kept.
    include_rejected:
        When True quality-failing crops are staged as candidates with
        ``quality_pass=False`` (shown in review, default rejected).  When False
        (default) they are auto-rejected and never shown.
    max_samples_per_video:
        Cap on candidates per video (evenly spaced subset when exceeded).
    validator:
        Optional shared ``DatasetValidator``; created when omitted.
    """
    clean_label = "".join(ch for ch in label.lower().strip() if ch.isalnum() or ch in "_-")
    if not clean_label:
        raise ValueError("A non-empty label is required.")

    validator = validator or DatasetValidator(dataset_root)
    combined = ProcessResult()

    for path in video_paths:
        p = Path(path)
        if not p.exists():
            combined.summary[p.name] = {"error": "File does not exist."}
            continue
        t0 = time.perf_counter()
        res = _process_one_video(
            p,
            clean_label,
            validator,
            stride=max(1, int(stride)),
            speech_gate=speech_gate,
            include_rejected=include_rejected,
            max_samples=max_samples_per_video,
        )
        res.summary[p.name]["total_seconds"] = round(time.perf_counter() - t0, 2)
        combined.candidates.extend(res.candidates)
        combined.rejected.extend(res.rejected)
        combined.summary.update(res.summary)

    total = sum(1 for s in combined.summary.values() if "error" not in s)
    errors = {k: v["error"] for k, v in combined.summary.items() if "error" in v}
    combined.summary["_meta"] = {
        "label": clean_label,
        "videos_ok": total,
        "videos_failed": len(errors),
        "total_candidates": len(combined.candidates),
        "total_auto_rejected": len(combined.rejected),
        "errors": errors,
    }
    log.info("Ingested %d video(s): %d candidates, %d auto-rejected "
             "for '%s'", total, len(combined.candidates), len(combined.rejected), clean_label)
    return combined


__all__ = ["Candidate", "ProcessResult", "RejectedSample", "process_videos"]
