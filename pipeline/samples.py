"""Canonical mouth-sample dataclass — the ONE definition every module uses.

History: ``Candidate`` (``pipeline.video_ingest``) and ``RejectedSample``
(also ``pipeline.video_ingest``) grew the same extended metadata fields in
different places, which caused ``RejectedSample.__init__() got an unexpected
keyword argument 'timestamp_s'`` type breakage when modules holding different
field sets crossed paths.  The fix is a single class with every field
unioned; ``Candidate`` / ``RejectedSample`` are now *aliases* of it, so any
code that names either still works and can never drift apart again.

``crop_file`` (added for the streaming builder) holds the on-disk path of a
crop that has already been written asynchronously; it is empty for samples
whose ``crop`` array is still in memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class MouthSample:
    """One mouth crop plus every piece of metadata the pipeline produces.

    ``quality_pass`` distinguishes accepted candidates (True) from rejected
    samples (False); ``reason`` / ``detail`` are only filled for rejections.
    """

    crop: Optional[np.ndarray]           # 140x46 grayscale; None if on disk
    label: str
    source_video: str
    frame_index: int
    # Identity / quality.
    mouth_size: Tuple[int, int] = (0, 0)          # (width, height) source px
    used_fallback: bool = False
    quality_pass: bool = True
    metrics: Dict[str, float] = field(default_factory=dict)
    reasons: List[str] = field(default_factory=list)
    activity: float = 0.0
    # Extended metadata produced by the automatic builder.
    timestamp_s: float = 0.0
    pose_yaw: float = 0.0
    pose_roll: float = 0.0
    quality_score: float = 0.0
    quality_components: Dict[str, float] = field(default_factory=dict)
    # Score-based pipeline (v2): per-component 0-100 scores + face confidence.
    # ``quality_score`` holds the weighted *Overall* score; ``quality_components``
    # holds each named component (blur/brightness/pose/speech/mouth_size/
    # occlusion/motion/face).
    face_confidence: float = 0.0
    speech_score: float = 0.0
    speaker_id: int = -1
    session_id: str = ""
    recording_session: str = ""
    label_source: str = "manual"
    # Rejection-only (empty for accepted candidates).
    reason: str = ""
    detail: str = ""
    # Streaming: relative path of the already-written crop inside the pending
    # session directory (empty when the crop array is held in memory).
    crop_file: str = ""


# Public aliases kept for readability and backward compatibility.  All three
# names refer to the same class, so a mismatch between field sets is
# impossible by construction.
Candidate = MouthSample
RejectedSample = MouthSample


def to_dict(sample: MouthSample) -> Dict[str, Any]:
    """Metadata dict for manifests / sidecars (drops the crop array)."""
    return {
        "label": sample.label,
        "source_video": sample.source_video,
        "frame_index": int(sample.frame_index),
        "mouth_size": list(sample.mouth_size),
        "used_fallback": bool(sample.used_fallback),
        "quality_pass": bool(sample.quality_pass),
        "metrics": dict(sample.metrics),
        "reasons": list(sample.reasons),
        "activity": round(float(sample.activity), 4),
        "timestamp_s": round(float(sample.timestamp_s), 4),
        "pose_yaw": round(float(sample.pose_yaw), 2),
        "pose_roll": round(float(sample.pose_roll), 2),
        "quality_score": round(float(sample.quality_score), 2),
        "quality_components": dict(sample.quality_components),
        "face_confidence": round(float(sample.face_confidence), 2),
        "speech_score": round(float(sample.speech_score), 2),
        "speaker_id": int(sample.speaker_id),
        "session_id": sample.session_id,
        "recording_session": sample.recording_session,
        "label_source": sample.label_source,
        "reason": sample.reason,
        "detail": sample.detail[:200],
        "crop_file": sample.crop_file,
    }


__all__ = ["MouthSample", "Candidate", "RejectedSample", "to_dict"]
