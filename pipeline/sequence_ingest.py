"""v4 sequence ingestion — keep complete temporal sequences.

Fixes the v2/v3 failure modes this audit identified:

- **v2** rejected most continuous frames as intra-burst "duplicates"
  (``dataset_validator.validate_batch``, pHash Hamming <= 3 vs any earlier
  frame) and sampled frames at a stride, so the LSTM never saw contiguous
  mouth motion.  A real recording routinely lost 50-95% of its frames.
- **v3** (``temporal_ingest``) kept one representative frame per mouth-shape
  cluster ("never keep 20 identical frames") — exactly the wrong behaviour for
  temporal (sequence) training, and it destroyed temporal continuity.

v4 philosophy
-------------
    Video
      -> read the ENTIRE video, detect + track the largest face, crop mouths
      -> detect speaking segments from mouth-motion energy
      -> keep EVERY eligible frame in order (only ``hard_reject_for`` may drop)
      -> split each contiguous eligible run into <=sequence_len samples
      -> write dataset/<label>/sample_NNNN/frameNNN.jpg
      -> measure duplicates (never remove them) + count rejection reasons

Temporal-continuity guarantee
-----------------------------
Within a sample the frames are strictly consecutive original video frames.  A
hard-rejected frame breaks the current sequence (you cannot bridge a gap
without fabricating data), but sequences are never sub-sampled and duplicates
are never removed — they are measured and left for the user to decide.

Every rejection is logged with its exact reason and counted, so the audit
answer to "why did this frame not reach the dataset?" is always available.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from training.utils import log

from pipeline.temporal_ingest import (
    MAX_FRAMES_DEFAULT,
    FrameRec,
    appearance_descriptor,
    detect_speaking_segments,
    hard_reject_for,
    read_video,
    shape_descriptor,
)

# Default maximum sample length (frames).  A speaking run longer than this is
# split into multiple samples of <= sequence_len frames.
SEQUENCE_LEN = 75
# Mouth-shape distance below which two consecutive frames count as a
# duplicate.  Matches temporal_ingest._DEDUP_TOL (the "never keep 20 identical
# frames" threshold) — but here duplicates are only *measured*, never removed.
DUP_TOL = 0.05
# A final run shorter than this is dropped (logged).  3 frames is the minimum
# that still carries a usable mouth-open/close transition at 25 fps; anything
# below that is a blink artefact, not a word.  (Was 8 — a 7-frame tail of a
# real word was being thrown away, destroying the closing motion.)
MIN_SEQUENCE_LEN = 3

REPORT_DIR_NAME = "_reports"
REJECT_EXAMPLES_PER_REASON = 5  # per-reason example frames kept in the JSON


# ---------------------------------------------------------------------------
# Duplicate measurement
# ---------------------------------------------------------------------------

def _dup_distance(rec_a: FrameRec, rec_b: FrameRec) -> float:
    """Mouth-shape distance between two frames (smaller == more similar).

    Prefers the landmark shape descriptor; falls back to the appearance
    descriptor when landmarks are absent (crops-only path).
    """
    da = shape_descriptor(rec_a.face) if rec_a.face is not None else None
    if da is None:
        da = appearance_descriptor(rec_a.crop)
    db = shape_descriptor(rec_b.face) if rec_b.face is not None else None
    if db is None:
        db = appearance_descriptor(rec_b.crop)
    if da is None or db is None:
        return float("inf")
    return float(np.linalg.norm(da - db))


# ---------------------------------------------------------------------------
# Sequence splitting (never sub-samples; only breaks on temporal gaps)
# ---------------------------------------------------------------------------

def _split_sequences(
    accepted_idx: Sequence[int],
    sequence_len: int,
    min_len: int,
) -> List[List[int]]:
    """Chunk contiguous accepted-frame indices into <= sequence_len sequences.

    A gap between consecutive indices (a hard-rejected frame) always breaks the
    sequence — bridging the gap would fabricate data.  Runs are then split at
    ``sequence_len`` boundaries; a final chunk shorter than ``min_len`` is
    dropped (logged) because it carries no usable temporal signal.
    """
    if not accepted_idx:
        return []
    runs: List[List[int]] = []
    cur: List[int] = []
    prev: Optional[int] = None
    for i in accepted_idx:
        if prev is not None and i != prev + 1:
            runs.append(cur)
            cur = []
        cur.append(i)
        prev = i
    if cur:
        runs.append(cur)

    seqs: List[List[int]] = []
    for run in runs:
        for start in range(0, len(run), sequence_len):
            chunk = run[start:start + sequence_len]
            if len(chunk) < min_len:
                log.info("Dropping %d-frame tail (frames %d..%d) below "
                         "min_sequence_len=%d", len(chunk), chunk[0], chunk[-1],
                         min_len)
                continue
            seqs.append(chunk)
    return seqs


# ---------------------------------------------------------------------------
# Sample writing
# ---------------------------------------------------------------------------

def _next_sample_id(label_dir: Path) -> int:
    """Next free ``sample_NNNN`` id inside a label directory."""
    best = 0
    if label_dir.is_dir():
        for p in label_dir.glob("sample_*"):
            if not p.is_dir():
                continue
            try:
                best = max(best, int(p.name.split("_", 1)[1]))
            except (IndexError, ValueError):
                continue
    return best + 1


def _write_sample(
    label_dir: Path,
    sample_id: int,
    frames: Sequence[FrameRec],
) -> Path:
    """Write frames as ``sample_NNNN/frameNNN.jpg`` (grayscale, in order)."""
    sample_dir = label_dir / f"sample_{sample_id:04d}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    for k, rec in enumerate(frames, start=1):
        filename = sample_dir / f"frame{k:03d}.jpg"
        if not cv2.imwrite(str(filename), rec.crop):
            raise IOError(f"Could not write {filename}")
    return sample_dir


# ---------------------------------------------------------------------------
# Per-recording audit record (the data the ML pipeline / user-prune needs)
# ---------------------------------------------------------------------------

@dataclass
class RecordingReport:
    """Every number the audit + downstream split/prune needs for one video."""

    video: str
    label: str
    fps: float
    frames_total: int          # decoded frames
    frames_non_speaking: int   # outside detected speaking segments
    frames_rejected: int       # hard rejects inside speaking segments
    frames_accepted: int       # written to dataset
    reason_counts: Dict[str, int]                 # hard-reject reason -> count
    rejection_examples: Dict[str, List[int]]      # reason -> first frame idxs
    duplicate_pairs: int       # consecutive accepted pairs below DUP_TOL
    consecutive_pairs: int
    duplicate_pct: float       # duplicate_pairs / consecutive_pairs * 100
    avg_blur: float            # Laplacian variance over accepted frames
    avg_brightness: float
    avg_mouth_w: float         # source-pixel mouth width
    avg_mouth_h: float         # source-pixel mouth height
    pose_yaw_std: float        # pose diversity across accepted frames
    pose_roll_std: float
    speaking_duration_s: float # accepted frames / fps
    sequence_count: int
    sequences: List[Dict]      # [{sample, frames, start_frame, end_frame}]
    process_s: float           # wall-clock seconds


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def process_video(
    video_path: Path,
    label: str,
    dataset_root: Path,
    *,
    sequence_len: int = SEQUENCE_LEN,
    min_sequence_len: int = MIN_SEQUENCE_LEN,
    max_frames: int = MAX_FRAMES_DEFAULT,
    speech_gate: bool = False,
) -> RecordingReport:
    """Run the v4 sequence pipeline on one video and write sample sequences.

    Returns the per-recording audit record (also persisted as JSON under
    ``dataset/<label>/_reports/<video_stem>.json``).

    ``speech_gate`` (default False): when True, only frames inside detected
    mouth-motion speaking segments are candidates; when False (the default),
    **every** face frame is kept in original order and the only thing that can
    drop a frame is one of the six hard rejects.  Temporal continuity is never
    destroyed — a recording that says the word once is kept whole (leading and
    trailing mouth-open/close transitions included).
    """
    video_path = Path(video_path)
    label_dir = dataset_root / label
    label_dir.mkdir(parents=True, exist_ok=True)

    import time
    t0 = time.perf_counter()

    frames, fps = read_video(video_path, max_frames=max_frames)
    if not frames:
        raise ValueError(f"No readable frames in {video_path}")

    if speech_gate:
        segments, _ = detect_speaking_segments(frames, fps)
        speaking = np.zeros(len(frames), dtype=bool)
        for start, end in segments:
            speaking[start:end + 1] = True
    else:
        speaking = np.ones(len(frames), dtype=bool)

    accepted: List[FrameRec] = []
    reasons: Counter = Counter()
    examples: Dict[str, List[int]] = {}
    blur_vals: List[float] = []
    bright_vals: List[float] = []
    mouth_w, mouth_h, yaw, roll = [], [], [], []

    for rec in frames:
        if not speaking[rec.frame_index]:
            continue  # outside a speaking segment: not a training candidate
        reason = hard_reject_for(rec)
        if reason is not None:
            reasons[reason] += 1
            if len(examples.get(reason, [])) < REJECT_EXAMPLES_PER_REASON:
                examples.setdefault(reason, []).append(rec.frame_index)
            log.info("reject frame %d: %s (%s)", rec.frame_index, reason,
                     video_path.name)
            continue
        gray = rec.crop
        blur_vals.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        bright_vals.append(float(gray.mean()))
        if rec.face is not None:
            w, h = rec.face.mouth_size
            mouth_w.append(float(w))
            mouth_h.append(float(h))
            yaw.append(float(rec.face.pose_yaw))
            roll.append(float(rec.face.pose_roll))
        accepted.append(rec)

    # Duplicates: consecutive accepted pairs only — measured, never removed.
    total_pairs = max(0, len(accepted) - 1)
    dup_pairs = sum(
        1 for a, b in zip(accepted, accepted[1:])
        if _dup_distance(a, b) < DUP_TOL
    )

    seqs = _split_sequences(
        [r.frame_index for r in accepted], sequence_len, min_sequence_len
    )

    # Write samples with globally monotonic numbering per label.
    sample_id = _next_sample_id(label_dir)
    by_index = {r.frame_index: r for r in accepted}
    sequence_meta: List[Dict] = []
    for chunk in seqs:
        sample_frames = [by_index[i] for i in chunk]
        sample_dir = _write_sample(label_dir, sample_id, sample_frames)
        sequence_meta.append({
            "sample": sample_dir.name,
            "frames": len(sample_frames),
            "start_frame": chunk[0],
            "end_frame": chunk[-1],
        })
        log.info("%s: wrote %s (frames %d..%d, %d crops)",
                 video_path.name, sample_dir.relative_to(dataset_root),
                 chunk[0], chunk[-1], len(sample_frames))
        sample_id += 1

    report = RecordingReport(
        video=video_path.name,
        label=label,
        fps=round(fps, 2),
        frames_total=len(frames),
        frames_non_speaking=int(len(frames) - int(speaking.sum())),
        frames_rejected=int(sum(reasons.values())),
        frames_accepted=len(accepted),
        reason_counts=dict(reasons),
        rejection_examples=examples,
        duplicate_pairs=dup_pairs,
        consecutive_pairs=total_pairs,
        duplicate_pct=round(100.0 * dup_pairs / total_pairs, 2) if total_pairs else 0.0,
        avg_blur=round(float(np.mean(blur_vals)), 2) if blur_vals else 0.0,
        avg_brightness=round(float(np.mean(bright_vals)), 2) if bright_vals else 0.0,
        avg_mouth_w=round(float(np.mean(mouth_w)), 2) if mouth_w else 0.0,
        avg_mouth_h=round(float(np.mean(mouth_h)), 2) if mouth_h else 0.0,
        pose_yaw_std=round(float(np.std(yaw)), 2) if yaw else 0.0,
        pose_roll_std=round(float(np.std(roll)), 2) if roll else 0.0,
        speaking_duration_s=round(len(accepted) / fps, 3) if fps else 0.0,
        sequence_count=len(sequence_meta),
        sequences=sequence_meta,
        process_s=round(time.perf_counter() - t0, 2),
    )

    report_dir = label_dir / REPORT_DIR_NAME
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{video_path.stem}.json"
    report_path.write_text(
        json.dumps(asdict(report), indent=2), encoding="utf-8"
    )

    log.info("== %s == total=%d speaking_gate_off=%d rejected=%d accepted=%d "
             "sequences=%d dup%%=%.1f",
             video_path.name, report.frames_total, report.frames_non_speaking,
             report.frames_rejected, report.frames_accepted,
             report.sequence_count, report.duplicate_pct)
    if report.reason_counts:
        log.info("  rejections: %s", ", ".join(
            f"{k}={v}" for k, v in sorted(report.reason_counts.items())))
    return report


def process_videos(
    video_paths: Sequence[str],
    label: str,
    dataset_root: Path,
    *,
    sequence_len: int = SEQUENCE_LEN,
    min_sequence_len: int = MIN_SEQUENCE_LEN,
    speech_gate: bool = False,
) -> List[RecordingReport]:
    """Run ``process_video`` over many videos; returns one report per video."""
    reports = []
    for path in video_paths:
        p = Path(path)
        if not p.exists():
            log.error("File does not exist: %s", path)
            continue
        reports.append(process_video(
            p, label, dataset_root,
            sequence_len=sequence_len,
            min_sequence_len=min_sequence_len,
            speech_gate=speech_gate,
        ))
    return reports


__all__ = [
    "RecordingReport",
    "SEQUENCE_LEN",
    "MIN_SEQUENCE_LEN",
    "process_video",
    "process_videos",
]
