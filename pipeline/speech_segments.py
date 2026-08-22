"""Visual speaking-segment detection for offline video ingestion.

Detects when a speaker is actively talking by measuring mouth motion between
consecutive frames.  The mouth crop is already the region of interest for
lip-reading, so inter-frame mean-absolute-difference of the grayscale crop is a
strong "talking" signal and needs no audio track (and therefore works on silent
videos and clips with no audio stream).

Signal design
-------------
Two motion terms are combined per frame:

- **full diff**  — mean abs diff of the whole mouth crop (catches all motion)
- **centre diff** — mean abs diff of the central 60% width of the crop, which is
  where the lips actually move.  Weighting the centre halves the contribution of
  uniform head sway / camera shake while keeping genuine lip motion.

Segmentation pipeline
---------------------
1. ``activity[t]`` as above
2. moving-average smoothing (~0.5 s)
3. adaptive threshold = ``baseline_percentile`` + ``threshold_k * robust_std``
4. thresholded runs are gap-merged (< ``gap_frames``) and runs shorter than
   ``min_segment_frames`` are dropped
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import cv2
import numpy as np

from training.utils import log

# Common crop size produced by app/mouth_detection.get_mouth_crop.
_DEFAULT_CROP_SIZE = (140, 46)  # (width, height)
_CENTRE_FRACTION = 0.6  # central fraction of the width used for the centre term


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SpeechSegment:
    """One contiguous speaking region, frame indices inclusive."""

    start_frame: int
    end_frame: int
    frames: int
    mean_activity: float
    peak_activity: float

    @property
    def start_seconds(self) -> float:
        return self.start_frame / self.fps if self.fps else 0.0

    @property
    def end_seconds(self) -> float:
        return self.end_frame / self.fps if self.fps else 0.0

    fps: float = 0.0  # set by the detector that created the segment


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class SpeechSegmentDetector:
    """Detect speaking segments from a sequence of mouth crops."""

    def __init__(
        self,
        *,
        fps: float = 15.0,
        smooth_window: Optional[int] = None,
        gap_frames: Optional[int] = None,
        min_segment_frames: int = 3,
        threshold_k: float = 1.5,
        baseline_percentile: float = 25.0,
        min_activity: float = 1.0,
    ) -> None:
        self.fps = max(fps, 1.0)
        # ~0.5 s smoothing window
        self.smooth_window = smooth_window or max(2, round(self.fps * 0.5))
        # ~0.4 s gap merging
        self.gap_frames = gap_frames or max(2, round(self.fps * 0.4))
        self.min_segment_frames = min_segment_frames
        self.threshold_k = threshold_k
        self.baseline_percentile = baseline_percentile
        self.min_activity = min_activity

    # ------------------------------------------------------------------
    # Signal computation
    # ------------------------------------------------------------------

    def activity_signal(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        """Return one activity value per crop (first frame is 0)."""
        if len(crops) == 0:
            return np.zeros(0, dtype=np.float32)

        full = np.zeros(len(crops), dtype=np.float32)
        centre = np.zeros(len(crops), dtype=np.float32)
        prev = None
        for i, crop in enumerate(crops):
            if crop is None or crop.size == 0:
                prev = None
                continue
            gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            if gray.shape[1] != _DEFAULT_CROP_SIZE[0] or gray.shape[0] != _DEFAULT_CROP_SIZE[1]:
                gray = cv2.resize(gray, _DEFAULT_CROP_SIZE, interpolation=cv2.INTER_AREA)
            if prev is None or prev.shape != gray.shape:
                prev = gray
                continue
            diff = cv2.absdiff(gray, prev).astype(np.float32)
            full[i] = float(np.mean(diff))
            w = gray.shape[1]
            x0 = int(round(w * (1.0 - _CENTRE_FRACTION) / 2.0))
            x1 = max(x0 + 1, int(round(w * (1.0 + _CENTRE_FRACTION) / 2.0)))
            centre[i] = float(np.mean(diff[:, x0:x1]))
            prev = gray

        # Blend: centre motion weighted higher than the full-frame motion.
        return 0.5 * full + 0.5 * centre

    def _smooth(self, signal: np.ndarray) -> np.ndarray:
        window = max(1, int(self.smooth_window))
        if len(signal) < window:
            return signal.copy()
        kernel = np.ones(window, dtype=np.float32) / window
        return np.convolve(signal, kernel, mode="same")

    def adaptive_threshold(self, signal: np.ndarray) -> float:
        """Return an activity threshold derived from the signal distribution."""
        if len(signal) == 0:
            return float(self.min_activity)
        baseline = float(np.percentile(signal, self.baseline_percentile))
        std = float(np.std(signal))
        return max(self.min_activity, baseline + self.threshold_k * std)

    # ------------------------------------------------------------------
    # Segmentation
    # ------------------------------------------------------------------

    def detect(self, crops: Sequence[np.ndarray]) -> List[SpeechSegment]:
        """Return speaking segments for a sequence of mouth crops."""
        raw = self.activity_signal(crops)
        signal = self._smooth(raw)
        threshold = self.adaptive_threshold(signal)

        active = signal > threshold
        # Merge gaps: extend each True run by gap_frames then re-threshold.
        runs = _merge_runs(active, self.gap_frames, len(signal))
        if not runs:
            return []

        segments: List[SpeechSegment] = []
        for start, end in runs:  # end inclusive
            frames = end - start + 1
            if frames < self.min_segment_frames:
                continue
            seg_signal = signal[start:end + 1]
            segments.append(SpeechSegment(
                start_frame=int(start),
                end_frame=int(end),
                frames=frames,
                mean_activity=float(np.mean(seg_signal)),
                peak_activity=float(np.max(seg_signal)),
                fps=self.fps,
            ))

        if not segments:
            log.info("SpeechSegmentDetector: no speaking segments found "
                     "(threshold=%.2f, max activity=%.2f)", threshold,
                     float(np.max(signal)) if len(signal) else 0.0)
        return segments

    def frame_mask(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        """Return a boolean mask of frames that fall inside a speaking segment."""
        n = len(crops)
        mask = np.zeros(n, dtype=bool)
        for seg in self.detect(crops):
            mask[seg.start_frame:seg.end_frame + 1] = True
        return mask


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _merge_runs(active: np.ndarray, gap: int, n: int) -> List[tuple[int, int]]:
    """Merge adjacent True runs separated by ``gap`` or fewer False frames.

    Returns a list of inclusive ``(start, end)`` pairs.
    """
    if n == 0:
        return []
    if not np.any(active):
        return []
    if np.all(active):
        return [(0, n - 1)]

    # Mark index i as True if any True exists within `gap` positions before it,
    # then take runs.  This is an efficient close-by-`gap` morphological operation.
    #
    # Vectorised as a distance transform: for every position, distance to the
    # nearest True frame on either side (O(n) instead of O(n * #True)).
    idx = np.flatnonzero(active)
    pos = np.arange(n)
    prev_true = np.searchsorted(idx, pos, side="right") - 1   # index of prev True
    next_true = np.searchsorted(idx, pos, side="left")        # index of next True
    d_left = np.where(prev_true >= 0, pos - idx[np.clip(prev_true, 0, None)], n + 1)
    d_right = np.where(next_true < len(idx), idx[np.clip(next_true, 0, len(idx) - 1)] - pos, n + 1)
    dist = np.minimum(d_left, d_right)

    expanded = active | (dist <= gap)

    # Contiguous True runs (fully vectorised, O(n)).
    edges = np.diff(expanded.astype(np.int8), prepend=0, append=0)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1) - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def plot_activity(
    crops: Sequence[np.ndarray],
    segments: Sequence[SpeechSegment],
    save_path,
    title: str = "Mouth-motion activity & speaking segments",
) -> None:
    """Write a diagnostic plot of the activity signal and detected segments."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    signal = SpeechSegmentDetector().activity_signal(crops)
    smoothed = SpeechSegmentDetector()._smooth(signal)  # noqa: SLF001
    threshold = SpeechSegmentDetector().adaptive_threshold(smoothed)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(signal, alpha=0.35, label="raw activity")
    ax.plot(smoothed, color="#0f3460", lw=1.6, label="smoothed")
    ax.axhline(threshold, color="#f57c00", ls="--", lw=1.2, label=f"threshold ({threshold:.2f})")
    for seg in segments:
        ax.axvspan(seg.start_frame, seg.end_frame, color="#2e8b57", alpha=0.25)
    ax.set_xlabel("frame")
    ax.set_ylabel("activity")
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    save_path = str(save_path)
    fig.savefig(save_path, dpi=130)
    plt.close(fig)
    log.info("Activity plot saved: %s", save_path)


__all__ = ["SpeechSegment", "SpeechSegmentDetector", "plot_activity"]
