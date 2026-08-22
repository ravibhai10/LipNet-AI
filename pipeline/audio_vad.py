"""Audio-based speech / silence detection for video ingestion.

The existing pipeline detects speech visually (mouth motion).  That works on
silent videos but is fooled by chewing, head sway and off-screen faces.  This
module adds an audio signal that is zero-dependency (PyAV is already used for
media I/O) and cheap: decode the audio stream, compute short-time RMS energy,
threshold adaptively, and map the result onto frame indices.

Design
------
1. Decode the audio stream with PyAV -> mono float samples.
2. RMS energy over a 25 ms window with a 10 ms hop.
3. Adaptive threshold ``max(min_energy, median + k * std)``; hops above it are
   "active".
4. Map active hops to frame indices (a frame is active when the majority of
   its time window is active).
5. Gap-merge and drop runs shorter than a minimum, so isolated clicks do not
   create speaking segments.

When a video has no audio stream, :meth:`AudioVAD.extract_mask` returns
``None`` and the caller falls back to the visual detector.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import av
import numpy as np

from training.utils import log

_WINDOW_S = 0.025
_HOP_S = 0.010
_MIN_ENERGY = 0.01
_THRESHOLD_K = 1.5
_GAP_S = 0.15
_MIN_SEGMENT_S = 0.25


class AudioVAD:
    """Lightweight energy-based voice-activity detector over video audio."""

    def __init__(
        self,
        *,
        window_s: float = _WINDOW_S,
        hop_s: float = _HOP_S,
        min_energy: float = _MIN_ENERGY,
        threshold_k: float = _THRESHOLD_K,
        gap_s: float = _GAP_S,
        min_segment_s: float = _MIN_SEGMENT_S,
    ) -> None:
        self.window_s = window_s
        self.hop_s = hop_s
        self.min_energy = min_energy
        self.threshold_k = threshold_k
        self.gap_s = gap_s
        self.min_segment_s = min_segment_s

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract_mask(
        self,
        video_path: Path,
        fps: float,
        n_frames: int,
    ) -> Optional[np.ndarray]:
        """Return a boolean ``(n_frames,)`` speech mask, or ``None`` when the
        video has no usable audio stream."""
        samples, rate = _decode_audio(Path(video_path))
        if samples is None or rate <= 0 or samples.size == 0:
            return None
        if fps <= 0 or n_frames <= 0:
            return None

        energy = _short_time_energy(samples, rate, self.window_s, self.hop_s)
        if energy.size == 0:
            return np.zeros(n_frames, dtype=bool)

        threshold = max(self.min_energy, float(np.median(energy)) + self.threshold_k * float(np.std(energy)))
        hop_active = energy > threshold

        mask = self._hops_to_frames(hop_active, fps, n_frames, rate)
        mask = self._smooth_runs(mask, fps)
        return mask

    def speech_runs(self, mask: np.ndarray) -> List[Tuple[int, int]]:
        """Return inclusive ``(start_frame, end_frame)`` speaking runs."""
        runs: List[Tuple[int, int]] = []
        start = None
        for i, active in enumerate(np.asarray(mask, dtype=bool)):
            if active and start is None:
                start = i
            elif not active and start is not None:
                runs.append((start, i - 1))
                start = None
        if start is not None:
            runs.append((start, len(mask) - 1))
        return runs

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _hops_to_frames(
        self,
        hop_active: np.ndarray,
        fps: float,
        n_frames: int,
        rate: int,
    ) -> np.ndarray:
        hop_s = self.hop_s
        mask = np.zeros(n_frames, dtype=bool)
        for frame_idx in range(n_frames):
            t0 = frame_idx / fps
            t1 = (frame_idx + 1) / fps
            i0 = int(np.floor(t0 / hop_s))
            i1 = int(np.ceil(t1 / hop_s))
            i0 = max(i0, 0)
            i1 = min(i1, len(hop_active))
            if i1 > i0:
                mask[frame_idx] = bool(hop_active[i0:i1].mean() >= 0.5)
        return mask

    def _smooth_runs(self, mask: np.ndarray, fps: float) -> np.ndarray:
        gap_frames = max(1, int(round(self.gap_s * fps)))
        min_frames = max(1, int(round(self.min_segment_s * fps)))
        runs = self.speech_runs(mask)

        # Merge runs separated by a small gap.
        merged: List[Tuple[int, int]] = []
        for start, end in runs:
            if merged and start - merged[-1][1] - 1 <= gap_frames:
                merged[-1] = (merged[-1][0], end)
            else:
                merged.append((start, end))

        out = np.zeros(len(mask), dtype=bool)
        for start, end in merged:
            if end - start + 1 >= min_frames:
                out[start:end + 1] = True
        return out


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _decode_audio(video_path: Path) -> Tuple[Optional[np.ndarray], int]:
    """Return ``(mono float32 samples, sample_rate)`` or ``(None, 0)``."""
    try:
        container = av.open(str(video_path))
    except Exception:  # noqa: BLE001
        log.warning("PyAV could not open %s for audio decoding.", video_path)
        return None, 0

    try:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            return None, 0
        stream = audio_streams[0]
        rate = int(stream.rate or 0)
        chunks: List[np.ndarray] = []
        for frame in container.decode(stream):
            arr = frame.to_ndarray()
            chunks.append(arr.astype(np.float32, copy=False))
        if not chunks:
            return None, 0
        x = np.concatenate(chunks, axis=1)
        if x.ndim == 2:  # (channels, samples) -> mono
            x = x.mean(axis=0)
        else:
            x = x.ravel()
        return x, rate
    except Exception:  # noqa: BLE001
        log.warning("Audio decoding failed for %s.", video_path)
        return None, 0
    finally:
        container.close()


def _short_time_energy(samples: np.ndarray, rate: int, window_s: float, hop_s: float) -> np.ndarray:
    window = max(1, int(round(window_s * rate)))
    hop = max(1, int(round(hop_s * rate)))
    n_hops = max(0, (len(samples) - window) // hop)
    if n_hops == 0:
        return np.zeros(0, dtype=np.float32)
    energy = np.empty(n_hops, dtype=np.float32)
    for i in range(n_hops):
        seg = samples[i * hop:i * hop + window]
        energy[i] = float(np.sqrt(np.mean(seg * seg)))
    return energy


__all__ = ["AudioVAD"]
