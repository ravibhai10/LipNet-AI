"""Top-K selection and duplicate removal for the automatic builder (v2).

This is where a video's best frames are chosen.  Unlike the old pipeline —
which *rejected* crops the moment a single gate failed — selection here is
purely **rank-based**:

1. Every scored frame enters a bounded per-(segment, label) heap of size
   ``top_per_segment``.  Only the best-N by Overall score survive in memory;
   a frame pushed out of the heap is a *rejected* frame and is handed back to
   the caller with a reason.
2. When a segment ends, its heap winners are accepted.
3. At video end a final global pass re-ranks every accepted crop, removes
   near-duplicates across segments (pHash), and applies an optional
   ``max_per_video`` cap.

Every rejected frame carries a human-readable **reason** (its weakest 0-100
component, e.g. ``blur``) plus the full component score breakdown, so the
reviewer and the run report can see exactly why it lost out.
"""

from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Sequence, Tuple

from dataset_validator import compute_phash, _hamming_distance_hex

from pipeline.samples import Candidate

# (segment_id, label) -> score bucket key.
_Key = Tuple[int, str]


def weakest_component(components: Dict[str, float]) -> str:
    """Name of the lowest-scoring component (used as the reject reason)."""
    if not components:
        return "quality"
    return min(components, key=components.get)


class ScoreRanker:
    """Bounded, streaming, rank-based frame selector."""

    def __init__(
        self,
        *,
        top_per_segment: Optional[int] = 10,
        dedup_distance: int = 3,
        max_per_video: Optional[int] = 120,
        quality_floor: float = 0.0,
    ) -> None:
        self._top = max(1, int(top_per_segment)) if top_per_segment else 10
        self._dedup = max(0, int(dedup_distance))
        self._max_per_video = max_per_video
        self._floor = max(0.0, float(quality_floor))
        self._buckets: Dict[_Key, List[Tuple[float, int, Candidate]]] = {}
        self._hashes: Dict[_Key, List[str]] = {}
        self._counter = 0

    # ------------------------------------------------------------------
    # Streaming collection (per segment)
    # ------------------------------------------------------------------

    def collect(self, cand: Candidate, key: _Key) -> Optional[Tuple[Candidate, str]]:
        """Offer a scored candidate; return ``(cand, reason)`` to REJECT, or ``None``.

        ``reason`` is one of ``duplicate`` (a near-duplicate of an earlier
        crop in the same segment), ``ranked_out`` (pushed out of the segment's
        bounded top-K heap), or ``quality_floor``.  The caller persists the
        returned candidate as a rejected sample with that reason.
        """
        phash = ""
        if cand.crop is not None:
            phash = compute_phash(cand.crop)
        if self._dedup > 0 and phash:
            hashes = self._hashes.setdefault(key, [])
            if any(_hamming_distance_hex(phash, h) <= self._dedup for h in hashes):
                return cand, "duplicate"      # near-duplicate of an earlier crop
            hashes.append(phash)

        if cand.quality_score < self._floor:
            return cand, "quality_floor"      # absolute safety floor (defaults off)

        heap = self._buckets.setdefault(key, [])
        item = (cand.quality_score, self._counter, cand)
        self._counter += 1
        if len(heap) < self._top:
            heapq.heappush(heap, item)
            return None
        if cand.quality_score > heap[0][0]:
            pushed_out = heapq.heapreplace(heap, item)
            return pushed_out[2], "ranked_out"  # ranked out of this segment's top-K
        return cand, "ranked_out"               # scored too low to enter top-K

    # ------------------------------------------------------------------
    # Segment / video finalisation
    # ------------------------------------------------------------------

    def _flush_key(self, key: _Key) -> List[Candidate]:
        heap = self._buckets.pop(key, [])
        self._hashes.pop(key, None)
        return [c for _, _, c in sorted(heap, key=lambda t: -t[0])]

    def flush_segment(self, seg_id: int) -> List[Candidate]:
        """Accept every still-held top-K crop for one segment (sorted by score)."""
        accepted: List[Candidate] = []
        for key in [k for k in list(self._buckets) if k[0] == seg_id]:
            accepted.extend(self._flush_key(key))
        return accepted

    def flush_all(self) -> List[Candidate]:
        """Accept everything still held (used at video end)."""
        accepted: List[Candidate] = []
        for key in list(self._buckets):
            accepted.extend(self._flush_key(key))
        return accepted

    def finalize(self) -> Tuple[List[Candidate], List[Tuple[Candidate, str]]]:
        """Global rank + dedup + per-video cap.

        Returns ``(accepted, [(candidate, reason), ...])`` where ``accepted``
        is sorted by Overall score descending.  Rejects are either
        ``duplicate`` (a near-duplicate of a higher-ranked accepted crop) or
        ``ranked_out`` (dropped by the global ``max_per_video`` cap).
        """
        all_cands = self.flush_all()
        all_cands.sort(key=lambda c: c.quality_score, reverse=True)

        accepted: List[Candidate] = []
        rejected: List[Tuple[Candidate, str]] = []
        global_hashes: Dict[str, List[str]] = {}

        for cand in all_cands:
            phash = compute_phash(cand.crop) if cand.crop is not None else ""
            if self._dedup > 0 and phash:
                hashes = global_hashes.setdefault(cand.label, [])
                if any(_hamming_distance_hex(phash, h) <= self._dedup
                       for h in hashes):
                    rejected.append((cand, "duplicate"))
                    continue
                hashes.append(phash)
            if self._max_per_video is not None \
                    and len(accepted) >= self._max_per_video:
                rejected.append((cand, "ranked_out"))
                continue
            accepted.append(cand)
        return accepted, rejected


__all__ = ["ScoreRanker", "weakest_component"]
