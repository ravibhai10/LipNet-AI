"""Production-grade prediction stabiliser and pipeline state machine.

Design
------
1.  **Rolling buffer** of the last 10 (prediction, confidence) pairs.
2.  **Confidence gate**: predictions below ``MIN_CONFIDENCE`` are excluded
    from both the weighted vote and the consecutive-match check.
3.  **Weighted majority vote**: each prediction's vote is weighted by its
    confidence.  The label with the highest total weight wins.
4.  **Consecutive-match confirmation**: the winning label must appear as
    the top-3 of the last 3 high-confidence predictions *and* the mean
    confidence of those 3 must exceed ``MIN_CONFIDENCE``.
5.  **Freeze on confirm**: once confirmed the prediction is locked and
    never changes until ``reset()``.  The screen never flickers between
    different labels.

Display states
--------------
- Before confirmation: ``"Processing…"``
- After confirmation: the locked prediction (never changes)
- ``is_stable`` flag drives the pipeline state machine
  (``COMPLETE`` when stable, ``PROCESSING`` otherwise).
"""

from __future__ import annotations

from collections import Counter, deque
from enum import Enum
from typing import Optional, Tuple


# ── Confidence threshold ─────────────────────────────────────────────────
MIN_CONFIDENCE: float = 0.90


class PipelineState(Enum):
    """Lifecycle of a single live prediction."""

    IDLE = "Idle"
    RECORDING = "Recording…"
    PROCESSING = "Processing…"
    COMPLETE = "Prediction Complete"
    NO_FACE = "No face detected"


STATE_COLORS: dict[PipelineState, str] = {
    PipelineState.IDLE: "#64748B",
    PipelineState.RECORDING: "#F59E0B",
    PipelineState.PROCESSING: "#2563EB",
    PipelineState.COMPLETE: "#22C55E",
    PipelineState.NO_FACE: "#E11D48",
}


# ═══════════════════════════════════════════════════════════════════════════
#  UtteranceStabilizer — one update per spoken word (utterance path)
# ═══════════════════════════════════════════════════════════════════════════

class UtteranceStabilizer:
    """Smooths a stream of *utterance-level* predictions (one per spoken word).

    Each word produces a single ``(label, confidence)`` from the mean of the
    75-frame probabilities.  This stabilizer then:

    1. **Rejects low-confidence** predictions (< ``min_confidence``) — they
       never vote and are reported back as ``low_confidence=True`` so the UI
       can show "repeat the word".
    2. **Confidence-weighted majority vote** across a rolling window of recent
       words — the label with the most total confidence wins.
    3. **Stable prediction filter** — a winner is only confirmed once it has
       appeared ``confirm_required`` times in the window, so a single
       misclassification never flips the display.
    4. Not sticky: unlike :class:`PredictionStabilizer` this does *not* freeze
       permanently — the next word can change the vote.
    """

    def __init__(
        self,
        window: int = 6,
        min_confidence: float = 0.55,
        confirm_required: int = 2,
    ) -> None:
        self._window: deque[Tuple[str, float]] = deque(maxlen=window)
        self._min_confidence = min_confidence
        self._confirm_required = confirm_required

    def update(
        self, prediction: str, confidence: float,
    ) -> Tuple[Optional[str], float, bool, bool]:
        """Feed one utterance prediction.

        Returns ``(display, display_confidence, is_stable, low_confidence)``:
        - ``low_confidence`` True when the utterance was below threshold.
        - ``is_stable`` True when the winner has enough votes to display.
        - ``display`` is None unless stable.
        """
        label = (prediction or "").strip()
        conf = float(confidence or 0.0)

        if not label or conf < self._min_confidence:
            # Rejected utterance — never enters the voting window, so it can
            # neither win the vote nor count towards confirmation.
            return None, 0.0, False, True  # low confidence — don't vote

        self._window.append((label, conf))

        # Weighted majority vote
        scores: dict[str, float] = {}
        for lbl, c in self._window:
            if c >= self._min_confidence:
                scores[lbl] = scores.get(lbl, 0.0) + c
        if not scores:
            return None, 0.0, False, False

        winner = max(scores, key=scores.get)
        winner_weight = scores[winner]
        display_conf = winner_weight / sum(scores.values())

        # Stable filter: winner must be confirmed ``confirm_required`` times.
        winner_count = sum(1 for lbl, _ in self._window if lbl == winner)
        is_stable = winner_count >= self._confirm_required

        if not is_stable:
            return None, 0.0, False, False
        return winner, display_conf, True, False

    def reset(self) -> None:
        self._window.clear()


# ═══════════════════════════════════════════════════════════════════════════
#  PredictionStabilizer
# ═══════════════════════════════════════════════════════════════════════════

class PredictionStabilizer:
    """Rolling-buffer + weighted-vote + consecutive-match stabiliser.

    Parameters
    ----------
    buffer_size : int
        Maximum number of recent predictions kept for voting (default 10).
    consecutive_required : int
        How many of the last N predictions must be the same label before
        confirmation (default 3 of 3).
    min_confidence : float
        Predictions below this confidence are ignored entirely (default 0.90).
    """

    def __init__(
        self,
        buffer_size: int = 10,
        consecutive_required: int = 3,
        min_confidence: float = MIN_CONFIDENCE,
        # Legacy API — ignored, kept so existing callers don't break.
        smooth_window: int = 7,
        stable_required: int = 3,
    ) -> None:
        self._buffer_size = buffer_size
        self._consecutive_required = consecutive_required
        self._min_confidence = min_confidence

        self._buffer: deque[Tuple[str, float]] = deque(maxlen=buffer_size)
        self._confirmed_prediction: Optional[str] = None
        self._confirmed_confidence: float = 0.0
        self._is_confirmed: bool = False

    # ── public API ──────────────────────────────────────────────────────

    def update(
        self, prediction: str, confidence: float,
    ) -> Tuple[Optional[str], float, bool]:
        """Feed one raw prediction; return ``(display, confidence, is_stable)``.

        Returns
        -------
        display : str or None
            The prediction to show.  ``None`` means "Processing…".
        confidence : float
            Averaged confidence of the winning vote.
        is_stable : bool
            ``True`` once the prediction has been confirmed and frozen.
        """
        label = (prediction or "").strip()
        if not label:
            return self._display()

        # 1. Add to rolling buffer
        self._buffer.append((label, float(confidence)))

        # 2. If already confirmed, nothing changes
        if self._is_confirmed:
            return self._display()

        # 3. Check consecutive-match among last 3 high-confidence predictions
        if self._check_consecutive():
            self._is_confirmed = True
            return self._display()

        return self._display()

    def reset(self) -> None:
        """Clear all state — call between sessions or after user resets."""
        self._buffer.clear()
        self._confirmed_prediction = None
        self._confirmed_confidence = 0.0
        self._is_confirmed = False

    # ── internals ───────────────────────────────────────────────────────

    def _display(self) -> Tuple[Optional[str], float, bool]:
        """Current display values."""
        if self._is_confirmed:
            return self._confirmed_prediction, self._confirmed_confidence, True
        return None, 0.0, False

    def _high_confidence_entries(self) -> list[Tuple[str, float]]:
        """Return buffer entries that meet the confidence threshold."""
        return [
            (label, conf)
            for label, conf in self._buffer
            if conf >= self._min_confidence
        ]

    def _check_consecutive(self) -> bool:
        """True when the last 3 high-confidence predictions are identical.

        Also requires their mean confidence to exceed ``_min_confidence``.
        """
        hc = self._high_confidence_entries()
        if len(hc) < self._consecutive_required:
            return False
        last_n = hc[-self._consecutive_required:]
        labels = {label for label, _ in last_n}
        if len(labels) != 1:
            return False
        mean_conf = sum(c for _, c in last_n) / len(last_n)
        if mean_conf < self._min_confidence:
            return False
        # The winning label is confirmed
        self._confirmed_prediction = last_n[0][0]
        self._confirmed_confidence = mean_conf
        return True

    def _weighted_vote(self) -> Tuple[Optional[str], float]:
        """Confidence-weighted majority vote over the full buffer.

        Low-confidence entries are excluded.  Returns ``(label, avg_conf)``
        or ``(None, 0.0)`` when no high-confidence entries exist.
        """
        hc = self._high_confidence_entries()
        if not hc:
            return None, 0.0

        weights: dict[str, float] = {}
        conf_sums: dict[str, float] = {}
        for label, conf in hc:
            weights[label] = weights.get(label, 0.0) + conf
            conf_sums[label] = conf_sums.get(label, 0.0) + conf

        winner = max(weights, key=weights.get)
        avg_conf = conf_sums[winner] / max(1, len([
            l for l, _ in hc if l == winner
        ]))
        return winner, avg_conf

    # Legacy property for backward compat with any code that reads .displayed
    @property
    def displayed(self) -> Optional[str]:
        return self._confirmed_prediction


# ═══════════════════════════════════════════════════════════════════════════
#  Backward-compatible aliases (unused by new pipeline but kept for safety)
# ═══════════════════════════════════════════════════════════════════════════

class PredictionSmoother:
    """Legacy smoother — kept for import compatibility only."""

    def __init__(self, window: int = 7, require_majority: bool = True) -> None:
        self._window = max(1, window)
        self._predictions: deque[Tuple[str, float]] = deque(maxlen=window)

    def update(self, prediction: str, confidence: float) -> Optional[Tuple[str, float]]:
        label = prediction.strip()
        if not label:
            return None
        self._predictions.append((label, float(confidence)))
        if len(self._predictions) < self._window:
            return None
        counts: Counter[str] = Counter(l for l, _ in self._predictions)
        winner, n = counts.most_common(1)[0]
        if n * 2 <= len(self._predictions):
            return None
        votes = [c for l, c in self._predictions if l == winner]
        return winner, sum(votes) / len(votes)

    def reset(self) -> None:
        self._predictions.clear()


class StablePredictionFilter:
    """Legacy filter — kept for import compatibility only."""

    def __init__(self, required: int = 3) -> None:
        self._required = required
        self._candidate: Optional[str] = None
        self._streak = 0
        self._displayed: Optional[str] = None

    def update(self, candidate: Optional[Tuple[str, float]]) -> Tuple[Optional[str], float, bool]:
        if candidate is None:
            self._candidate = None
            self._streak = 0
            return None, 0.0, False
        label, conf = candidate
        if label == self._candidate:
            self._streak += 1
        else:
            self._candidate = label
            self._streak = 1
        if self._streak >= self._required:
            self._displayed = label
            return label, conf, True
        return None, 0.0, False

    def reset(self) -> None:
        self._candidate = None
        self._streak = 0
        self._displayed = None


# ═══════════════════════════════════════════════════════════════════════════
#  Pipeline state helpers
# ═══════════════════════════════════════════════════════════════════════════

def state_for(has_face: bool, is_recording: bool, display: Optional[str],
              is_stable: bool) -> PipelineState:
    """Map pipeline conditions to a PipelineState.

    ``is_stable=True`` with a display value means a prediction has been
    confirmed and frozen — the pipeline is in COMPLETE state.
    """
    if not has_face:
        return PipelineState.NO_FACE
    if is_recording:
        return PipelineState.RECORDING
    if is_stable and display is not None:
        return PipelineState.COMPLETE
    if display is None:
        return PipelineState.PROCESSING
    return PipelineState.IDLE


def state_badge_html(state: PipelineState) -> str:
    """Coloured state badge for ``st.markdown``."""
    color = STATE_COLORS.get(state, "#64748B")
    return (
        f'<span style="display:inline-block;padding:5px 14px;border-radius:100px;'
        f'background:{color}22;border:1px solid {color}55;color:{color};'
        f'font-weight:600;font-size:0.8rem;">● {state.value}</span>'
    )


__all__ = [
    "MIN_CONFIDENCE",
    "PipelineState",
    "PredictionSmoother",
    "PredictionStabilizer",
    "STATE_COLORS",
    "StablePredictionFilter",
    "state_badge_html",
    "state_for",
]
