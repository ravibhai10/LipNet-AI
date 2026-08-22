"""Transcript parsing and label assignment for the automatic dataset builder.

When a transcript is available, the builder labels every accepted crop with the
word that is being spoken at its timestamp, so frames land in the correct
``dataset/<word>/`` folder with no human labelling.

Transcript sources
------------------
1. **Subtitle file** (SRT / VTT) — parsed with a small built-in parser (no
   ``pysubs2`` dependency).  Subtitle cues usually carry line-level timestamps
   only, so the line duration is distributed across its words proportional to
   character length.
2. **Whisper** — if ``faster-whisper`` is installed it is used automatically
   to transcribe the video and produce (nearly) word-accurate timestamps.

With neither, the caller falls back to a single user-supplied label for the
whole clip.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

from training.utils import log

_TIMESTAMP_RE = re.compile(
    r"(?:(\d+):)?(\d{1,2}):(\d{2})[,.](\d{3})"
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class TranscriptEntry:
    """One subtitle cue: text over a time interval."""

    text: str
    start_s: float
    end_s: float


@dataclass
class Word:
    """A single word with a start/end time in seconds."""

    text: str
    start_s: float
    end_s: float


# ---------------------------------------------------------------------------
# Timestamp / text helpers
# ---------------------------------------------------------------------------

def _parse_ts(token: str) -> Optional[float]:
    match = _TIMESTAMP_RE.search(token)
    if not match:
        return None
    hours = int(match.group(1)) if match.group(1) else 0
    minutes = int(match.group(2))
    seconds = int(match.group(3))
    millis = int(match.group(4))
    return hours * 3600.0 + minutes * 60.0 + seconds + millis / 1000.0


def _normalize_text(text: str) -> str:
    lines = [ln.strip() for ln in text.replace("\r\n", "\n").split("\n")]
    return " ".join(ln for ln in lines if ln)


def normalize_word(text: str) -> str:
    """Lowercase alphanumeric label for a word ('' when not a real word)."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def _tokenize_words(text: str) -> List[str]:
    tokens = re.findall(r"[A-Za-z0-9'’\-]+", text)
    return [t for t in tokens if re.search(r"[A-Za-z0-9]", t)]


def _distribute(words: List[str], start_s: float, end_s: float) -> List[Word]:
    """Spread ``words`` across ``[start_s, end_s]`` by character length."""
    if not words:
        return []
    duration = max(0.0, end_s - start_s)
    total = sum(len(w) + 1 for w in words)
    out: List[Word] = []
    t = start_s
    for w in words:
        span = duration * (len(w) + 1) / total if total else 0.0
        out.append(Word(text=w, start_s=t, end_s=t + span))
        t += span
    return out


# ---------------------------------------------------------------------------
# Subtitle parsing
# ---------------------------------------------------------------------------

def parse_srt(text: str) -> List[TranscriptEntry]:
    """Parse SubRip text into a list of :class:`TranscriptEntry`."""
    entries: List[TranscriptEntry] = []
    current: List[str] = []
    timestamp: Optional[Tuple[float, float]] = None

    def flush() -> None:
        nonlocal current, timestamp
        if timestamp is not None and current:
            body = _normalize_text("\n".join(current))
            if body:
                entries.append(TranscriptEntry(text=body, start_s=timestamp[0], end_s=timestamp[1]))
        current = []
        timestamp = None

    for raw in text.replace("\r\n", "\n").split("\n"):
        line = raw.strip()
        if not line:
            flush()
            continue
        if "-->" in line:
            parts = line.split("-->")
            start = _parse_ts(parts[0])
            end = _parse_ts(parts[1]) if len(parts) > 1 else None
            if start is not None and end is not None:
                flush()
                timestamp = (start, end)
            continue
        if line.isdigit():  # SRT cue index
            continue
        if timestamp is not None:
            current.append(line)
    flush()
    return entries


def parse_vtt(text: str) -> List[TranscriptEntry]:
    """Parse WebVTT text into a list of :class:`TranscriptEntry`."""
    entries: List[TranscriptEntry] = []
    current: List[str] = []
    timestamp: Optional[Tuple[float, float]] = None

    def flush() -> None:
        nonlocal current, timestamp
        if timestamp is not None and current:
            body = _normalize_text("\n".join(current))
            if body:
                entries.append(TranscriptEntry(text=body, start_s=timestamp[0], end_s=timestamp[1]))
        current = []
        timestamp = None

    for raw in text.replace("\r\n", "\n").split("\n"):
        line = raw.strip()
        if not line:
            flush()
            continue
        if "-->" in line:
            parts = line.split("-->")
            start = _parse_ts(parts[0])
            end = _parse_ts(parts[1]) if len(parts) > 1 else None
            if start is not None and end is not None:
                flush()
                timestamp = (start, end)
            continue
        if line.lower() in ("webvtt", "webvtt file") or line.startswith(("WEBVTT", "STYLE", "NOTE")):
            continue
        if timestamp is not None:
            current.append(line)
    flush()
    return entries


def parse_transcript_text(text: str, fmt: str) -> List[TranscriptEntry]:
    """Parse transcript content for the given format (``srt`` or ``vtt``)."""
    fmt = (fmt or "").lower().lstrip(".")
    if fmt in ("srt",):
        return parse_srt(text)
    if fmt in ("vtt", "webvtt"):
        return parse_vtt(text)
    # Auto-detect by content.
    first = text.strip()[:64]
    if "WEBVTT" in first:
        return parse_vtt(text)
    return parse_srt(text)


def load_transcript(path: Path) -> List[TranscriptEntry]:
    """Load a transcript file (SRT or VTT) from disk."""
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    return parse_transcript_text(text, p.suffix)


# ---------------------------------------------------------------------------
# Word timeline + label lookup
# ---------------------------------------------------------------------------

def word_timeline(entries: Iterable[TranscriptEntry]) -> List[Word]:
    """Flatten subtitle cues into a chronologically ordered word timeline."""
    words: List[Word] = []
    for entry in entries:
        tokens = _tokenize_words(entry.text)
        words.extend(_distribute(tokens, entry.start_s, entry.end_s))
    return words


def label_for_time(timeline: Sequence[Word], t: float) -> Optional[str]:
    """Return the normalized word active at time ``t``, or ``None`` in a gap."""
    for word in timeline:
        if word.start_s <= t < word.end_s:
            label = normalize_word(word.text)
            return label if label else None
    return None


# ---------------------------------------------------------------------------
# Whisper transcription (best-effort)
# ---------------------------------------------------------------------------

class Transcriber:
    """Optional ``faster-whisper``-backed transcriber.

    Inert unless ``faster_whisper`` is installed; the builder checks
    :attr:`available` and falls back to a single label otherwise.
    """

    def __init__(self, model_size: str = "small.en", device: str = "cpu",
                 compute_type: str = "int8") -> None:
        self._model = None
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type

    @property
    def available(self) -> bool:
        try:
            import faster_whisper  # noqa: F401
            return True
        except ImportError:
            return False

    def transcribe(self, video_path: Path, language: Optional[str] = None) -> List[Word]:
        """Transcribe a video and return a word-level timeline."""
        if not self.available:
            raise RuntimeError(
                "faster-whisper is not installed. Install it with: pip install faster-whisper"
            )
        if self._model is None:
            from faster_whisper import WhisperModel
            self._model = WhisperModel(self.model_size, device=self.device,
                                       compute_type=self.compute_type)

        segments, _info = self._model.transcribe(
            str(video_path), language=language, word_timestamps=True
        )
        words: List[Word] = []
        for segment in segments:
            if getattr(segment, "words", None):
                for w in segment.words:
                    words.append(Word(text=w.word, start_s=float(w.start), end_s=float(w.end)))
            else:
                words.extend(_distribute(_tokenize_words(segment.text),
                                         float(segment.start), float(segment.end)))
        words.sort(key=lambda w: (w.start_s, w.end_s))
        return words


__all__ = [
    "Transcriber",
    "TranscriptEntry",
    "Word",
    "label_for_time",
    "load_transcript",
    "normalize_word",
    "parse_srt",
    "parse_transcript_text",
    "parse_vtt",
    "word_timeline",
]
