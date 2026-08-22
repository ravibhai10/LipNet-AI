"""Process-wide caches shared across Auto Builder runs.

The single biggest startup cost of the builder is loading the MediaPipe
FaceLandmarker model (and, optionally, a Whisper model).  Rebuild it **once per
process** instead of once per build, and reuse the YouTube download list across
runs so a URL that was already fetched is not fetched again.

``video_cache_key`` + the per-key session directory give the *previously
processed videos* cache: a video that was already built with the same config is
not re-decoded; its already-written pending session is reused verbatim.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Dict, List, Optional

from training.utils import log

# ---------------------------------------------------------------------------
# Model singletons (process-wide)
# ---------------------------------------------------------------------------

_LOCK = threading.Lock()
_LANDMARKERS: Dict[int, object] = {}      # num_faces -> LargestFaceLandmarker
_TRANSCRIBER: Optional[object] = None


def get_landmarker(num_faces: int = 5):
    """Return the process-wide cached ``LargestFaceLandmarker`` instance."""
    num_faces = max(1, int(num_faces))
    with _LOCK:
        cached = _LANDMARKERS.get(num_faces)
        if cached is not None:
            return cached
        from pipeline.face_tracking import LargestFaceLandmarker
        instance = LargestFaceLandmarker(num_faces=num_faces)
        _LANDMARKERS[num_faces] = instance
        return instance


def close_all_landmarkers() -> None:
    """Close every cached landmarker (call at process shutdown if desired)."""
    with _LOCK:
        for inst in _LANDMARKERS.values():
            try:
                inst.close()
            except Exception:  # noqa: BLE001
                pass
        _LANDMARKERS.clear()


def get_transcriber():
    """Return the process-wide cached ``Transcriber`` (lazy, may be unavailable)."""
    global _TRANSCRIBER
    with _LOCK:
        if _TRANSCRIBER is None:
            from pipeline.transcript import Transcriber
            _TRANSCRIBER = Transcriber()
        return _TRANSCRIBER


# ---------------------------------------------------------------------------
# YouTube download index
# ---------------------------------------------------------------------------

def _index_path(download_dir: Path) -> Path:
    return Path(download_dir) / ".download_index.json"


def load_youtube_index(download_dir: Optional[Path]) -> Dict[str, str]:
    """url -> cached filename, from ``<download_dir>/.download_index.json``."""
    if download_dir is None:
        return {}
    p = _index_path(download_dir)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_youtube_index(download_dir: Path, index: Dict[str, str]) -> None:
    try:
        Path(download_dir).mkdir(parents=True, exist_ok=True)
        _index_path(download_dir).write_text(
            json.dumps(index, indent=2), encoding="utf-8")
    except OSError as exc:  # noqa: BLE001
        log.warning("Could not write YouTube download index: %s", exc)


def _url_key(url: str) -> str:
    return hashlib.sha1(url.strip().encode("utf-8", "ignore")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Previously-processed video cache
# ---------------------------------------------------------------------------

def config_signature(config) -> str:
    """Stable signature of the config knobs that change build output."""
    parts = [
        str(getattr(config, "label", "") or ""),
        str(getattr(config, "transcript", "") or ""),
        str(getattr(config, "transcribe", False)),
        str(getattr(config, "stride", 2)),
        str(getattr(config, "top_per_segment", 10)),
        str(getattr(config, "speech_gate", True)),
        str(getattr(config, "audio_vad", True)),
        str(getattr(config, "num_faces", 5)),
        str(getattr(config, "max_frames", 6000)),
        str(getattr(config, "dedup_distance", 3)),
    ]
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:12]


def video_cache_key(video: Path, config) -> str:
    """Content-addressed key: file stat + config signature.

    Reading a few KB from the start is enough for identity; the rest of the
    bytes are not read (avoids hashing multi-GB clips).
    """
    st = video.stat()
    # Sample the head of the file so a content change is caught even when
    # mtime/size are equal.
    head = b""
    try:
        with open(video, "rb") as fh:
            head = fh.read(65536)
    except OSError:  # noqa: BLE001
        pass
    raw = f"{video}|{st.st_size}|{int(st.st_mtime)}|{config_signature(config)}"
    return hashlib.sha1(raw.encode("utf-8") + head).hexdigest()[:20]


def cache_root(dataset_root: Path) -> Path:
    return Path(dataset_root) / "_pending" / "_cache"


__all__ = [
    "get_landmarker", "close_all_landmarkers", "get_transcriber",
    "load_youtube_index", "save_youtube_index", "_url_key",
    "config_signature", "video_cache_key", "cache_root",
]
