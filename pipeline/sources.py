"""Input resolution and YouTube download for the automatic dataset builder.

The auto builder accepts local video files (any format OpenCV / PyAV can read)
and YouTube URLs.  This module turns a mixed list into a list of local video
paths:

- Local files and glob patterns are used as-is.
- YouTube URLs are downloaded with ``yt-dlp`` into a cache directory and
  reused across runs (keyed by URL), so re-running the builder never
  re-downloads a clip that is already cached.

Download strategy
-----------------
``yt-dlp`` normally merges separate best-video + best-audio streams with
ffmpeg.  ffmpeg is often absent on this machine, so the preferred format is a
single self-contained ``mp4`` file when one is offered; when the merger is
available (``shutil.which("ffmpeg")``) the higher-quality merge format is used
instead.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Union

import av

from training.utils import log

_DEFAULT_HEIGHT = 720
_CACHE_DIRNAME = "videos"


# ---------------------------------------------------------------------------
# Detection helpers
# ---------------------------------------------------------------------------

def is_youtube_url(value: str) -> bool:
    """Return True when ``value`` looks like a YouTube URL."""
    lowered = value.strip().lower()
    return "youtube.com/watch" in lowered or "youtu.be/" in lowered


def _url_key(url: str) -> str:
    """Stable short hash used for the download cache filename."""
    return hashlib.sha1(url.strip().encode("utf-8")).hexdigest()[:12]


def _has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


# ---------------------------------------------------------------------------
# YouTube download
# ---------------------------------------------------------------------------

def download_youtube(
    url: str,
    dest_dir: Optional[Union[str, Path]] = None,
    height: int = _DEFAULT_HEIGHT,
    force: bool = False,
    progress: Optional[Callable[[float], None]] = None,
) -> Path:
    """Download a YouTube video to ``dest_dir`` and return the local path.

    ``progress`` (optional) is called with a 0-1 fraction as bytes arrive, so
    callers can drive a live download progress bar without blocking.

    Raises
    ------
    ImportError
        When ``yt_dlp`` is not installed.
    RuntimeError
        When the download fails or the result is not a readable video.
    """
    try:
        import yt_dlp  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - env check
        raise ImportError(
            "yt-dlp is required to download YouTube videos. Install it with: "
            "pip install yt-dlp"
        ) from exc

    dest = Path(dest_dir) if dest_dir else Path(_CACHE_DIRNAME)
    dest.mkdir(parents=True, exist_ok=True)
    cached = dest / f"auto_{_url_key(url)}.mp4"
    if cached.exists() and not force:
        try:
            with av.open(str(cached)) as probe:
                if probe.streams.video:
                    log.info("Reusing cached download %s for %s", cached.name, url)
                    return cached
        except Exception:  # noqa: BLE001
            log.warning("Cached download %s unreadable; re-downloading.", cached.name)

    if _has_ffmpeg():
        fmt = f"bv*[height<={height}][ext=mp4]+ba[ext=m4a]/b[ext=mp4]/best"
    else:
        # No ffmpeg: request a single file that already contains audio+video.
        fmt = "mp4/best"

    def _hook(d: Dict[str, Any]) -> None:
        if progress is None:
            return
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            done = d.get("downloaded_bytes") or 0
            if total > 0:
                progress(min(1.0, done / total))

    ydl_opts = {
        "format": fmt,
        "outtmpl": str(dest / f"auto_{_url_key(url)}.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "merge_output_format": "mp4",
        "progress_hooks": [_hook],
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            if not info:
                raise RuntimeError(f"yt-dlp returned no info for {url}")
            # yt-dlp may write a different extension than we guessed.
            downloaded = Path(ydl.prepare_filename(info))
            if not downloaded.exists():
                # Fall back to whatever mp4 was produced.
                candidates = sorted(dest.glob(f"auto_{_url_key(url)}.*"))
                if candidates:
                    downloaded = candidates[0]
                else:
                    raise RuntimeError(f"No file downloaded for {url}")
            if downloaded.suffix.lower() != ".mp4":
                final = downloaded.with_suffix(".mp4")
                if not final.exists():
                    final = downloaded
            else:
                final = downloaded
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"YouTube download failed for {url}: {exc}") from exc

    # Validate the result.
    try:
        with av.open(str(final)) as probe:
            if not probe.streams.video:
                raise RuntimeError(f"Downloaded file has no video stream: {final}")
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Downloaded file is not a readable video: {final}: {exc}") from exc

    log.info("Downloaded %s -> %s", url, final)
    return final


# ---------------------------------------------------------------------------
# Input resolution
# ---------------------------------------------------------------------------

def resolve_inputs(
    inputs: Iterable[str],
    *,
    download_dir: Optional[Union[str, Path]] = None,
    force_download: bool = False,
    project_root: Optional[Path] = None,
    on_download: Optional[Callable[[str, float], None]] = None,
) -> List[Path]:
    """Resolve a mixed list of file paths / globs / YouTube URLs to local files.

    Returns a list of absolute local video paths, in input order.  Missing
    local files and failed downloads are logged and skipped (never fatal for
    the whole batch).  ``on_download`` (optional) is called as ``(url, frac)``
    while a URL downloads so callers can show a live progress bar.
    """
    root = Path(project_root) if project_root is not None else Path.cwd()
    resolved: List[Path] = []
    for raw in inputs:
        value = str(raw).strip()
        if not value:
            continue
        if is_youtube_url(value):
            try:
                path = download_youtube(
                    value,
                    dest_dir=download_dir,
                    force=force_download,
                    progress=(lambda frac, _url=value: on_download(_url, frac))
                    if on_download is not None else None,
                )
            except (ImportError, RuntimeError) as exc:
                log.error("Skipping %s: %s", value, exc)
                continue
            resolved.append(path.resolve())
            continue

        # Local path or glob (relative to project root).
        if any(ch in value for ch in "*?["):
            matches = sorted(root.glob(value))
            if not matches:
                log.warning("No files matched glob: %s", value)
            for m in matches:
                if m.is_file():
                    resolved.append(m.resolve())
            continue

        p = Path(value)
        if not p.is_absolute():
            p = root / p
        if p.exists() and p.is_file():
            resolved.append(p.resolve())
        else:
            log.error("Input file does not exist: %s", value)
    return resolved


__all__ = [
    "download_youtube",
    "is_youtube_url",
    "resolve_inputs",
]
