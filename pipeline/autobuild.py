"""Automatic dataset builder — public API.

This module is a thin facade over the streaming engine in ``pipeline.builder``
so the ``AutoBuildConfig`` / ``autobuild`` entry point stays stable.  The
engine itself is threaded and streaming: frames are decoded in a reader thread,
quality-checked in the processor, and written to disk by an async writer —
never buffering the whole video in RAM.

Example
-------
::

    from pipeline.autobuild import AutoBuildConfig, autobuild

    config = AutoBuildConfig(dataset_root="dataset", label="hello")
    result = autobuild(["app/test_video.mp4"], config)      # streams
    queue = ReviewQueue("dataset")
    queue.stage(result)                                     # finalizes session
"""

from __future__ import annotations

from typing import Optional, Sequence

from pipeline.builder import (  # noqa: F401  (re-exported)
    AutoBuildConfig,
    BuildProgress,
    StageTimer,
    build,
)
from pipeline.video_ingest import ProcessResult  # noqa: F401


def autobuild(
    inputs: Sequence[str],
    config: AutoBuildConfig,
    *,
    session_id: Optional[str] = None,
    progress: Optional[BuildProgress] = None,
) -> ProcessResult:
    """Run the streaming automatic dataset builder over ``inputs``.

    ``inputs`` may be local MP4 paths, globs or YouTube URLs (mixed).  Nothing
    is committed to ``dataset/<label>/`` here — accepted crops are written
    incrementally to ``dataset/_pending/<session>/crops/`` and the returned
    :class:`ProcessResult` references them by file.  Finalize with
    ``pipeline.review.ReviewQueue.stage`` (reads the crops from disk), then
    ``commit`` when the preview looks right.

    ``progress`` (optional) is polled by the UI for a live progress bar,
    preview image and per-stage timings; processing never blocks the caller
    when it is run inside a worker thread.
    """
    return build(inputs, config, session_id=session_id, progress=progress)


__all__ = ["AutoBuildConfig", "BuildProgress", "StageTimer", "autobuild", "ProcessResult"]
