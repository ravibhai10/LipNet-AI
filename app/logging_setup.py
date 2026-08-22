"""Professional application logging.

Provides a single rotating file logger (``logs/app.log``), console output, and
an in-memory ring buffer that the Streamlit UI can render as a live log panel.
Loggers are organised by component: ``mediapipe``, ``inference``, ``gpu``,
``prediction``, ``quality``, and the root ``lipnetai``.

Call :func:`get_logger` from any module; the handlers are installed once per
process. This also fixes the historical ``log`` ``NameError`` in the webcam
profiler (the previous code referenced an undefined module-level ``log``).
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
from collections import deque
from pathlib import Path
from threading import Lock

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_FILE = LOG_DIR / "app.log"
LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-12s | %(message)s"
MAX_LOG_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB per file
BACKUP_COUNT = 5
RING_BUFFER_LINES = 250


class _RingBufferHandler(logging.Handler):
    """Keep the most recent log lines in memory for the UI live-log panel."""

    def __init__(self, capacity: int = RING_BUFFER_LINES) -> None:
        super().__init__()
        self._lines: deque[str] = deque(maxlen=capacity)
        self._lock = Lock()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            line = self.format(record)
        except Exception:  # formatting must never break logging
            line = record.getMessage()
        with self._lock:
            self._lines.append(line)

    def snapshot(self) -> list[str]:
        with self._lock:
            return list(self._lines)


_ring_handler = _RingBufferHandler()
_ring_handler.setFormatter(logging.Formatter(LOG_FORMAT))

_initialized = False
_init_lock = Lock()


def _ensure_handlers() -> None:
    """Attach file + console + ring-buffer handlers to the root logger once."""
    global _initialized
    with _init_lock:
        if _initialized:
            return
        LOG_DIR.mkdir(parents=True, exist_ok=True)

        root = logging.getLogger("lipnetai")
        root.setLevel(logging.INFO)
        root.propagate = False

        if not any(isinstance(h, logging.handlers.RotatingFileHandler) for h in root.handlers):
            file_handler = logging.handlers.RotatingFileHandler(
                LOG_FILE, maxBytes=MAX_LOG_FILE_BYTES, backupCount=BACKUP_COUNT, encoding="utf-8"
            )
            file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
            root.addHandler(file_handler)

        if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.handlers.RotatingFileHandler) for h in root.handlers):
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(logging.Formatter(LOG_FORMAT))
            root.addHandler(console_handler)

        if not any(isinstance(h, _RingBufferHandler) for h in root.handlers):
            root.addHandler(_ring_handler)

        _initialized = True


def get_logger(name: str = "lipnetai") -> logging.Logger:
    """Return a logger for the given component under the ``lipnetai`` namespace."""
    _ensure_handlers()
    return logging.getLogger(f"lipnetai.{name}" if name != "lipnetai" else "lipnetai")


def get_live_log_lines(count: int = 60) -> list[str]:
    """Return the most recent log lines for the UI, newest last."""
    lines = _ring_handler.snapshot()
    return lines[-count:] if count else lines


__all__ = ["LOG_DIR", "LOG_FILE", "get_live_log_lines", "get_logger"]
