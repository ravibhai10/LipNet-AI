"""Common utilities for the training pipeline.

Provides logging setup, directory management, timing, GPU monitoring,
and tensor-shape verification through every stage of the pipeline.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import numpy as np
import tensorflow as tf

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

class CompactFormatter(logging.Formatter):
    """Clean log format with level colours suitable for terminal output."""

    _COLOURS = {
        "DEBUG": "\033[36m",      # cyan
        "INFO": "\033[32m",       # green
        "WARNING": "\033[33m",    # yellow
        "ERROR": "\033[31m",      # red
        "CRITICAL": "\033[1;31m", # bold red
    }
    _RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        level = record.levelname
        colour = self._COLOURS.get(level, self._RESET)
        record.levelname = f"{colour}{level:<8}{self._RESET}"
        return super().format(record)


def setup_logging(name: str = "LipNet-Training", level: int = logging.INFO) -> logging.Logger:
    """Configure a logger that writes to stdout with a clean format.

    Parameters
    ----------
    name : str
        Logger name.
    level : int
        Logging level (default ``logging.INFO``).

    Returns
    -------
    logging.Logger
        Configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid duplicate handlers when re-initialised
    if logger.handlers:
        return logger

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    handler.setFormatter(
        CompactFormatter("%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
    )
    logger.addHandler(handler)
    return logger


log = setup_logging()


# ---------------------------------------------------------------------------
# Directory creation
# ---------------------------------------------------------------------------

def ensure_directories(paths: list[Path]) -> None:
    """Create every directory in ``paths`` that does not already exist."""
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Timer
# ---------------------------------------------------------------------------

class Timer:
    """Wall-clock timer with ETA estimation.

    Usage
    -----
    >>> timer = Timer(total_steps=100)
    >>> for step in range(100):
    ...     timer.tick(step + 1)          # updates elapsed & ETA
    ...     eta = timer.eta_str           # "00:05:23"
    ...     elapsed = timer.elapsed_str   # "00:02:17"
    """

    def __init__(self, total_steps: Optional[int] = None) -> None:
        self._start: float = time.monotonic()
        self._paused_duration: float = 0.0
        self._resume_time: Optional[float] = None
        self.total_steps: Optional[int] = total_steps

    @property
    def elapsed_seconds(self) -> float:
        """Seconds since the timer was started (excluding pauses)."""
        return time.monotonic() - self._start - self._paused_duration

    @property
    def elapsed_str(self) -> str:
        """Human-readable elapsed time."""
        return str(timedelta(seconds=int(self.elapsed_seconds)))

    @property
    def eta_str(self) -> str:
        """Human-readable ETA based on progress so far."""
        if self.total_steps is None or self._last_progress <= 0:
            return "N/A"
        remaining = self.total_steps - self._last_progress
        if remaining <= 0:
            return "00:00:00"
        rate = self.elapsed_seconds / max(self._last_progress, 1)
        eta = timedelta(seconds=int(rate * remaining))
        return str(eta)

    _last_progress: float = 0.0

    def tick(self, current_step: int) -> None:
        """Record progress at ``current_step``."""
        self._last_progress = float(current_step)

    def reset(self) -> None:
        """Reset the timer as if newly created."""
        self.__init__(total_steps=self.total_steps)


# ---------------------------------------------------------------------------
# GPU monitoring
# ---------------------------------------------------------------------------

class GPUInfo:
    """Read and display GPU utilisation.

    Uses ``nvidia-smi`` when available; otherwise reports "N/A".
    """

    @staticmethod
    def get_utilisation() -> str:
        """Return a short string like ``GPU 0: 78% | 7.2/8.0 GB``."""
        try:
            import subprocess
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                lines = result.stdout.strip().split("\n")
                parts = []
                for i, line in enumerate(lines):
                    cols = [c.strip() for c in line.split(",")]
                    if len(cols) >= 3:
                        parts.append(
                            f"GPU {i}: {cols[0]}% | {cols[1]}/{cols[2]} GB"
                        )
                return "  |  ".join(parts) if parts else "N/A"
        except Exception as exc:
            # Log the exception for debugging; do not silently swallow it.
            log.debug("nvidia-smi query failed: %s", exc)
        return "N/A"

    @staticmethod
    def get_device_details() -> str:
        """Return GPU model name or 'CPU only'."""
        gpus = tf.config.list_physical_devices("GPU")
        if not gpus:
            return "CPU only"
        details = []
        for gpu in gpus:
            details.append(gpu.name.replace("physical_device:", ""))
        return ", ".join(details)


# ---------------------------------------------------------------------------
# Tensor shape verifier
# ---------------------------------------------------------------------------

class TensorShapeVerifier:
    """Verify and log tensor shapes through the preprocessing pipeline.

    Each step registers an (operation_name, shape) pair. On mismatch the
    verifier logs a clear warning and raises ``ValueError`` for invalid
    shapes.
    """

    def __init__(self) -> None:
        self._steps: list[tuple[str, tuple[int, ...]]] = []
        self._log = logging.getLogger("ShapeVerifier")

    def record(self, operation: str, tensor: tf.Tensor) -> None:
        """Record the shape after ``operation``."""
        shape = tuple(tensor.shape.as_list()) if tensor.shape.dims else tuple(tensor.numpy().shape)
        self._steps.append((operation, shape))
        self._log.info("  [Shape] %-40s %s", operation, shape)

    def record_numpy(self, operation: str, array: np.ndarray) -> None:
        """Record shape of a NumPy array."""
        shape = tuple(array.shape)
        self._steps.append((operation, shape))
        self._log.info("  [Shape] %-40s %s", operation, shape)

    def verify(self, expected_shape: tuple[Optional[int], ...], operation: str) -> None:
        """Verify that the most recent shape matches ``expected_shape``.

        Any dimension set to ``None`` is treated as a wildcard.
        """
        if not self._steps:
            raise ValueError("No shapes recorded – call record() first.")
        _, actual = self._steps[-1]
        if len(actual) != len(expected_shape):
            raise ValueError(
                f"Shape mismatch after '{operation}': "
                f"expected {len(expected_shape)}D, got {len(actual)}D "
                f"(actual {actual})"
            )
        for dim_idx, (exp, act) in enumerate(zip(expected_shape, actual)):
            if exp is not None and act != exp:
                raise ValueError(
                    f"Shape mismatch after '{operation}' at dim {dim_idx}: "
                    f"expected {exp}, got {act} (full shape {actual})"
                )

    def print_summary(self) -> None:
        """Print the full shape trace in pipeline order."""
        self._log.info("=" * 70)
        self._log.info("  Tensor Shape Pipeline Trace")
        self._log.info("=" * 70)
        for op, shape in self._steps:
            self._log.info("  %-45s → %s", op, shape)
        self._log.info("=" * 70)

    def reset(self) -> None:
        self._steps.clear()


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------

def save_json(data: Any, path: Path, indent: int = 2) -> None:
    """Write ``data`` as pretty-printed JSON, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=indent, default=str), encoding="utf-8")


def load_json(path: Path) -> Any:
    """Load JSON from ``path``, returning ``None`` on failure."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


# ---------------------------------------------------------------------------
# File list helpers
# ---------------------------------------------------------------------------

def find_image_files(directory: Path, extensions: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp"})) -> list[Path]:
    """Return all image files in ``directory`` (non-recursive, sorted)."""
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    )
