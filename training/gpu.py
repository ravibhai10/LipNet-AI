"""GPU / TensorFlow environment setup shared by every trainer.

Centralises the four switches the production pipeline needs:

- **GPU acceleration** — enables memory growth so TF only claims what it needs,
  and reports how many GPUs are visible.
- **Mixed precision** — ``mixed_float16`` on GPU (matmul/conv in FP16, master
  weights in FP32).  Falls back to ``float32`` on CPU so CPU training is never
  silently slowed down by FP16 conversion overhead.
- **XLA** — JIT-compiles the computation graph via ``tf.config.optimizer.set_jit``.
- **Determinism / logging** — consistent seed + quiet TF logging.

GPU memory is queried directly from ``nvidia-smi`` so callers can record peak
usage per experiment without depending on TF's allocator.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from typing import Dict, Optional

import tensorflow as tf

_GPU_COUNT: Optional[int] = None


def setup_tf(
    enable_mixed_precision: bool = True,
    enable_xla: bool = True,
    seed: int = 42,
) -> int:
    """Configure TensorFlow once per process; returns the number of GPUs seen.

    Safe to call more than once (idempotent).  Call this before building any
    model so the global dtype policy is in place.
    """
    global _GPU_COUNT

    tf.keras.utils.set_random_seed(seed)
    gpus = tf.config.list_physical_devices("GPU")
    _GPU_COUNT = len(gpus)

    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:  # pragma: no cover - device already configured
            pass

    if gpus and enable_mixed_precision:
        # FP16 matmul/conv, FP32 master weights — requires a GPU.
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    else:
        tf.keras.mixed_precision.set_global_policy("float32")

    if enable_xla:
        # JIT-compile every tf.function in the graph.
        tf.config.optimizer.set_jit(True)

    return _GPU_COUNT


def gpu_count() -> int:
    """Number of visible GPUs (cached after the first :func:`setup_tf` call)."""
    if _GPU_COUNT is None:
        return len(tf.config.list_physical_devices("GPU"))
    return _GPU_COUNT


def is_gpu_available() -> bool:
    return gpu_count() > 0


def _run_nvidia_smi() -> Optional[str]:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def gpu_memory_mb() -> Dict[str, float]:
    """Return ``{"used_mb": …, "total_mb": …, "util_pct": …}`` for GPU 0."""
    out = _run_nvidia_smi()
    if not out:
        return {"used_mb": 0.0, "total_mb": 0.0, "util_pct": 0.0}
    try:
        used, total, util = [float(p) for p in out.splitlines()[0].split(",")]
        return {"used_mb": used, "total_mb": total, "util_pct": util}
    except (ValueError, IndexError):
        return {"used_mb": 0.0, "total_mb": 0.0, "util_pct": 0.0}


class GPUMemoryMonitor(tf.keras.callbacks.Callback):
    """Sample GPU memory used at a fixed cadence and keep the peak.

    Usable as a training callback (``on_epoch_end``) or a standalone sampler
    (``sample()``) for profiling runs.
    """

    def __init__(self, interval_seconds: float = 0.5) -> None:
        self._interval = interval_seconds
        self._peak_mb: float = 0.0
        self._baseline_mb: float = 0.0
        self._sampling = False
        self._last: Dict[str, float] = {"used_mb": 0.0, "total_mb": 0.0, "util_pct": 0.0}

    def reset(self, baseline_mb: Optional[float] = None) -> None:
        self._peak_mb = 0.0
        if baseline_mb is not None:
            self._baseline_mb = baseline_mb
        else:
            self._baseline_mb = gpu_memory_mb()["used_mb"]

    def sample(self) -> float:
        info = gpu_memory_mb()
        self._last = info
        if info["used_mb"] > self._peak_mb:
            self._peak_mb = info["used_mb"]
        return info["used_mb"]

    def peak_delta_mb(self) -> float:
        """Peak GPU memory minus the baseline (i.e. memory this run used)."""
        return max(0.0, self._peak_mb - self._baseline_mb)

    # ── callback interface ──────────────────────────────────────────────

    def on_epoch_begin(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
        self.sample()

    def on_epoch_end(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
        self.sample()

    def on_train_end(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
        self.sample()


def latency_ms(fn, repeats: int = 1) -> float:
    """Warm-up + timed mean latency (ms) of ``fn`` on the active device."""
    fn()  # warm-up (compiles XLA graph, allocates memory)
    times: list[float] = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return sum(times) / len(times)


__all__ = [
    "setup_tf",
    "gpu_count",
    "is_gpu_available",
    "gpu_memory_mb",
    "GPUMemoryMonitor",
    "latency_ms",
]
