"""Performance instrumentation: FPS counters, stage latency profiler, system
telemetry and an inference pipeline timeline.

Thread-safety: every public ``record``/``sample``/``snapshot`` method is guarded
so the module is safe to call from the WebRTC callback thread, the MediaPipe
thread and the inference thread concurrently.

Stage names used by the latency profiler::

    frame_capture, mediapipe_detect, mouth_crop, preprocess,
    conv3d, bilstm, softmax, total_inference
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from threading import Lock
from typing import Optional

import psutil

from logging_setup import get_logger

log = get_logger("performance")

STAGES = (
    "frame_capture",
    "mediapipe_detect",
    "mouth_crop",
    "preprocess",
    "conv3d",
    "bilstm",
    "softmax",
    "total_inference",
)

TIMELINE_STEPS = (
    "Frame Capture",
    "MediaPipe",
    "Crop",
    "Resize",
    "Normalization",
    "Conv3D",
    "BiLSTM",
    "Softmax",
    "Prediction",
)


class TimingStats:
    """Rolling-window statistics for a single timed operation (ms, in seconds)."""

    def __init__(self, window: int = 300) -> None:
        self._samples: deque[float] = deque(maxlen=window)
        self._total: float = 0.0
        self._lock = Lock()
        self._current: float = 0.0

    def record(self, seconds: float) -> None:
        with self._lock:
            self._current = seconds
            self._samples.append(seconds)
            self._total += seconds
            if len(self._samples) > self._samples.maxlen:
                self._total -= self._samples.popleft()

    @property
    def current_ms(self) -> float:
        with self._lock:
            return self._current * 1000.0

    def snapshot_ms(self) -> dict[str, float]:
        """Return {mean_ms, min_ms, max_ms, current_ms, count} for the window."""
        with self._lock:
            count = len(self._samples)
            total = self._total
            samples = self._samples
        if count == 0:
            return {"mean_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0, "current_ms": 0.0, "count": 0}
        return {
            "mean_ms": total / count * 1000.0,
            "min_ms": min(samples) * 1000.0,
            "max_ms": max(samples) * 1000.0,
            "current_ms": self.current_ms,
            "count": count,
        }

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._samples)


class FpsCounter:
    """FPS tracker: camera / inference / render, with rolling average and worst.

    ``record_interval(seconds)`` records the wall-clock gap between successive
    events. Average FPS is the reciprocal of the mean interval; worst FPS is
    the reciprocal of the longest interval within the window.
    """

    def __init__(self, window: int = 300, name: str = "fps") -> None:
        self._stats = TimingStats(window=window)
        self._name = name

    def record_interval(self, seconds: float) -> None:
        if seconds > 0:
            self._stats.record(seconds)

    def snapshot(self) -> dict[str, float]:
        stats = self._stats.snapshot_ms()
        if stats["count"] == 0:
            return {"avg_fps": 0.0, "current_fps": 0.0, "worst_fps": 0.0, "best_fps": 0.0, "count": 0}
        avg_fps = 1000.0 / stats["mean_ms"] if stats["mean_ms"] > 0 else 0.0
        current_fps = 1000.0 / stats["current_ms"] if stats["current_ms"] > 0 else 0.0
        worst_fps = 1000.0 / stats["max_ms"] if stats["max_ms"] > 0 else 0.0
        best_fps = 1000.0 / stats["min_ms"] if stats["min_ms"] > 0 else 0.0
        return {
            "avg_fps": avg_fps,
            "current_fps": current_fps,
            "worst_fps": worst_fps,
            "best_fps": best_fps,
            "count": stats["count"],
        }


class LatencyProfiler:
    """Per-stage latency statistics for the whole inference pipeline."""

    def __init__(self, window: int = 300) -> None:
        self._stages: dict[str, TimingStats] = {stage: TimingStats(window=window) for stage in STAGES}
        self._lock = Lock()

    def record(self, stage: str, seconds: float) -> None:
        stats = self._stages.get(stage)
        if stats is not None:
            stats.record(seconds)

    def snapshot(self) -> dict[str, dict[str, float]]:
        return {stage: stats.snapshot_ms() for stage, stats in self._stages.items()}


class SystemMetrics:
    """CPU, RAM, GPU utilization, VRAM usage and GPU temperature sampled on demand.

    Temperature is read from ``nvidia-smi`` with a 5-second cache to avoid
    repeated subprocess spawns.  Returns ``-1.0`` when unavailable.
    """

    def __init__(self) -> None:
        self._last_cpu_call = False
        try:
            psutil.cpu_percent(interval=None)
            self._last_cpu_call = True
        except Exception:
            pass
        try:
            from hardware import GpuTelemetry
            self._gpu = GpuTelemetry()
        except Exception:
            self._gpu = None
        self._gpu_temp: float = -1.0
        self._gpu_temp_ts: float = 0.0
        self._lock = Lock()

    def _sample_gpu_temp(self) -> float:
        """Read GPU temperature from nvidia-smi, cached for 5 seconds."""
        import time as _time
        now = _time.monotonic()
        if now - self._gpu_temp_ts < 5.0:
            return self._gpu_temp
        self._gpu_temp_ts = now
        try:
            import subprocess
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=temperature.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=3,
            )
            if r.returncode == 0 and r.stdout.strip():
                self._gpu_temp = float(r.stdout.strip().split("\n")[0])
            else:
                self._gpu_temp = -1.0
        except Exception:
            self._gpu_temp = -1.0
        return self._gpu_temp

    def snapshot(self) -> dict[str, float]:
        with self._lock:
            cpu = 0.0
            try:
                cpu = psutil.cpu_percent(interval=None)
            except Exception:
                pass
            ram = psutil.virtual_memory()
            gpu = self._gpu.sample() if self._gpu is not None else {
                "utilization": 0.0, "vram_used": 0.0, "vram_total": 0.0,
            }
            temp = self._sample_gpu_temp()
            return {
                "cpu_percent": float(cpu),
                "ram_used_bytes": float(ram.used),
                "ram_total_bytes": float(ram.total),
                "gpu_utilization_percent": float(gpu.get("utilization", 0.0)),
                "vram_used_bytes": float(gpu.get("vram_used", 0.0)),
                "vram_total_bytes": float(gpu.get("vram_total", 0.0)),
                "gpu_temperature_c": float(temp),
            }


class PipelineTimeline:
    """Records the latest per-step duration for the model timeline display.

    Steps are stored in ``TIMELINE_STEPS`` order; ``record`` updates the
    current run, ``begin``/``end`` bracket one step, and ``run_latest`` returns
    a single completed run for the UI.
    """

    def __init__(self, window: int = 20) -> None:
        self._lock = Lock()
        self._current: dict[str, float] = {}
        self._runs: deque[dict[str, float]] = deque(maxlen=window)

    def begin_run(self) -> None:
        with self._lock:
            self._current = {}

    def record(self, step: str, seconds: float) -> None:
        with self._lock:
            self._current[step] = seconds * 1000.0

    def end_run(self) -> Optional[dict[str, float]]:
        with self._lock:
            if self._current:
                run = dict(self._current)
                self._runs.append(run)
                self._current = {}
                return run
            return None

    def run_latest(self) -> Optional[dict[str, float]]:
        with self._lock:
            if not self._runs:
                return None
            run = dict(self._runs[-1])
        return run

    def reset(self) -> None:
        with self._lock:
            self._runs.clear()
            self._current = {}


class PerfMonitor:
    """Composed performance monitor used by the processor and the UI."""

    def __init__(self) -> None:
        self.camera = FpsCounter(name="camera")
        self.inference = FpsCounter(name="inference")
        self.rendering = FpsCounter(name="rendering")
        self.latency = LatencyProfiler()
        self.system = SystemMetrics()
        self.timeline = PipelineTimeline()


# Process-wide default instance (also kept importable for direct use).
_monitor: Optional[PerfMonitor] = None


def get_perf_monitor() -> PerfMonitor:
    global _monitor
    if _monitor is None:
        _monitor = PerfMonitor()
    return _monitor


def reset_perf_monitor() -> None:
    global _monitor
    _monitor = PerfMonitor()


__all__ = [
    "FpsCounter",
    "LatencyProfiler",
    "PerfMonitor",
    "PipelineTimeline",
    "STAGES",
    "SystemMetrics",
    "TIMELINE_STEPS",
    "TimingStats",
    "get_perf_monitor",
    "reset_perf_monitor",
]
