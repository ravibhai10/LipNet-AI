"""Hardware / GPU detection and TensorFlow runtime configuration.

Detects the GPU, CUDA, TensorRT and the effective TensorFlow inference device
once per process, configures TF optimally when a GPU is available, and exposes
live GPU/VRAM telemetry through pynvml with an ``nvidia-smi`` CLI fallback.

TensorFlow >= 2.11 ships without CUDA support on native Windows, so a present
RTX GPU is reported honestly alongside the effective inference device. The GPU
path (memory growth, XLA, mixed precision) is fully implemented and activates
automatically when the process runs where TF can see a GPU (WSL2, DirectML,
Linux, or a TF build with CUDA).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Optional

import numpy as np
import tensorflow as tf

from logging_setup import get_logger

log = get_logger("gpu")

# How often live GPU telemetry is refreshed (seconds). nvidia-smi is invoked at
# most this often; pynvml queries are cheap but still throttled for consistency.
TELEMETRY_INTERVAL_SEC = 2.0


@dataclass(frozen=True)
class HardwareInfo:
    """Immutable snapshot of detected hardware and effective TF device."""

    tf_version: str
    cuda_built: bool
    cuda_version: Optional[str] = None
    cudnn_version: Optional[str] = None
    tensorrt_built: bool = False
    tensorrt_version: Optional[str] = None
    rocm_built: bool = False
    gpu_devices: list[str] = field(default_factory=list)
    gpu_vram_bytes: list[int] = field(default_factory=list)
    gpu_memory_growth_enabled: bool = False
    xla_enabled: bool = False
    mixed_precision_policy: str = "float32"
    gpu_name: str = "Unknown GPU"
    gpu_driver_version: Optional[str] = None
    nvidia_smi_available: bool = False

    @property
    def has_gpu(self) -> bool:
        """Whether TensorFlow exposes a usable physical GPU device."""
        return bool(self.gpu_devices)

    @property
    def inference_device(self) -> str:
        """Human-readable effective inference device (first GPU name or CPU)."""
        return self.gpu_devices[0] if self.gpu_devices else "CPU"

    @property
    def cuda_status(self) -> str:
        """Short label for the CUDA/CUDA-driver state shown in the UI."""
        if self.cuda_built and self.cuda_version:
            return f"available ({self.cuda_version})"
        if self.nvidia_smi_available:
            return "driver present, TF CUDA build not available"
        return "not available"


def _query_nvidia_smi() -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Return (gpu_name, vram_bytes, driver_version) by parsing ``nvidia-smi``.

    Used as a dependency-free fallback when pynvml is not installed.
    """
    try:
        import shutil
        import subprocess

        if shutil.which("nvidia-smi") is None:
            return None, None, None
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode != 0 or not result.stdout.strip():
            return None, None, None
        name, vram_mib, driver = result.stdout.strip().splitlines()[0].split(",")
        return name.strip(), int(float(vram_mib.strip())) * 1024 * 1024, driver.strip()
    except Exception:  # nvidia-smi missing, malformed output, timeout, ...
        return None, None, None


@lru_cache(maxsize=1)
def _detect() -> HardwareInfo:
    """Detect hardware and configure TensorFlow. Cached for the process."""
    try:
        build_info = tf.sysconfig.get_build_info()
    except Exception:
        build_info = {}

    cuda_version = build_info.get("cuda_version")
    cudnn_version = build_info.get("cudnn_version")
    tensorrt_version = build_info.get("tensorrt_version")

    cuda_built = bool(tf.test.is_built_with_cuda())
    # ``is_built_with_tensorrt`` does not exist on TF >= 2.21; the build info
    # dict carries the TensorRT version when the binary was built with it.
    tensorrt_built = bool(tensorrt_version)
    rocm_built = bool(tf.test.is_built_with_rocm())

    # --- Physical GPU devices ------------------------------------------------
    memory_growth_enabled = False
    gpu_names: list[str] = []
    gpu_vram: list[int] = []
    try:
        gpu_devices = tf.config.list_physical_devices("GPU")
    except Exception as exc:
        log.warning("Failed to enumerate TF GPU devices: %s", exc)
        gpu_devices = []
    if gpu_devices:
        try:
            for device in gpu_devices:
                tf.config.experimental.set_memory_growth(device, True)
            memory_growth_enabled = True
        except Exception as exc:
            log.warning("Could not enable memory growth on all GPU devices: %s", exc)
        for device in gpu_devices:
            try:
                gpu_names.append(device.name)
            except Exception:
                gpu_names.append("GPU")
            # Per-device VRAM is not reliably exposed by TF; the authoritative
            # value comes from nvidia-smi below. Keep the list length aligned.
            gpu_vram.append(0)

    # --- XLA JIT ------------------------------------------------------------
    xla_enabled = False
    try:
        tf.config.optimizer.set_jit(True)
        xla_enabled = True
    except Exception as exc:
        log.warning("XLA JIT could not be enabled: %s", exc)

    # --- Mixed precision -----------------------------------------------------
    mixed_precision_policy = "float32"
    if gpu_devices:
        try:
            from tensorflow.keras import mixed_precision

            mixed_precision.set_global_policy("mixed_float16")
            mixed_precision_policy = "mixed_float16"
        except Exception as exc:
            log.warning("Mixed precision unavailable (%s); keeping float32.", exc)

    # --- GPU identity via nvidia-smi (works even without TF CUDA) ------------
    # ``gpu_devices`` deliberately holds only TF-visible devices: the effective
    # inference device must be honest (CPU on native Windows TF) even though the
    # physical GPU is present. The real GPU name/driver are reported separately.
    gpu_name, vram_bytes, driver = _query_nvidia_smi()

    info = HardwareInfo(
        tf_version=tf.__version__,
        cuda_built=cuda_built,
        cuda_version=cuda_version,
        cudnn_version=cudnn_version,
        tensorrt_built=tensorrt_built,
        tensorrt_version=tensorrt_version,
        rocm_built=rocm_built,
        gpu_devices=gpu_names,
        gpu_vram_bytes=gpu_vram,
        gpu_memory_growth_enabled=memory_growth_enabled,
        xla_enabled=xla_enabled,
        mixed_precision_policy=mixed_precision_policy,
        gpu_name=gpu_name or (gpu_names[0] if gpu_names else "Unknown GPU"),
        gpu_driver_version=driver,
        nvidia_smi_available=bool(gpu_name),
    )

    if info.gpu_devices:
        log.info(
            "GPU active: %s (VRAM %s) | CUDA %s | TensorRT %s | XLA %s | mixed precision %s",
            info.inference_device,
            _format_bytes(info.gpu_vram_bytes[0]) if info.gpu_vram_bytes else "?",
            info.cuda_status,
            info.tensorrt_version if info.tensorrt_built else "no",
            "on" if info.xla_enabled else "off",
            info.mixed_precision_policy,
        )
    else:
        log.info(
            "Inference device: CPU | CUDA %s | TensorRT %s | XLA %s | mixed precision %s",
            info.cuda_status,
            info.tensorrt_version if info.tensorrt_built else "no",
            "on" if info.xla_enabled else "off",
            info.mixed_precision_policy,
        )
    return info


def get_hardware_info() -> HardwareInfo:
    """Return the process-wide, cached hardware snapshot."""
    return _detect()


# ---------------------------------------------------------------------------
# Live GPU / system telemetry (pynvml preferred, nvidia-smi fallback)
# ---------------------------------------------------------------------------
_pynvml_handle: Any = None
_pynvml_tried: bool = False


def _nvml_handle():
    """Return a cached pynvml handle, or None when pynvml/nvml is unavailable."""
    global _pynvml_handle, _pynvml_tried
    if _pynvml_tried:
        return _pynvml_handle
    _pynvml_tried = True
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        _pynvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    except Exception as exc:
        log.debug("pynvml unavailable (%s); using nvidia-smi fallback.", exc)
        _pynvml_handle = None
    return _pynvml_handle


class GpuTelemetry:
    """Recent GPU utilization and VRAM usage.

    ``sample()`` is cheap and may be called on the UI thread; it caches the
    underlying query for ``TELEMETRY_INTERVAL_SEC`` so it never blocks a hot
    path with a subprocess call.
    """

    def __init__(self) -> None:
        self._last_query: float = 0.0
        self._cached: dict[str, float] = {"utilization": 0.0, "vram_used": 0.0, "vram_total": 0.0}

    def sample(self) -> dict[str, float]:
        import time

        now = time.monotonic()
        if now - self._last_query < TELEMETRY_INTERVAL_SEC:
            return dict(self._cached)
        self._last_query = now
        try:
            handle = _nvml_handle()
            if handle is not None:
                import pynvml  # type: ignore

                util = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                self._cached = {
                    "utilization": float(util),
                    "vram_used": float(mem.used),
                    "vram_total": float(mem.total),
                }
            else:
                self._cached = self._sample_via_nvidia_smi()
        except Exception as exc:
            log.debug("GPU telemetry failed: %s", exc)
        return dict(self._cached)

    @staticmethod
    def _sample_via_nvidia_smi() -> dict[str, float]:
        try:
            import shutil
            import subprocess

            if shutil.which("nvidia-smi") is None:
                return {"utilization": 0.0, "vram_used": 0.0, "vram_total": 0.0}
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if result.returncode != 0 or not result.stdout.strip():
                return {"utilization": 0.0, "vram_used": 0.0, "vram_total": 0.0}
            util, used, total = result.stdout.strip().splitlines()[0].split(",")
            return {
                "utilization": float(util),
                "vram_used": float(used) * 1024 * 1024,
                "vram_total": float(total) * 1024 * 1024,
            }
        except Exception:
            return {"utilization": 0.0, "vram_used": 0.0, "vram_total": 0.0}


def _format_bytes(value: int) -> str:
    """Format a byte count compactly (e.g. 8589934592 -> '8.0 GiB')."""
    value = float(value)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024.0 or unit == "GiB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} {unit}"
        value /= 1024.0
    return f"{value:.1f} GiB"


def format_bytes(value: int) -> str:
    """Public helper to format byte counts for UI cards."""
    return _format_bytes(value)


__all__ = [
    "HardwareInfo",
    "GpuTelemetry",
    "format_bytes",
    "get_hardware_info",
]
