"""Profile every stage of the LipNet pipeline and report the bottleneck.

Runs a short, instrumented pass over each stage and prints a table of median
times, flags the slowest stage, and lists targeted optimisation suggestions.

Usage
-----
    python profile_pipeline.py                          # video path from ./data
    python profile_pipeline.py --video path/to/clip.mp4
    python profile_pipeline.py --dataset dataset        # also profile training
    python profile_pipeline.py --epochs 2               # training epochs for the above
    python profile_pipeline.py --frames 120             # cap frames profiled
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "app"))

# TF environment (GPU auto-detected; mixed precision + XLA on GPU).
from training.gpu import latency_ms, setup_tf  # noqa: E402


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    return ordered[mid] if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2.0


def _measure(name: str, fn, repeats: int = 3, warmup: bool = True) -> float:
    """Return median execution time (ms).  ``fn`` takes no args."""
    if warmup:
        try:
            fn()
        except Exception:  # noqa: BLE001 — warm-up failures are non-fatal
            pass
    timings: list[float] = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        fn()
        timings.append((time.perf_counter() - t0) * 1000.0)
    median_ms = _median(timings)
    print(f"  {name:<42s} {median_ms:>10.1f} ms")
    return median_ms


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile the LipNet pipeline.")
    parser.add_argument("--video", type=str, default=str(PROJECT_ROOT / "data" / "demo.mp4"),
                        help="Video file to profile decode/detect/crop/preprocess.")
    parser.add_argument("--dataset", type=str, default=str(PROJECT_ROOT / "dataset"),
                        help="Dataset folder to profile scanning/training.")
    parser.add_argument("--epochs", type=int, default=1,
                        help="Epochs for the training-stage profile (0 to skip).")
    parser.add_argument("--frames", type=int, default=120,
                        help="Maximum frames profiled per stage.")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    print("=" * 70)
    print("  PIPELINE PROFILE")
    print("=" * 70)

    gpu_count = setup_tf(enable_mixed_precision=True, enable_xla=True)
    print(f"  Device: {'GPU' if gpu_count else 'CPU'} ({gpu_count} visible) | "
          f"dtype: {'mixed_float16' if gpu_count else 'float32'} | XLA: enabled")

    stage_times: list[tuple[str, float]] = []

    # ── 1. Video decode ─────────────────────────────────────────────────────
    video_path = Path(args.video)
    if video_path.exists():
        from app.utils import load_video  # type: ignore[attr-defined]

        def _decode() -> None:
            load_video(str(video_path))

        stage_times.append(("video decode", _measure("1. video decode", _decode, args.repeats)))
    else:
        print(f"  [skip] video not found: {video_path}")

    # ── 2. Mouth detection (MediaPipe) ──────────────────────────────────────
    try:
        from app.mouth_detection import get_mouth_crop  # type: ignore[attr-defined]
        import cv2
        import numpy as np

        sample = cv2.imread(str(video_path)) if video_path.exists() else None
        if sample is None:
            sample = np.zeros((480, 640, 3), dtype=np.uint8)

        def _detect() -> None:
            get_mouth_crop(sample, return_metadata=True)

        stage_times.append(("mouth detection", _measure("2. mouth detection (MediaPipe)", _detect, args.repeats)))
    except Exception as exc:  # noqa: BLE001
        print(f"  [skip] mouth detection: {exc}")

    # ── 3. Crop preprocessing ───────────────────────────────────────────────
    try:
        from app.custom_classifier import preprocess_crop  # type: ignore[attr-defined]
        import numpy as np

        crop = np.zeros((64, 64, 3), dtype=np.uint8)

        def _preprocess() -> None:
            preprocess_crop(crop)

        stage_times.append(("crop preprocess", _measure("3. crop preprocess (64x64)", _preprocess, args.repeats)))
    except Exception as exc:  # noqa: BLE001
        print(f"  [skip] crop preprocess: {exc}")

    # ── 4. Dataset scan + per-image preprocess ──────────────────────────────
    dataset_path = Path(args.dataset)
    try:
        from training.custom_trainer import scan_image_dataset, preprocess_image

        all_paths, _, _ = scan_image_dataset(dataset_path)
        print(f"  [dataset] {len(all_paths)} images under {dataset_path}")
        if all_paths:
            p = all_paths[0]

            def _scan() -> None:
                scan_image_dataset(dataset_path)

            stage_times.append(("dataset scan", _measure("4. dataset scan", _scan, args.repeats)))

            def _prep_image() -> None:
                preprocess_image(p)

            stage_times.append(("image preprocess", _measure("4b. image preprocess", _prep_image, args.repeats)))
    except Exception as exc:  # noqa: BLE001
        print(f"  [skip] dataset stage: {exc}")

    # ── 5. Inference latency (per 75-frame utterance) ───────────────────────
    try:
        import tensorflow as tf
        import numpy as np

        from app.custom_classifier import load_custom_classifier  # type: ignore[attr-defined]

        model, labels = load_custom_classifier()
        if model is not None and labels:
            shape = [1] + [s or 1 for s in model.input_shape[1:]]
            dummy = np.random.rand(*shape).astype(np.float32)
            ms = latency_ms(lambda: model.predict(dummy, verbose=0), repeats=args.repeats)
            stage_times.append(("custom inference", ms))
            print(f"  {'5. custom-model inference (utterance)':<42s} {ms:>10.1f} ms")
        else:
            print("  [skip] custom classifier not trained yet — train first.")
    except Exception as exc:  # noqa: BLE001
        print(f"  [skip] inference stage: {exc}")

    # ── 6. Training throughput ──────────────────────────────────────────────
    if args.epochs > 0:
        try:
            from pipeline.train import run_incremental_training  # type: ignore[attr-defined]
            from pipeline.training_quality import TrainingConfig  # type: ignore[attr-defined]

            start = time.perf_counter()
            run_incremental_training(dataset_path, config=TrainingConfig(epochs=args.epochs))
            train_s = time.perf_counter() - start
            stage_times.append(("training", train_s * 1000.0))
            print(f"  {'6. training (%d epoch(s))':<42s} {train_s * 1000.0:>10.1f} ms")
        except Exception as exc:  # noqa: BLE001
            print(f"  [skip] training stage: {exc}")

    # ── Report ──────────────────────────────────────────────────────────────
    print("-" * 70)
    if stage_times:
        stage_times.sort(key=lambda kv: kv[1], reverse=True)
        name, worst_ms = stage_times[0]
        total_ms = sum(ms for _, ms in stage_times)
        print(f"  Slowest stage: {name} ({worst_ms:.1f} ms, "
              f"{worst_ms / max(total_ms, 1e-9) * 100:.0f}% of profiled time)")
        print()
        print("  Suggested optimisations by stage:")
        suggestions = {
            "video decode": "Shrink input (resize before decode), use OpenCV VideoCapture with CAP_FFMPEG, or transcode to H.264.",
            "mouth detection": "Downscale frame for MediaPipe then upscale box; skip detection every N frames and interpolate.",
            "crop preprocess": "Avoid per-frame allocations; batch crops with numpy, run on GPU via tf.image.",
            "dataset scan": "Cache the scan (pickle path/label index) and only rescan on new files.",
            "image preprocess": "Pre-resize+normalise at ingestion time; cache decoded tensors with tf.data.cache().",
            "custom inference": "Enable mixed precision + XLA (auto when GPU present); batch utterances; use int8/fp16 TFLite.",
            "training": "Use GPU/mixed-precision, larger batch, tf.data prefetch; early-stop; consider transfer learning.",
        }
        for sname, s_ms in stage_times:
            if s_ms > 5.0:
                print(f"    • {sname:<24s} {s_ms:>8.1f} ms — {suggestions.get(sname, '')}")
    else:
        print("  Nothing was profiled — check --video/--dataset paths.")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
