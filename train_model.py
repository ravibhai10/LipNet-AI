#!/usr/bin/env python3
"""LipNet-AI Professional Training Pipeline — CLI entry point.

Supports two training modes:
- custom: Train the mouth-label classifier (3D CNN) on dataset/<label>/ frame sequences
- lipnet: Train the LipNet 3D model on video frame sequences with CTC loss

Usage
-----
    python train_model.py --epochs 50 --batch-size 32            # custom mode (default)
    python train_model.py --mode lipnet --epochs 50              # LipNet 3D mode
    python train_model.py --epochs 30 --no-resume                # start fresh
    python train_model.py --help
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure the project root is on the path so ``training`` is importable
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from training.utils import log


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="LipNet-AI Professional Training Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Mode
    parser.add_argument(
        "--mode", type=str, default="custom",
        choices=["custom", "lipnet"],
        help="Training mode: 'custom' for mouth-label classifier (2D CNN), "
             "'lipnet' for LipNet 3D with CTC loss.",
    )

    # Core
    parser.add_argument(
        "--epochs", type=int, default=50,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32,
        help="Training batch size.",
    )
    parser.add_argument(
        "--dataset", type=str, default=None,
        help="Path to the dataset directory. Defaults to 'dataset' (custom) or 'data' (lipnet).",
    )

    # Checkpointing
    parser.add_argument(
        "--resume", action="store_true", default=True,
        help="Resume from the last checkpoint if available.",
    )
    parser.add_argument(
        "--no-resume", action="store_false", dest="resume",
        help="Start training from scratch, ignoring saved checkpoints.",
    )

    # Report
    parser.add_argument(
        "--report/--no-report", default=True, action=argparse.BooleanOptionalAction,
        dest="generate_report",
        help="Generate HTML and PDF training reports.",
    )

    # Misc
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility.",
    )

    return parser.parse_args()


def main() -> int:
    """Run the training pipeline.

    Returns
    -------
    int
        Exit code (0 for success, 1 for error).
    """
    args = parse_args()

    log.info("=" * 72)
    log.info("  LipNet-AI Training Pipeline v4.0.0")
    log.info("=" * 72)
    log.info("  Arguments:")
    for arg, value in sorted(vars(args).items()):
        log.info("    %-20s %s", arg, value)
    log.info("=" * 72)

    try:
        if args.mode == "custom":
            from training.custom_trainer import run_custom_training_pipeline
            dataset_path = Path(args.dataset) if args.dataset else _PROJECT_ROOT / "dataset"
            results = run_custom_training_pipeline(
                dataset_path=dataset_path,
                epochs=args.epochs,
                batch_size=args.batch_size,
                resume=args.resume,
                generate_report=args.generate_report,
            )
        else:
            from training.trainer import run_training_pipeline
            dataset_path = Path(args.dataset) if args.dataset else _PROJECT_ROOT / "data"
            results = run_training_pipeline(
                dataset_path=dataset_path,
                epochs=args.epochs,
                batch_size=args.batch_size,
                resume=args.resume,
                generate_report=args.generate_report,
            )

        log.info("\nTraining pipeline completed successfully.\n")
        return 0

    except Exception as exc:
        log.error("\nTraining pipeline failed: %s\n", exc)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
