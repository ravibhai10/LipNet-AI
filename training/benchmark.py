"""Phase 4 benchmark — compare CNN, CNN+BiLSTM, Conv3D+BiLSTM.

Trains each architecture on the same recording-aware stratified split and
prints **only** the six benchmark numbers:

    Validation Accuracy | F1 | Recall | Precision | Inference Time | GPU Usage

The best model (by validation accuracy) is copied to ``models/sequence_best.keras``.
No reports, no plots, no PDFs.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import json

from training.sequence_pipeline import scan_sequence_samples, train_sequence_classifier
from training.utils import log

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_ARCHITECTURES = ["cnn_frame", "cnn_bilstm", "conv3d_bilstm"]

HEADER = ("architecture", "val_acc", "f1", "recall", "precision",
          "latency_ms", "gpu_mb")


def benchmark_architectures(
    dataset_path: Path,
    *,
    architectures: Optional[Sequence[str]] = None,
    epochs: int = 30,
    batch_size: int = 8,
    max_len: int = 75,
    hidden: int = 64,
    num_layers: int = 2,
    dropout: float = 0.5,
    learning_rate: float = 1e-3,
    seed: int = 42,
    resume: bool = True,
    save_best_to: Optional[Path] = None,
) -> List[Dict]:
    """Train every architecture on the same split and keep the best model."""
    architectures = list(architectures or DEFAULT_ARCHITECTURES)
    results: List[Dict] = []
    for arch in architectures:
        log.info("=== Benchmark: %s ===", arch)
        results.append(train_sequence_classifier(
            dataset_path, architecture=arch, epochs=epochs, batch_size=batch_size,
            max_len=max_len, hidden=hidden, num_layers=num_layers,
            dropout=dropout, learning_rate=learning_rate, seed=seed,
            resume=resume,
        ))

    def _val_acc(r: Dict) -> float:
        v = r.get("val_accuracy")
        return float(v) if v is not None and v == v else -1.0  # NaN -> -1

    best = max(results, key=_val_acc)

    target = save_best_to or (PROJECT_ROOT / "models" / "sequence_best.keras")
    target.parent.mkdir(parents=True, exist_ok=True)
    best_model_path = Path(best.get("best_model_path", ""))
    if best_model_path.exists():
        shutil.copy(str(best_model_path), str(target))
        log.info("Best model (%s) saved to %s", best["architecture"], target)

    # Persist the ordered labels so the live predictor can decode logits.
    try:
        _clips, _labs, label_names, _srcs = scan_sequence_samples(dataset_path)
        labels_path = target.parent / "sequence_labels.json"
        labels_path.write_text(
            json.dumps(list(label_names), ensure_ascii=False), encoding="utf-8"
        )
        log.info("Labels (%d) saved to %s", len(label_names), labels_path)
    except (ValueError, OSError) as exc:
        log.warning("Could not persist labels: %s", exc)

    _print_table(results)
    return results


def _print_table(results: List[Dict]) -> None:
    widths = {h: len(h) for h in HEADER}
    rows = [_fmt(r) for r in results]
    for row in rows:
        for h, cell in zip(HEADER, row):
            widths[h] = max(widths[h], len(cell))
    line = "  ".join(f"{h:<{widths[h]}}" for h in HEADER)
    print("\n" + line)
    print("  ".join("-" * widths[h] for h in HEADER))
    for row in rows:
        print("  ".join(f"{c:<{widths[h]}}" for c, h in zip(row, HEADER)))
    print()


def _fmt(r: Dict) -> List[str]:
    def _v(key: str, suffix: str = "") -> str:
        v = r.get(key)
        if v is None or (isinstance(v, float) and v != v):
            return "-"
        return f"{v:.4f}" if isinstance(v, float) else f"{v}{suffix}"

    return [
        str(r["architecture"]),
        _v("val_accuracy"),
        _v("f1"),
        _v("recall"),
        _v("precision"),
        _v("inference_latency_ms", " ms"),
        _v("gpu_peak_memory_mb", " MB"),
    ]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmark",
        description="Phase 4 benchmark: CNN vs CNN+BiLSTM vs Conv3D+BiLSTM "
                    "(prints 6 numbers only).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", default=str(PROJECT_ROOT / "dataset"),
                        help="Dataset root containing label folders.")
    parser.add_argument("--architectures", nargs="+",
                        default=DEFAULT_ARCHITECTURES,
                        help="Architectures to compare.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-len", type=int, default=75)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-resume", action="store_true",
                        help="Start fresh (ignore latest checkpoint).")
    args = parser.parse_args(argv)

    benchmark_architectures(
        Path(args.dataset),
        architectures=args.architectures,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_len=args.max_len,
        hidden=args.hidden,
        num_layers=args.layers,
        learning_rate=args.lr,
        seed=args.seed,
        resume=not args.no_resume,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
