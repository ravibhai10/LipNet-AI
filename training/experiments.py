"""Experiment manager — automatic BiLSTM grid search for custom lip labels.

Sweeps the architecture knobs the user cares about and records every run so
results can be compared *after the fact* without re-running:

    - BiLSTM layers     : 1, 2, 3, 4
    - Hidden size       : 128, 256
    - Dropout           : 0.3, 0.5

Each experiment stores (in ``experiments/ledger.json``):

    validation accuracy, test accuracy, precision, recall, F1,
    training time, peak GPU memory, inference latency.

The grid is resumable — configs already in the ledger (by ``run_tag``) are
skipped unless ``--force`` is passed.  The best model is copied to
``models/mouth_label_classifier_seq.keras`` plus a label map, so the live app
can load a sequence model directly.
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from training.utils import log, save_json
from training.sequence_trainer import train_sequence_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
LEDGER_PATH = EXPERIMENTS_DIR / "ledger.json"
BEST_MODEL_PATH = PROJECT_ROOT / "models" / "mouth_label_classifier_seq.keras"
BEST_LABELS_PATH = PROJECT_ROOT / "models" / "mouth_label_classifier_seq_labels.json"

# Default search space.
LAYER_OPTIONS: List[int] = [1, 2, 3, 4]
HIDDEN_OPTIONS: List[int] = [128, 256]
DROPOUT_OPTIONS: List[float] = [0.3, 0.5]


def run_tag(num_layers: int, hidden: int, dropout: float) -> str:
    return f"bilstm_{num_layers}x{hidden}_d{dropout}"


def load_ledger() -> Dict[str, Dict]:
    if not LEDGER_PATH.exists():
        return {}
    try:
        return json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def save_ledger(ledger: Dict[str, Dict]) -> None:
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    save_json(ledger, LEDGER_PATH)


def build_grid(
    layers: Optional[List[int]] = None,
    hidden: Optional[List[int]] = None,
    dropout: Optional[List[float]] = None,
) -> List[tuple[int, int, float]]:
    layers = layers or LAYER_OPTIONS
    hidden = hidden or HIDDEN_OPTIONS
    dropout = dropout or DROPOUT_OPTIONS
    return [(l, h, d) for l in layers for h in hidden for d in dropout]


def run_experiments(
    dataset_path: Path,
    *,
    epochs: int = 40,
    batch_size: int = 16,
    max_len: int = 24,
    force: bool = False,
    only: Optional[List[str]] = None,
) -> Dict[str, Dict]:
    """Run the grid, append results to the ledger, return the ledger.

    ``only`` restricts the run to specific run_tags (e.g. ``bilstm_2x128_d0.5``).
    """
    ledger = load_ledger()
    grid = build_grid()
    completed, skipped = 0, 0
    best: Optional[Dict] = None

    for num_layers, hidden, dropout in grid:
        tag = run_tag(num_layers, hidden, dropout)
        if only and tag not in only:
            continue
        if not force and tag in ledger:
            log.info("  [skip] %s already in ledger", tag)
            skipped += 1
            continue

        log.info("=" * 72)
        log.info("  EXPERIMENT %d/%d : %s", grid.index((num_layers, hidden, dropout)) + 1, len(grid), tag)
        log.info("=" * 72)
        try:
            result = train_sequence_model(
                dataset_path,
                num_layers=num_layers,
                hidden=hidden,
                dropout=dropout,
                epochs=epochs,
                batch_size=batch_size,
                max_len=max_len,
                run_tag=tag,
                tensorboard_root=EXPERIMENTS_DIR / "tensorboard",
            )
        except Exception as exc:  # keep the sweep alive on a bad config
            log.error("  Experiment %s failed: %s", tag, exc)
            result = {
                "run_tag": tag, "num_layers": num_layers, "hidden": hidden,
                "dropout": dropout, "error": str(exc),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }

        ledger[tag] = result
        save_ledger(ledger)
        completed += 1

        if result.get("val_accuracy") is not None and (
            best is None or result["val_accuracy"] > best["val_accuracy"]
        ):
            best = result

    log.info("=" * 72)
    log.info("  EXPERIMENT SWEEP COMPLETE — %d run(s), %d skipped", completed, skipped)

    if best is not None:
        _copy_best_model(best, dataset_path)
        log.info("  BEST: %s — val %.4f | test %.4f | F1 %.4f",
                 best["run_tag"], best["val_accuracy"], best["test_accuracy"], best["f1"])
        _print_leaderboard(ledger)
    else:
        log.info("  No new run produced a result (check ledger for earlier runs).")
        _print_leaderboard(ledger)

    return ledger


def _copy_best_model(best: Dict, dataset_path: Path) -> None:
    """Copy the winning checkpoint + label map to the app's model location."""
    src = Path(best["best_model_path"])
    if not src.exists():
        log.warning("  Best model checkpoint missing: %s", src)
        return
    BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(str(src), str(BEST_MODEL_PATH))

    # Labels come from the run's own labels.json (best is guaranteed to exist).
    labels_src = src.parent / "labels.json"
    if labels_src.exists():
        shutil.copy(str(labels_src), str(BEST_LABELS_PATH))
    log.info("  Best model -> %s", BEST_MODEL_PATH)


def _print_leaderboard(ledger: Dict[str, Dict]) -> None:
    rows = [r for r in ledger.values() if r.get("val_accuracy") is not None]
    if not rows:
        log.info("  Leaderboard: (empty)")
        return
    rows.sort(key=lambda r: r["val_accuracy"], reverse=True)
    log.info("  %-22s %8s %8s %8s %8s %9s %10s %12s", "run", "val", "test", "F1", "acc", "time(s)", "gpu(MB)", "lat(ms)")
    for r in rows[:12]:
        log.info("  %-22s %8.4f %8.4f %8.4f %8.4f %9.1f %10.1f %12.2f",
                 r["run_tag"], r["val_accuracy"], r["test_accuracy"], r["f1"],
                 r["train_accuracy"], r["training_time_s"],
                 r["gpu_peak_memory_mb"], r["inference_latency_ms"])


def leaderboard_text() -> str:
    """Human-readable leaderboard for the CLI/terminal."""
    rows = [r for r in load_ledger().values() if r.get("val_accuracy") is not None]
    rows.sort(key=lambda r: r["val_accuracy"], reverse=True)
    if not rows:
        return "No experiments recorded yet."
    lines = [f"{'run':<22}{'val':>8}{'test':>8}{'F1':>8}{'time(s)':>9}{'gpu(MB)':>10}{'lat(ms)':>10}"]
    for r in rows:
        lines.append(
            f"{r['run_tag']:<22}{r['val_accuracy']:>8.4f}{r['test_accuracy']:>8.4f}"
            f"{r['f1']:>8.4f}{r['training_time_s']:>9.1f}"
            f"{r['gpu_peak_memory_mb']:>10.1f}{r['inference_latency_ms']:>10.2f}"
        )
    return "\n".join(lines)


__all__ = [
    "run_experiments",
    "build_grid",
    "load_ledger",
    "leaderboard_text",
    "LEDGER_PATH",
]
