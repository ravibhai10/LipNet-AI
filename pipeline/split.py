"""Reproducible session-aware Train / Validation / Test split.

Reuses the same session-aware stratified split used by the trainer
(``training.custom_trainer.stratified_split``) so frames from one recording
burst or one committed video never leak across partitions.  The result is
written to ``dataset/splits/latest.json`` for reproducibility and so the
trainer, reports and version snapshots can reference identical partitions.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from training.utils import load_json, log, save_json

SPLITS_DIRNAME = "splits"
SPLIT_FILENAME = "latest.json"


def build_split(
    dataset_root: Path,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict:
    """Scan the dataset, split it, persist ``splits/latest.json`` and return it.

    Returns
    -------
    dict
        Split manifest with per-split file lists and per-class counts.
    """
    from training.custom_trainer import scan_image_dataset, stratified_split

    paths, labels, label_names = scan_image_dataset(Path(dataset_root))
    if not paths:
        raise ValueError(
            f"No images found in {dataset_root}. Add dataset/<label> folders first."
        )

    train_paths, train_labels, val_paths, val_labels, test_paths, test_labels = \
        stratified_split(paths, labels, train_ratio, val_ratio, test_ratio, seed)

    return write_split_manifest(
        dataset_root,
        train_paths, train_labels,
        val_paths, val_labels,
        test_paths, test_labels,
        label_names,
        ratios={"train": train_ratio, "val": val_ratio, "test": test_ratio},
        seed=seed,
    )


def write_split_manifest(
    dataset_root: Path,
    train_paths: List[Path], train_labels: List[int],
    val_paths: List[Path], val_labels: List[int],
    test_paths: List[Path], test_labels: List[int],
    label_names: List[str],
    *,
    ratios: Optional[Dict[str, float]] = None,
    seed: int = 42,
) -> Dict:
    """Persist an already-computed split to ``splits/latest.json``.

    Reused by the trainer so it never has to re-scan the dataset purely to
    write the split manifest.
    """
    dataset_root = Path(dataset_root)
    splits: Dict[str, Dict] = {
        "train": _split_record(train_paths, train_labels, label_names, dataset_root),
        "val": _split_record(val_paths, val_labels, label_names, dataset_root),
        "test": _split_record(test_paths, test_labels, label_names, dataset_root),
    }

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "seed": seed,
        "ratios": ratios or {"train": 0.70, "val": 0.15, "test": 0.15},
        "dataset_root": str(dataset_root),
        "total_samples": sum(len(s["files"]) for s in splits.values()),
        "total_classes": len(label_names),
        "label_names": label_names,
        "splits": splits,
        "counts": {k: len(v["files"]) for k, v in splits.items()},
    }

    out = dataset_root / SPLITS_DIRNAME / SPLIT_FILENAME
    save_json(manifest, out)
    log.info("Split written: %s (train=%d val=%d test=%d)",
             out, manifest["counts"]["train"], manifest["counts"]["val"],
             manifest["counts"]["test"])
    return manifest


def load_split(dataset_root: Path) -> Optional[Dict]:
    """Return the persisted split manifest, or None."""
    path = Path(dataset_root) / SPLITS_DIRNAME / SPLIT_FILENAME
    return load_json(path)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _split_record(
    paths: List[Path],
    labels: List[int],
    label_names: List[str],
    dataset_root: Path,
) -> Dict:
    counts = {name: 0 for name in label_names}
    for label in labels:
        counts[label_names[label]] += 1
    return {
        "files": [str(p.relative_to(dataset_root)) for p in paths],
        "class_counts": counts,
        "samples": int(len(paths)),
    }


__all__ = ["SPLIT_FILENAME", "SPLITS_DIRNAME", "build_split", "load_split", "write_split_manifest"]
