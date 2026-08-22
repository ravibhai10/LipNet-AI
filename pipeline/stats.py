"""Enhanced dataset statistics for the production pipeline.

Extends the existing ``DatasetStatsBuilder`` (per-class counts, brightness,
blur, rejection reasons) with two production-relevant metrics that the basic
builder does not compute:

- **duplicate percentage** — fraction of accepted samples that are perceptual
  near-duplicates (pHash Hamming distance <= threshold) of another accepted
  sample within the same class.
- **average mouth size** — mean mouth-box width/height in source pixels, read
  from the per-sample manifest (``dataset/saved_samples.json``); falls back to
  the stored crop dimensions for legacy samples.

Results are written to ``dataset/stats/latest.json`` and returned as a dict for
reports, the Streamlit dashboard and dataset version snapshots.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from dataset_validator import (
    MAX_HAMMING_DISTANCE,
    DatasetStatsBuilder,
    compute_phash,
    _hamming_distance_hex,
)
from training.utils import load_json, log, save_json

STATS_DIRNAME = "stats"
STATS_FILENAME = "latest.json"
MANIFEST_FILENAME = "saved_samples.json"

# Image extensions the trainer actually trains on.
_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def build_enhanced_stats(dataset_root: Path, *, dup_threshold: int = MAX_HAMMING_DISTANCE) -> Dict[str, Any]:
    """Compute full dataset statistics and persist ``stats/latest.json``.

    Returns
    -------
    dict
        Per-class table, balance, brightness/blur aggregates, duplicate
        percentage, average mouth size and rejection counts.
    """
    dataset_root = Path(dataset_root)
    builder = DatasetStatsBuilder(dataset_root)
    base = builder.build()

    # Drop internal (underscore-prefixed) working dirs such as _pending, plus
    # any directory that holds no samples (stats/splits/versions, empty labels).
    per_class_rows: List[Dict[str, Any]] = []
    for cls in base.per_class:
        if cls.label.startswith("_") or cls.sample_count == 0:
            continue
        per_class_rows.append({
            "label": cls.label,
            "count": cls.sample_count,
            "mean_brightness": round(cls.mean_brightness, 2),
            "mean_blur": round(cls.mean_blur, 2),
        })

    total = int(sum(r["count"] for r in per_class_rows))
    dup_count = _count_duplicates(dataset_root, threshold=dup_threshold)
    dup_percent = (dup_count / total * 100.0) if total else 0.0

    mouth_stats = _average_mouth_size(dataset_root)
    nonzero = [r["count"] for r in per_class_rows if r["count"] > 0]
    balance_ratio = (min(nonzero) / max(nonzero)) if nonzero else 0.0
    balance_warning = base.balance_warning or _balance_warning(nonzero)

    result: Dict[str, Any] = {
        "computed_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_root": str(dataset_root),
        "total_samples": total,
        "total_classes": int(base.total_classes),
        "balance_ratio": round(float(balance_ratio), 4),
        "balance_warning": balance_warning,
        "per_class": per_class_rows,
        "overall_mean_brightness": round(float(base.overall_mean_brightness), 2),
        "overall_mean_blur": round(float(base.overall_mean_blur), 2),
        "duplicate_count": dup_count,
        "duplicate_percent": round(float(dup_percent), 2),
        "avg_mouth_size_px": mouth_stats,
        "rejected_counts": dict(base.rejected_counts),
    }

    out = dataset_root / STATS_DIRNAME / STATS_FILENAME
    save_json(result, out)
    log.info("Stats written: %s (dup=%d (%.1f%%), avg mouth %dx%d px)",
             out, dup_count, dup_percent,
             mouth_stats["width"], mouth_stats["height"])
    return result


def load_enhanced_stats(dataset_root: Path) -> Optional[Dict[str, Any]]:
    """Return the last persisted stats dict (or None)."""
    return load_json(Path(dataset_root) / STATS_DIRNAME / STATS_FILENAME)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _count_duplicates(dataset_root: Path, *, threshold: int) -> int:
    """Count samples that are perceptual near-duplicates within their class."""
    if not dataset_root.exists():
        return 0
    total_dups = 0
    for entry in sorted(dataset_root.iterdir()):
        if not entry.is_dir() or entry.name == "rejected" or entry.name.startswith("_"):
            continue
        representatives: List[str] = []
        for f in sorted(entry.iterdir()):
            if not f.is_file() or f.suffix.lower() not in _IMAGE_EXTENSIONS:
                continue
            gray = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            phash = compute_phash(gray)
            if any(_hamming_distance_hex(phash, rep) <= threshold for rep in representatives):
                total_dups += 1
            else:
                representatives.append(phash)
    return total_dups


def _average_mouth_size(dataset_root: Path) -> Dict[str, float]:
    """Mean mouth box size (source px) from the manifest, or crop dims."""
    manifest_path = Path(dataset_root) / MANIFEST_FILENAME
    widths: List[float] = []
    heights: List[float] = []
    areas: List[float] = []

    if manifest_path.exists():
        try:
            records = load_json(manifest_path) or []
            for rec in records:
                size = rec.get("mouth_size")
                if isinstance(size, (list, tuple)) and len(size) == 2:
                    w, h = float(size[0]), float(size[1])
                    if w > 0 and h > 0:
                        widths.append(w)
                        heights.append(h)
                        areas.append(w * h)
        except Exception:
            log.warning("Manifest unreadable; falling back to crop dimensions.")

    if widths:
        return {
            "width": round(float(np.mean(widths)), 1),
            "height": round(float(np.mean(heights)), 1),
            "area": round(float(np.mean(areas)), 1),
            "source": "manifest",
        }
    # Legacy fallback: crops are stored at 140x46 (w x h).
    return {"width": 140.0, "height": 46.0, "area": 140.0 * 46.0, "source": "crop_default"}


def _balance_warning(counts: List[int]) -> Optional[str]:
    if not counts or len(counts) < 2:
        return None
    mn, mx = min(counts), max(counts)
    if mn == 0:
        return "Empty classes present."
    ratio = mn / mx
    if ratio < 0.2:
        return f"Severe class imbalance (min/max ratio {ratio:.2f}). Collect more samples for minority classes."
    if ratio < 0.5:
        return f"Mild class imbalance (min/max ratio {ratio:.2f})."
    return None


__all__ = ["STATS_FILENAME", "build_enhanced_stats", "load_enhanced_stats"]
