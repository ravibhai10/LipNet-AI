"""Dataset version snapshots and ledger.

Every time the dataset changes (a review session is committed, or training
starts) a version snapshot is written to ``dataset/versions/<version_id>.json``
and the newest snapshot id is recorded in ``dataset/versions/index.json``.
Training runs reference the dataset version they were produced from, making
experiments reproducible and traceable.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from training.utils import load_json, log, save_json

MANIFEST_FILENAME = "saved_samples.json"
INDEX_FILENAME = "index.json"
REJECTED_DIRNAME = "rejected"
VERSION_PREFIX = "v"


class DatasetVersioning:
    """Create, list and inspect dataset version snapshots."""

    def __init__(self, dataset_root: Path, versions_root: Optional[Path] = None) -> None:
        self.root = Path(dataset_root)
        self.versions_root = Path(versions_root) if versions_root else self.root / "versions"
        self.versions_root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Version creation
    # ------------------------------------------------------------------

    def create_version(
        self,
        *,
        reason: str = "",
        notes: str = "",
        stats: Optional[Dict[str, Any]] = None,
        split_counts: Optional[Dict[str, Dict[str, int]]] = None,
        rejected_counts: Optional[Dict[str, int]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Snapshot the current dataset state and return the version dict.

        ``stats`` (from ``pipeline.stats.build_enhanced_stats``) and
        ``split_counts`` are embedded when provided so each version is
        self-describing for reports.
        """
        version_id = _new_version_id()
        per_class = _count_per_class(self.root)
        total_samples = int(sum(per_class.values()))
        total_classes = int(sum(1 for c in per_class.values() if c > 0))
        nonzero = [c for c in per_class.values() if c > 0]
        balance_ratio = (min(nonzero) / max(nonzero)) if nonzero else 0.0

        snapshot: Dict[str, Any] = {
            "version_id": version_id,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "reason": reason,
            "notes": notes,
            "dataset_root": str(self.root),
            "total_samples": total_samples,
            "total_classes": total_classes,
            "balance_ratio": round(float(balance_ratio), 4),
            "per_class": per_class,
            "manifest_sha256": _manifest_hash(self.root / MANIFEST_FILENAME),
            "rejected_counts": rejected_counts or {},
            "split_counts": split_counts or {},
        }
        if stats is not None:
            snapshot["stats"] = stats
        if extra:
            snapshot["extra"] = extra

        snapshot_path = self.versions_root / f"{version_id}.json"
        save_json(snapshot, snapshot_path)

        self._append_index(snapshot)
        log.info("Dataset version %s created (%d samples, %d classes).",
                 version_id, total_samples, total_classes)
        return snapshot

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def list_versions(self) -> List[Dict[str, Any]]:
        """Return all version summaries, newest first."""
        index_path = self.versions_root / INDEX_FILENAME
        entries = load_json(index_path)
        if not isinstance(entries, list):
            entries = []
        entries = sorted(entries, key=lambda e: e.get("created_at", ""), reverse=True)
        return entries

    def latest(self) -> Optional[Dict[str, Any]]:
        """Return the most recent version summary (or None)."""
        versions = self.list_versions()
        return versions[0] if versions else None

    def load_snapshot(self, version_id: str) -> Optional[Dict[str, Any]]:
        """Load the full snapshot JSON for a version id."""
        path = self.versions_root / f"{version_id}.json"
        if not path.exists():
            return None
        return load_json(path)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _append_index(self, snapshot: Dict[str, Any]) -> None:
        index_path = self.versions_root / INDEX_FILENAME
        entries = load_json(index_path)
        if not isinstance(entries, list):
            entries = []
        entries = [e for e in entries if e.get("version_id") != snapshot["version_id"]]
        entries.append({
            "version_id": snapshot["version_id"],
            "created_at": snapshot["created_at"],
            "reason": snapshot.get("reason", ""),
            "total_samples": snapshot.get("total_samples", 0),
            "total_classes": snapshot.get("total_classes", 0),
        })
        save_json(entries, index_path)


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _new_version_id() -> str:
    return f"{VERSION_PREFIX}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def _count_per_class(dataset_root: Path) -> Dict[str, int]:
    """Count image files per label folder, ignoring rejected/ and _ dirs."""
    counts: Dict[str, int] = {}
    if not dataset_root.exists():
        return counts
    for entry in sorted(dataset_root.iterdir()):
        if not entry.is_dir():
            continue
        if entry.name == REJECTED_DIRNAME or entry.name.startswith("_"):
            continue
        n = 0
        for f in entry.iterdir():
            if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                n += 1
        if n > 0:
            counts[entry.name] = n
    return counts


def _manifest_hash(manifest_path: Path) -> Optional[str]:
    """SHA-256 of the per-sample manifest file (None when absent)."""
    if not manifest_path.exists():
        return None
    try:
        return hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    except OSError:
        return None


__all__ = ["DatasetVersioning", "MANIFEST_FILENAME"]
