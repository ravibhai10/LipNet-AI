"""Dataset quality validation and automatic rejection pipeline.

Runs per-sample quality gates before any mouth crop is committed to disk.
Rejected samples are moved into ``dataset/rejected/<reason>/`` with a
companion JSON sidecar that records why they failed.

Quality gates (evaluated in order):

1. **Empty crop**        — variance near zero (uniform gray / black)
2. **Dark frame**        — mean intensity below threshold
3. **Blurry**            — Laplacian variance below threshold
4. **Face not detected** — caller signals MediaPipe fell back to legacy box
5. **Partially visible** — mouth box covers <MIN_FACE_COVERAGE of the frame
6. **Near-duplicate**    — perceptual hash Hamming distance ≤ MAX_HAMMING
7. **Exact duplicate**   — SHA-256 byte-level match

Every gate is independently togglable. The module is Streamlit-agnostic and
can be used from the collection pipeline, the batch validator, or any future
CLI/CI script.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from logging_setup import get_logger
from training.dataset_normalizer import scan_and_normalize_dataset

log = get_logger("validator")

# ─── Thresholds (tunable) ────────────────────────────────────────────────────

MIN_MEAN_BRIGHTNESS: float = 25.0
MIN_LAPLACIAN_VARIANCE: float = 30.0
MIN_IMAGE_VARIANCE: float = 10.0
MIN_FACE_COVERAGE: float = 0.012
MAX_HAMMING_DISTANCE: int = 6

PHASH_SIZE = 8
PHASH_DCT_SIZE = 32

REJECTED_ROOT_NAME = "rejected"
HASH_INDEX_FILENAME = "perceptual_hashes.json"
REJECTION_LOG_FILENAME = "rejection_log.json"

# ─── Rejection reasons (folder names) ────────────────────────────────────────

REASON_EMPTY = "empty_crop"
REASON_DARK = "dark_frame"
REASON_BLURRY = "blurry"
REASON_NO_FACE = "no_face_detected"
REASON_PARTIAL = "partial_visibility"
REASON_DUPLICATE = "duplicate"

ALL_REASONS = [REASON_EMPTY, REASON_DARK, REASON_BLURRY, REASON_NO_FACE,
               REASON_PARTIAL, REASON_DUPLICATE]


# ─── Data structures ─────────────────────────────────────────────────────────

@dataclass
class Rejection:
    """One failed quality gate."""
    reason: str
    detail: str = ""
    metric_name: str = ""
    metric_value: float = 0.0
    threshold: float = 0.0


@dataclass
class ValidationReport:
    """Result of validating one mouth crop."""
    accepted: bool = True
    rejections: List[Rejection] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)

    @property
    def first_rejection_reason(self) -> str:
        return self.rejections[0].reason if self.rejections else ""

    @property
    def rejection_summary(self) -> str:
        if not self.rejections:
            return "accepted"
        return "; ".join(r.reason for r in self.rejections)


# ─── Perceptual hash index ──────────────────────────────────────────────────

class _PHashIndex:
    """Persistent perceptual-hash registry for near-duplicate detection.

    Stored in ``dataset/perceptual_hashes.json``. Each entry maps a hex-encoded
    pHash string to the first file that produced it. New crops are compared
    against every stored hash; a Hamming distance ≤ MAX_HAMMING_DISTANCE means
    "near-duplicate".
    """

    def __init__(self, dataset_root: Path) -> None:
        self._path = dataset_root / HASH_INDEX_FILENAME
        self._hashes: Dict[str, str] = {}  # hex_hash -> relative_file_path
        self._load()

    def _load(self) -> None:
        if self._path.exists():
            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._hashes = raw
            except (json.JSONDecodeError, OSError):
                log.warning("Corrupt perceptual hash index, starting fresh: %s", self._path)

    def save(self) -> None:
        self._path.write_text(json.dumps(self._hashes, indent=2), encoding="utf-8")

    def is_near_duplicate(self, phash: str, exclude_path: Optional[str] = None) -> Optional[str]:
        """Return the file path of a near-duplicate, or None if unique."""
        for stored_hash, file_path in self._hashes.items():
            if exclude_path and file_path == exclude_path:
                continue
            dist = _hamming_distance_hex(phash, stored_hash)
            if dist <= MAX_HAMMING_DISTANCE:
                return file_path
        return None

    def register(self, phash: str, file_path: str) -> None:
        if phash not in self._hashes:
            self._hashes[phash] = file_path

    def remove(self, file_path: str) -> None:
        self._hashes = {h: p for h, p in self._hashes.items() if p != file_path}


# ─── Perceptual hashing helpers ──────────────────────────────────────────────

def compute_phash(gray: np.ndarray) -> str:
    """Compute an 8×8 DCT-based perceptual hash; returns hex string."""
    if gray.size == 0:
        return "0" * 16
    resized = cv2.resize(gray, (PHASH_DCT_SIZE, PHASH_DCT_SIZE),
                         interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    dct_low = dct[:PHASH_SIZE, :PHASH_SIZE]
    median = float(np.median(dct_low))
    bits = (dct_low > median).flatten()
    return _bits_to_hex(bits)


def _bits_to_hex(bits: np.ndarray) -> str:
    n = len(bits)
    hex_str = ""
    for i in range(0, n, 8):
        byte_val = 0
        for j in range(8):
            if i + j < n and bool(bits[i + j]):
                byte_val |= 1 << (7 - j)
        hex_str += f"{byte_val:02x}"
    return hex_str


def _hamming_distance_hex(h1: str, h2: str) -> int:
    """Hamming distance between two equal-length hex strings."""
    if len(h1) != len(h2):
        return max(len(h1), len(h2)) * 4
    dist = 0
    for c1, c2 in zip(h1, h2):
        dist += bin(int(c1, 16) ^ int(c2, 16)).count("1")
    return dist


# ─── Individual quality gates ────────────────────────────────────────────────

def check_empty(crop: np.ndarray) -> Optional[Rejection]:
    """Reject near-uniform crops (variance below MIN_IMAGE_VARIANCE)."""
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    variance = float(np.var(gray.astype(np.float32)))
    if variance < MIN_IMAGE_VARIANCE:
        return Rejection(
            reason=REASON_EMPTY,
            detail=f"Crop variance {variance:.2f} < {MIN_IMAGE_VARIANCE} (uniform/empty frame)",
            metric_name="variance",
            metric_value=variance,
            threshold=MIN_IMAGE_VARIANCE,
        )
    return None


def check_dark(crop: np.ndarray) -> Optional[Rejection]:
    """Reject frames where mean brightness is too low."""
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    mean_bright = float(np.mean(gray))
    if mean_bright < MIN_MEAN_BRIGHTNESS:
        return Rejection(
            reason=REASON_DARK,
            detail=f"Mean brightness {mean_bright:.1f} < {MIN_MEAN_BRIGHTNESS}",
            metric_name="brightness",
            metric_value=mean_bright,
            threshold=MIN_MEAN_BRIGHTNESS,
        )
    return None


def check_blur(crop: np.ndarray) -> Optional[Rejection]:
    """Reject blurry crops via Laplacian variance."""
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if lap_var < MIN_LAPLACIAN_VARIANCE:
        return Rejection(
            reason=REASON_BLURRY,
            detail=f"Laplacian variance {lap_var:.2f} < {MIN_LAPLACIAN_VARIANCE}",
            metric_name="blur",
            metric_value=lap_var,
            threshold=MIN_LAPLACIAN_VARIANCE,
        )
    return None


def check_face_detected(used_fallback: bool) -> Optional[Rejection]:
    """Reject when MediaPipe did not detect a face."""
    if used_fallback:
        return Rejection(
            reason=REASON_NO_FACE,
            detail="MediaPipe face landmarker failed; legacy fallback box used",
            metric_name="face_detected",
            metric_value=0.0,
            threshold=1.0,
        )
    return None


def check_partial_visibility(
    box: Optional[Tuple[int, int, int, int]],
    frame_shape: Optional[Sequence[int]],
) -> Optional[Rejection]:
    """Reject when the mouth box covers too little of the frame."""
    if box is None or frame_shape is None:
        return None
    left, top, right, bottom = box
    frame_area = float(frame_shape[0]) * float(frame_shape[1])
    if frame_area <= 0:
        return None
    mouth_area = float(max(right - left, 1)) * float(max(bottom - top, 1))
    coverage = mouth_area / frame_area
    if coverage < MIN_FACE_COVERAGE:
        return Rejection(
            reason=REASON_PARTIAL,
            detail=f"Mouth coverage {coverage:.4f} < {MIN_FACE_COVERAGE} (face partially out of frame)",
            metric_name="coverage",
            metric_value=coverage,
            threshold=MIN_FACE_COVERAGE,
        )
    return None


def check_duplicate_bytes(
    crop: np.ndarray,
    existing_hashes: set[str],
) -> Tuple[Optional[Rejection], str]:
    """Exact byte-level duplicate via SHA-256.

    Returns ``(Rejection, sha)`` if duplicate, ``(None, sha)`` otherwise.
    The sha is always returned so callers can register it after acceptance.
    """
    buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
    sha = hashlib.sha256(buf.tobytes()).hexdigest()
    if sha in existing_hashes:
        return Rejection(
            reason=REASON_DUPLICATE,
            detail=f"Exact SHA-256 duplicate detected ({sha[:12]}…)",
            metric_name="sha256",
            metric_value=0.0,
            threshold=0.0,
        ), sha
    return None, sha


# ─── Main validation entry point ─────────────────────────────────────────────

class DatasetValidator:
    """Validate a batch of crops (e.g. a 30-frame word burst) or a single crop.

    Maintains an in-memory perceptual hash index for the session and persists
    it to disk on demand.  The index is shared across the entire dataset so
    recordings from different sessions are still cross-checked.
    """

    def __init__(self, dataset_root: Path) -> None:
        self._root = dataset_root
        self._rejected_root = dataset_root / REJECTED_ROOT_NAME
        self._phash_index = _PHashIndex(dataset_root)
        self._byte_hashes: set[str] = self._load_byte_hashes()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate_single(
        self,
        crop: np.ndarray,
        *,
        used_fallback: bool = False,
        box: Optional[Tuple[int, int, int, int]] = None,
        frame_shape: Optional[Sequence[int]] = None,
        label: str = "",
        hard_only: bool = False,
    ) -> ValidationReport:
        """Run quality gates on one crop and return the report.

        With ``hard_only=False`` (default) every gate runs: empty, dark, blur,
        no-face, partial visibility and duplicates.

        With ``hard_only=True`` only the **wrong/blurry** gates run — empty
        crop, dark frame, blur and no-face.  Partial visibility and duplicate
        checks are skipped, because a small mouth or a near-identical neighbour
        is still a valid *continuous* frame that the LSTM needs.  This matches
        the dataset-ingestion philosophy: quality issues reduce a score, they
        never silently delete usable frames.

        Does NOT save anything — callers decide what to do with rejections.
        """
        gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        report = ValidationReport()

        # 1. Empty crop
        r = check_empty(crop)
        if r:
            report.rejections.append(r)
            report.accepted = False

        # 2. Dark frame
        r = check_dark(crop)
        if r:
            report.rejections.append(r)
            report.accepted = False

        # 3. Blur
        r = check_blur(crop)
        if r:
            report.rejections.append(r)
            report.accepted = False

        # 4. No face
        r = check_face_detected(used_fallback)
        if r:
            report.rejections.append(r)
            report.accepted = False

        # 5. Partial visibility — only when full validation is requested.
        #    A small-but-visible mouth is NOT a wrong image; it is a valid
        #    frame for temporal (LSTM) training.
        if not hard_only:
            r = check_partial_visibility(box, frame_shape)
            if r:
                report.rejections.append(r)
                report.accepted = False

        # 6/7. Duplicates — only when full validation is requested.  Consecutive
        #    near-identical frames are exactly what a continuous recording looks
        #    like, so they must never be dropped as "duplicates".
        if not hard_only:
            dup_rejection, sha = check_duplicate_bytes(crop, self._byte_hashes)
            report.metrics["_sha256"] = sha
            if dup_rejection is not None:
                report.rejections.append(dup_rejection)
                report.accepted = False

        phash = compute_phash(gray)
        report.metrics["phash"] = float(int(phash, 16) % 10**6)
        report.metrics["brightness"] = float(np.mean(gray))
        report.metrics["blur"] = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        report.metrics["variance"] = float(np.var(gray.astype(np.float32)))

        if box is not None and frame_shape is not None:
            left, top, right, bottom = box
            frame_area = float(frame_shape[0]) * float(frame_shape[1])
            mouth_area = float(max(right - left, 1)) * float(max(bottom - top, 1))
            report.metrics["coverage"] = mouth_area / max(frame_area, 1.0)

        if not hard_only:
            dup_path = self._phash_index.is_near_duplicate(phash)
            if dup_path:
                report.rejections.append(Rejection(
                    reason=REASON_DUPLICATE,
                    detail=f"Near-duplicate of {dup_path} (pHash Hamming ≤ {MAX_HAMMING_DISTANCE})",
                    metric_name="phash_dup",
                    metric_value=0.0,
                    threshold=float(MAX_HAMMING_DISTANCE),
                ))
                report.accepted = False

        return report

    def validate_batch(
        self,
        crops: List[np.ndarray],
        *,
        used_fallback_flags: Optional[List[bool]] = None,
        boxes: Optional[List[Optional[Tuple[int, int, int, int]]]] = None,
        frame_shape: Optional[Sequence[int]] = None,
        label: str = "",
    ) -> List[ValidationReport]:
        """Validate each crop in a batch (e.g. a 30-frame word burst).

        Within-batch near-duplicates are also checked: a frame that is a
        near-duplicate of an earlier frame *in the same burst* is rejected.
        """
        n = len(crops)
        reports: List[ValidationReport] = []
        batch_phashes: List[str] = []

        for i in range(n):
            used_fb = (used_fallback_flags[i] if used_fallback_flags else False)
            box = (boxes[i] if boxes else None)

            report = self.validate_single(
                crops[i],
                used_fallback=used_fb,
                box=box,
                frame_shape=frame_shape,
                label=label,
            )

            # Extra intra-batch duplicate check (skip the first frame)
            gray = crops[i] if crops[i].ndim == 2 else cv2.cvtColor(crops[i], cv2.COLOR_BGR2GRAY)
            current_phash = compute_phash(gray)
            if i > 0:
                for j, prev_phash in enumerate(batch_phashes):
                    if _hamming_distance_hex(current_phash, prev_phash) <= 3:
                        report.rejections.append(Rejection(
                            reason=REASON_DUPLICATE,
                            detail=f"Intra-burst duplicate of frame {j}",
                            metric_name="intra_burst_dup",
                            metric_value=float(_hamming_distance_hex(current_phash, prev_phash)),
                            threshold=3.0,
                        ))
                        report.accepted = False
                        break
            batch_phashes.append(current_phash)
            reports.append(report)

        return reports

    def register_accepted(
        self,
        crop: np.ndarray,
        file_path: str,
        report: ValidationReport,
    ) -> None:
        """Register a successfully saved crop in the hash indexes."""
        gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        phash = compute_phash(gray)
        self._phash_index.register(phash, file_path)
        sha = report.metrics.get("_sha256")
        if sha:
            self._byte_hashes.add(str(sha))

    def save_index(self) -> None:
        """Persist the perceptual hash index to disk."""
        self._phash_index.save()

    def reject_and_move(
        self,
        crop: np.ndarray,
        label: str,
        report: ValidationReport,
        source_path: Optional[Path] = None,
    ) -> Path:
        """Move (or save) a rejected crop into dataset/rejected/<reason>/.

        Returns the path where the rejected file was written.
        """
        reason = report.first_rejection_reason or "unknown"
        reason_dir = self._rejected_root / reason
        reason_dir.mkdir(parents=True, exist_ok=True)

        timestamp = _now_timestamp()
        clean_label = label or "unknown"
        out_name = f"{clean_label}_{timestamp}.jpg"
        out_path = reason_dir / out_name

        cv2.imwrite(str(out_path), crop)

        # Save sidecar metadata
        sidecar = out_path.with_suffix(".json")
        sidecar_data = {
            "label": clean_label,
            "reason": reason,
            "detail": report.rejections[0].detail if report.rejections else "",
            "all_reasons": report.rejection_summary,
            "metrics": {k: round(v, 4) for k, v in report.metrics.items()
                        if not k.startswith("_")},
            "saved_at": _now_iso(),
        }
        sidecar.write_text(json.dumps(sidecar_data, indent=2), encoding="utf-8")

        # Remove source file if provided
        if source_path and source_path.exists():
            try:
                source_path.unlink()
            except OSError:
                pass

        return out_path

    def save_rejection_log(self, entries: List[Dict[str, Any]]) -> None:
        """Append entries to the persistent rejection log."""
        log_path = self._rejected_root / REJECTION_LOG_FILENAME
        self._rejected_root.mkdir(parents=True, exist_ok=True)
        existing: List[Dict[str, Any]] = []
        if log_path.exists():
            try:
                existing = json.loads(log_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                existing = []
        existing.extend(entries)
        log_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_byte_hashes(self) -> set[str]:
        """Scan dataset for all existing JPGs and build SHA-256 set."""
        hashes: set[str] = set()
        if not self._root.exists():
            return hashes
        for fpath in self._root.rglob("*.jpg"):
            try:
                data = fpath.read_bytes()
                hashes.add(hashlib.sha256(data).hexdigest())
            except OSError:
                continue
        return hashes


# ─── Dataset statistics builder ──────────────────────────────────────────────

@dataclass
class ClassStats:
    """Statistics for a single dataset class."""
    label: str
    sample_count: int = 0
    mean_brightness: float = 0.0
    mean_blur: float = 0.0
    mean_variance: float = 0.0
    file_sizes_kb: List[float] = field(default_factory=list)
    dimensions: List[Tuple[int, int]] = field(default_factory=list)


@dataclass
class DatasetStats:
    """Aggregate statistics for the entire dataset."""
    total_samples: int = 0
    total_classes: int = 0
    per_class: List[ClassStats] = field(default_factory=list)
    overall_mean_brightness: float = 0.0
    overall_mean_blur: float = 0.0
    balance_ratio: float = 0.0  # min/max
    balance_warning: str = ""
    rejected_counts: Dict[str, int] = field(default_factory=dict)


class DatasetStatsBuilder:
    """Build comprehensive statistics for a dataset/<label>/ directory tree.

    Uses the dataset normalizer to:
    1. Parse every dataset folder name and remove only the LAST numeric suffix
       (e.g., "you_1" → "you", "thank_you_12" → "thank_you")
    2. Merge all recording folders belonging to the same class
    3. Report statistics at the normalized class level
    """

    def __init__(self, dataset_root: Path) -> None:
        self._root = dataset_root

    def build(self) -> DatasetStats:
        stats = DatasetStats()

        # Use the normalizer to get normalized classes
        class_map, class_names = scan_and_normalize_dataset(self._root)

        counts: List[int] = []
        all_brightness: List[float] = []
        all_blur: List[float] = []

        for class_name in class_names:
            class_info = class_map[class_name]
            cs = ClassStats(label=class_name)
            brightness_vals: List[float] = []
            blur_vals: List[float] = []

            # Iterate over all frames from all recordings in this class
            for recording in class_info.recordings:
                for fpath in recording.frame_paths:
                    if not fpath.is_file() or fpath.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                        continue
                    img = cv2.imread(str(fpath), cv2.IMREAD_GRAYSCALE)
                    if img is None:
                        continue
                    cs.sample_count += 1
                    cs.file_sizes_kb.append(fpath.stat().st_size / 1024.0)
                    cs.dimensions.append((img.shape[0], img.shape[1]))

                    bright = float(np.mean(img))
                    blur = float(cv2.Laplacian(img, cv2.CV_64F).var())
                    var = float(np.var(img.astype(np.float32)))

                    brightness_vals.append(bright)
                    blur_vals.append(blur)
                    all_brightness.append(bright)
                    all_blur.append(blur)

            if brightness_vals:
                cs.mean_brightness = float(np.mean(brightness_vals))
            if blur_vals:
                cs.mean_blur = float(np.mean(blur_vals))

            counts.append(cs.sample_count)

            if cs.sample_count > 0:
                stats.per_class.append(cs)

        # Rejected counts (unchanged - these are already in rejected/ folders)
        for reason_dir in (self._root / REJECTED_ROOT_NAME).iterdir():
            if reason_dir.is_dir():
                n = sum(1 for f in reason_dir.iterdir()
                        if f.is_file() and f.suffix.lower() == ".jpg")
                if n > 0:
                    stats.rejected_counts[reason_dir.name] = n

        # Overall metrics
        stats.total_samples = sum(counts)
        stats.total_classes = len(stats.per_class)
        if all_brightness:
            stats.overall_mean_brightness = float(np.mean(all_brightness))
        if all_blur:
            stats.overall_mean_blur = float(np.mean(all_blur))
        if counts:
            stats.balance_ratio = min(counts) / max(counts) if max(counts) > 0 else 0.0
            if stats.balance_ratio < 0.3 and stats.total_classes > 1:
                stats.balance_warning = (
                    f"Class imbalance detected: ratio = {stats.balance_ratio:.1%}. "
                    f"Consider collecting more samples for underrepresented classes."
                )

        if all_brightness:
            stats.overall_mean_brightness = float(np.mean(all_brightness))
        if all_blur:
            stats.overall_mean_blur = float(np.mean(all_blur))
        non_zero_counts = [c for c in counts if c > 0]
        if non_zero_counts:
            min_c, max_c = min(non_zero_counts), max(non_zero_counts)
            stats.balance_ratio = min_c / max_c if max_c > 0 else 0.0
            if stats.balance_ratio < 0.25:
                stats.balance_warning = (
                    f"Severe class imbalance: smallest class has {min_c} "
                    f"samples vs largest with {max_c} "
                    f"(ratio {stats.balance_ratio:.1%}). "
                    f"Collect more samples for underrepresented classes."
                )
            elif stats.balance_ratio < 0.50:
                stats.balance_warning = (
                    f"Moderate class imbalance: ratio {stats.balance_ratio:.1%} "
                    f"({min_c} vs {max_c} samples). "
                    f"Consider collecting more samples for smaller classes."
                )

        # Rejected counts
        rejected_root = self._root / REJECTED_ROOT_NAME
        if rejected_root.exists():
            for reason_dir in rejected_root.iterdir():
                if reason_dir.is_dir():
                    n = sum(1 for f in reason_dir.iterdir()
                            if f.is_file() and f.suffix.lower() == ".jpg")
                    if n > 0:
                        stats.rejected_counts[reason_dir.name] = n

        return stats


# ─── Utility ─────────────────────────────────────────────────────────────────

def _now_timestamp() -> str:
    from datetime import datetime
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def _now_iso() -> str:
    from datetime import datetime
    return datetime.now().isoformat(timespec="seconds")


__all__ = [
    "ALL_REASONS",
    "DatasetStats",
    "DatasetStatsBuilder",
    "DatasetValidator",
    "Rejection",
    "ValidationReport",
    "compute_phash",
    "MIN_FACE_COVERAGE",
    "MIN_IMAGE_VARIANCE",
    "MIN_LAPLACIAN_VARIANCE",
    "MIN_MEAN_BRIGHTNESS",
]
