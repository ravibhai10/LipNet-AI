"""AI-powered dataset inspector — per-label quality audit for mouth-crop data.

For every label in ``dataset/<label>/`` and for the dataset as a whole it
computes:

- samples, duplicate %, blur %, rejected samples
- brightness / contrast / mouth-size / speaking-speed distributions
- recording sessions (timestamp-burst clustering)
- unique speakers (perceptual-hash clustering estimate)
- a 0-100 composite quality score with a per-component breakdown

Because the dataset stores only mouth-crop images (no audio, no identity
metadata), **sessions, speakers and speaking speed are estimated**:

- *Sessions*   — samples are grouped into recording bursts when the gap
  between consecutive timestamps exceeds ``SESSION_GAP_SECONDS``.
- *Speakers*   — each session is summarised by a representative perceptual
  hash; sessions whose representatives are within a Hamming distance of
  ``SPEAKER_CLUSTER_THRESHOLD`` are merged into one estimated speaker.
- *Speed*      — within a session the mean absolute difference between
  consecutive (32x32) frames is used as a mouth-motion energy proxy; values
  are binned slow / medium / fast using dataset-wide percentiles.

The estimates are clearly flagged in the report's methodology section.

Outputs:
- ``dataset/stats/inspection.json``  — machine-readable report
- matplotlib charts  ->  ``reports/dataset_inspector/<run_id>/*.png``
- ``DatasetInspection``  ->  consumed by ``pipeline.dataset_report``
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from dataset_validator import (
    MAX_HAMMING_DISTANCE,
    MIN_LAPLACIAN_VARIANCE,
    REJECTED_ROOT_NAME,
    compute_phash,
    _hamming_distance_hex,
)
from training.utils import load_json, log, save_json

# ---------------------------------------------------------------------------
# Tunable inspection parameters
# ---------------------------------------------------------------------------

SESSION_GAP_SECONDS: float = 60.0       # gap that separates two recording sessions
TARGET_SAMPLES: int = 100               # per-label target sample count
SPEAKER_CLUSTER_THRESHOLD: int = 10     # phash Hamming distance for speaker merge
SPEED_PERCENTILES: Tuple[float, float] = (33.0, 66.0)
MOUTH_SIZE_COV_WARN: float = 0.12       # coefficient-of-variation angle-diversity proxy
FULL_FRAME_MIN_AREA: int = 120_000      # crops above this are full frames, not mouths
DUP_PCT_WARN: float = 8.0
BLUR_PCT_WARN: float = 12.0
BRIGHTNESS_LOW: float = 35.0
BRIGHTNESS_HIGH: float = 245.0
MOTION_DOWNSAMPLE: int = 32

# Quality-score component weights (sum = 100).
_W_SAMPLES = 25
_W_DUP = 15
_W_BLUR = 10
_W_LIGHT = 15
_W_SPEAKERS = 20
_W_SESSIONS = 10
_W_SPEED = 5

# Validated categorical palette (fixed order, never cycled) — see dataviz.
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
               "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
_OTHER_COLOR = "#9a9a97"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
_TIMESTAMP_RE = re.compile(r"(\d{8})[-_](\d{6})")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SampleFeatures:
    """Features extracted from one mouth-crop image."""

    file: str
    label: str
    ts: Optional[datetime] = None
    session_id: Optional[int] = None
    brightness: float = 0.0
    contrast: float = 0.0
    blur: float = 0.0
    width: int = 0
    height: int = 0
    phash: str = ""
    motion: float = -1.0          # inter-frame motion energy; -1 = unavailable
    is_full_frame: bool = False


@dataclass
class LabelReport:
    """Per-label metric summary."""

    label: str
    samples: int = 0
    duplicate_pct: float = 0.0
    blur_pct: float = 0.0
    full_frame_count: int = 0
    brightness_mean: float = 0.0
    brightness_std: float = 0.0
    contrast_mean: float = 0.0
    contrast_std: float = 0.0
    mouth_w_mean: float = 0.0
    mouth_w_std: float = 0.0
    mouth_h_mean: float = 0.0
    mouth_h_std: float = 0.0
    mouth_area_mean: float = 0.0
    speed_slow: int = 0
    speed_medium: int = 0
    speed_fast: int = 0
    recording_sessions: int = 0
    unique_speakers: int = 0
    rejected_samples: int = 0
    quality_score: float = 0.0
    score_breakdown: Dict[str, float] = field(default_factory=dict)
    recommendations: List[str] = field(default_factory=list)


@dataclass
class DatasetInspection:
    """Full inspection result, serialisable to JSON."""

    computed_at: str = ""
    dataset_root: str = ""
    total_samples: int = 0
    total_classes: int = 0
    balance_ratio: float = 0.0
    overall_score: float = 0.0
    grade: str = ""
    labels: List[LabelReport] = field(default_factory=list)
    rejected_by_reason: Dict[str, int] = field(default_factory=dict)
    recommendations: List[str] = field(default_factory=list)
    correlation_metrics: List[str] = field(default_factory=list)
    correlation: Optional[List[List[float]]] = None
    charts: Dict[str, str] = field(default_factory=dict)   # name -> filename
    methodology: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "computed_at": self.computed_at,
            "dataset_root": self.dataset_root,
            "total_samples": self.total_samples,
            "total_classes": self.total_classes,
            "balance_ratio": round(self.balance_ratio, 4),
            "overall_score": round(self.overall_score, 1),
            "grade": self.grade,
            "labels": [lr.__dict__ for lr in self.labels],
            "rejected_by_reason": self.rejected_by_reason,
            "recommendations": self.recommendations,
            "correlation_metrics": self.correlation_metrics,
            "correlation": self.correlation,
            "methodology": self.methodology,
        }
        return d


# ---------------------------------------------------------------------------
# Timestamp / session helpers
# ---------------------------------------------------------------------------

def _parse_timestamp(filename: str, manifest_map: Dict[str, str]) -> Optional[datetime]:
    """Parse a recording timestamp from a filename or the saved_samples manifest."""
    m = _TIMESTAMP_RE.search(filename)
    if m:
        try:
            return datetime.strptime(f"{m.group(1)}T{m.group(2)}", "%Y%m%dT%H%M%S")
        except ValueError:
            pass
    saved = manifest_map.get(Path(filename).name)
    if saved:
        try:
            return datetime.fromisoformat(saved)
        except ValueError:
            pass
    return None


def _cluster_sessions(timestamps: List[Optional[datetime]]) -> List[Optional[int]]:
    """Assign a session id to each sample by clustering timestamp bursts.

    Samples with a missing timestamp inherit the nearest known session (or are
    grouped with the previous known one).  A gap > ``SESSION_GAP_SECONDS``
    starts a new session.
    """
    ids: List[Optional[int]] = [None] * len(timestamps)
    session_id = 0
    last_ts: Optional[datetime] = None
    for i, ts in enumerate(timestamps):
        if ts is None:
            ids[i] = session_id if last_ts is not None else None
            continue
        if last_ts is not None and (ts - last_ts).total_seconds() > SESSION_GAP_SECONDS:
            session_id += 1
        ids[i] = session_id
        last_ts = ts
    return ids


def _session_motion(samples: List[SampleFeatures]) -> None:
    """Compute per-session mean inter-frame motion and assign to each sample.

    Frames within a session are sorted by timestamp; motion is the mean
    absolute difference of consecutive downsampled grayscale crops.  Samples in
    single-frame sessions (or with no timestamp) keep ``motion = -1``.
    """
    by_session: Dict[int, List[SampleFeatures]] = {}
    for s in samples:
        if s.session_id is not None:
            by_session.setdefault(s.session_id, []).append(s)

    for sess, members in by_session.items():
        ordered = sorted(members, key=lambda s: s.ts or datetime.max)
        if len(ordered) < 2:
            continue
        frames = []
        for s in ordered:
            gray = _read_gray(s.file)
            if gray is None:
                continue
            gray = cv2.resize(gray, (MOTION_DOWNSAMPLE, MOTION_DOWNSAMPLE))
            frames.append(gray.astype(np.float32))
        if len(frames) < 2:
            continue
        diffs = [float(np.mean(np.abs(frames[i] - frames[i - 1])))
                 for i in range(1, len(frames))]
        motion = float(np.mean(diffs)) if diffs else -1.0
        for s in members:
            s.motion = motion


def _read_gray(path: str) -> Optional[np.ndarray]:
    try:
        return cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def _extract_sample_features(label_dir: Path, manifest_map: Dict[str, str],
                             ) -> List[SampleFeatures]:
    """Extract image features for every crop in one label directory."""
    samples: List[SampleFeatures] = []
    for fpath in sorted(label_dir.iterdir()):
        if not fpath.is_file() or fpath.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        gray = _read_gray(str(fpath))
        if gray is None or gray.size == 0:
            continue
        h, w = gray.shape
        is_full = int(w) * int(h) >= FULL_FRAME_MIN_AREA or max(h, w) > 400
        samples.append(SampleFeatures(
            file=str(fpath),
            label=label_dir.name,
            ts=_parse_timestamp(fpath.name, manifest_map),
            brightness=float(np.mean(gray)),
            contrast=float(np.std(gray)),
            blur=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            width=int(w),
            height=int(h),
            phash=compute_phash(gray),
            is_full_frame=is_full,
        ))
    samples.sort(key=lambda s: (s.ts is None, s.ts or datetime.min, s.file))
    return samples


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------

def _count_duplicates(samples: List[SampleFeatures]) -> int:
    """Count within-label perceptual near-duplicates (pHash Hamming <= threshold)."""
    representatives: List[str] = []
    duplicates = 0
    for s in samples:
        if not s.phash:
            continue
        if any(_hamming_distance_hex(s.phash, rep) <= MAX_HAMMING_DISTANCE
               for rep in representatives):
            duplicates += 1
        else:
            representatives.append(s.phash)
    return duplicates


def _estimate_speakers(samples: List[SampleFeatures]) -> int:
    """Estimate unique speakers from per-session perceptual-hash clustering.

    Each recording session is summarised by the modal perceptual hash of its
    members; sessions whose representatives are within a Hamming distance of
    ``SPEAKER_CLUSTER_THRESHOLD`` are merged into a single estimated speaker.
    """
    if not samples:
        return 0
    by_session: Dict[int, List[SampleFeatures]] = {}
    for s in samples:
        if s.session_id is not None:
            by_session.setdefault(s.session_id, []).append(s)

    representatives: List[str] = []
    if by_session:
        for sess, members in by_session.items():
            phashes = [m.phash for m in members if m.phash]
            if not phashes:
                continue
            # Modal hash = most common representative.
            counts: Dict[str, int] = {}
            for p in phashes:
                counts[p] = counts.get(p, 0) + 1
            rep = max(counts, key=counts.get)
            if not any(_hamming_distance_hex(rep, r) <= SPEAKER_CLUSTER_THRESHOLD
                       for r in representatives):
                representatives.append(rep)
    if not representatives:
        return 1 if samples else 0
    return len(representatives)


# ---------------------------------------------------------------------------
# Quality score
# ---------------------------------------------------------------------------

def _quality_score(label: LabelReport) -> Tuple[float, Dict[str, float]]:
    """Composite 0-100 quality score with a per-component breakdown."""
    parts: Dict[str, float] = {}

    # Sample sufficiency.
    shortfall = max(0.0, 1.0 - label.samples / float(TARGET_SAMPLES))
    parts["samples"] = _W_SAMPLES * min(1.0, shortfall)

    # Duplicates.
    if label.duplicate_pct > DUP_PCT_WARN:
        parts["duplicates"] = _W_DUP * min(1.0, (label.duplicate_pct - DUP_PCT_WARN) / 12.0)
    else:
        parts["duplicates"] = 0.0

    # Blur.
    if label.blur_pct > BLUR_PCT_WARN:
        parts["blur"] = _W_BLUR * min(1.0, (label.blur_pct - BLUR_PCT_WARN) / 15.0)
    else:
        parts["blur"] = 0.0

    # Lighting.
    b = label.brightness_mean
    if b < BRIGHTNESS_LOW:
        parts["lighting"] = _W_LIGHT * min(1.0, (BRIGHTNESS_LOW - b) / BRIGHTNESS_LOW)
    elif b > BRIGHTNESS_HIGH:
        parts["lighting"] = _W_LIGHT * min(1.0, (b - BRIGHTNESS_HIGH) / 10.0)
    else:
        parts["lighting"] = 0.0

    # Speaker / session diversity.
    parts["speakers"] = _W_SPEAKERS * (2.0 - label.unique_speakers) / 2.0 \
        if label.unique_speakers < 2 else 0.0
    parts["sessions"] = _W_SESSIONS * (2.0 - label.recording_sessions) / 2.0 \
        if label.recording_sessions < 2 else 0.0

    # Speech-rate diversity.
    speed_penalty = 0.0
    has_motion = (label.speed_slow + label.speed_medium + label.speed_fast) > 0
    if has_motion:
        if label.speed_slow == 0:
            speed_penalty += _W_SPEED / 2.0
        if label.speed_fast == 0:
            speed_penalty += _W_SPEED / 2.0
    parts["speed"] = speed_penalty

    total_penalty = sum(parts.values())
    score = max(0.0, 100.0 - total_penalty)
    return round(score, 1), {k: round(v, 1) for k, v in parts.items()}


def _grade(score: float) -> str:
    if score >= 90:
        return "A"
    if score >= 75:
        return "B"
    if score >= 60:
        return "C"
    if score >= 40:
        return "D"
    return "F"


def _recommendations_label(label: LabelReport) -> List[str]:
    """Rule-based recommendations for one label."""
    recs: List[str] = []
    if label.samples < TARGET_SAMPLES:
        recs.append(f"Collect more data ({label.samples}/{TARGET_SAMPLES} samples)")
    if label.duplicate_pct > DUP_PCT_WARN:
        recs.append(f"Remove duplicates ({label.duplicate_pct:.1f}% near-duplicates)")
    if label.brightness_mean < BRIGHTNESS_LOW:
        recs.append(f"Increase lighting (mean brightness {label.brightness_mean:.0f})")
    if label.unique_speakers < 2:
        recs.append(f"Need more speakers (estimated {label.unique_speakers})")
    if label.samples > 0 and label.mouth_area_mean > 0:
        w_cov = label.mouth_w_std / label.mouth_w_mean if label.mouth_w_mean else 0.0
        h_cov = label.mouth_h_std / label.mouth_h_mean if label.mouth_h_mean else 0.0
        cov = (w_cov + h_cov) / 2.0
        if cov < MOUTH_SIZE_COV_WARN:
            recs.append("Need more angles (low mouth-size/pose variation)")
    if (label.speed_slow + label.speed_medium + label.speed_fast) > 0:
        if label.speed_slow == 0:
            recs.append("Need more slow speech")
        if label.speed_fast == 0:
            recs.append("Need more fast speech")
    return recs


def _recommendations_global(labels: List[LabelReport]) -> List[str]:
    """Aggregate the most urgent recommendations across labels."""
    triggers = {"Collect more data": 0, "Remove duplicates": 0,
                "Increase lighting": 0, "Need more speakers": 0,
                "Need more angles": 0, "Need more fast speech": 0,
                "Need more slow speech": 0}
    for lr in labels:
        for rec in lr.recommendations:
            for key in triggers:
                if rec.startswith(key):
                    triggers[key] += 1
                    break
    recs: List[str] = []
    n = len(labels) or 1
    mapping = {
        "Collect more data": "Collect more data",
        "Remove duplicates": "Remove duplicates",
        "Increase lighting": "Increase lighting",
        "Need more speakers": "Need more speakers",
        "Need more angles": "Need more angles",
        "Need more fast speech": "Need more fast speech",
        "Need more slow speech": "Need more slow speech",
    }
    for key, count in triggers.items():
        if count >= max(1, n // 2):
            recs.append(f"{mapping[key]} ({count}/{n} labels affected)")
    return recs


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def inspect_dataset(dataset_root: Path, *, use_motion: bool = True,
                    charts_dir: Optional[Path] = None,
                    ) -> DatasetInspection:
    """Run the full inspection and return the result (and persist JSON).

    When ``charts_dir`` is provided, the matplotlib charts (pie / histograms /
    heatmap / correlation matrix) are written there and referenced by name in
    ``inspection.charts``.
    """
    dataset_root = Path(dataset_root)
    started = time.monotonic()
    inspection = DatasetInspection(
        computed_at=datetime.now().isoformat(timespec="seconds"),
        dataset_root=str(dataset_root),
    )
    manifest_map = _load_manifest_map(dataset_root)

    rejected_by_label, rejected_by_reason = _scan_rejected(dataset_root)

    label_dirs = sorted(
        d for d in dataset_root.iterdir()
        if d.is_dir() and d.name != REJECTED_ROOT_NAME
        and not d.name.startswith("_")
    )

    all_motions: List[float] = []
    label_sets: List[Tuple[LabelReport, List[SampleFeatures]]] = []
    for d in label_dirs:
        samples = _extract_sample_features(d, manifest_map)
        if not samples:
            continue
        inspection.total_samples += len(samples)

        # Sessions + motion.
        ids = _cluster_sessions([s.ts for s in samples])
        for s, sid in zip(samples, ids):
            s.session_id = sid
        if use_motion:
            _session_motion(samples)
            all_motions.extend(s.motion for s in samples if s.motion >= 0)

        # Per-label aggregation (speed bins filled in once global percentiles
        # are known, so labels are comparable).
        lr = _aggregate_label(samples, rejected_by_label)
        inspection.labels.append(lr)
        label_sets.append((lr, samples))

    inspection.total_classes = len(inspection.labels)
    inspection.rejected_by_reason = rejected_by_reason
    inspection.balance_ratio = _balance_ratio(inspection.labels)

    # Speed bins use dataset-wide percentiles so labels are comparable.
    lo, hi = _speed_thresholds(all_motions)
    for lr, samples in label_sets:
        slow, med, fast = _bin_speeds(samples, lo, hi)
        lr.speed_slow, lr.speed_medium, lr.speed_fast = slow, med, fast

    # Scores + recommendations.
    for lr in inspection.labels:
        lr.quality_score, lr.score_breakdown = _quality_score(lr)
        lr.recommendations = _recommendations_label(lr)
    inspection.recommendations = _recommendations_global(inspection.labels)

    # Overall score = sample-count-weighted mean of label scores.
    total = inspection.total_samples or 1
    inspection.overall_score = round(
        sum(lr.quality_score * lr.samples for lr in inspection.labels) / total, 1)
    inspection.grade = _grade(inspection.overall_score)

    # Correlation across per-label metrics.
    inspection.correlation_metrics, inspection.correlation = \
        _correlation_matrix(inspection.labels)

    inspection.methodology = _methodology_note()

    if charts_dir is not None:
        generate_charts(inspection, label_sets, Path(charts_dir))

    # Persist.
    out = dataset_root / "stats" / "inspection.json"
    save_json(inspection.to_dict(), out)
    log.info("Inspection written: %s (score %.1f, %d classes, %.1fs)",
             out, inspection.overall_score, inspection.total_classes,
             time.monotonic() - started)
    return inspection


def _aggregate_label(samples: List[SampleFeatures],
                     rejected_by_label: Dict[str, int]) -> LabelReport:
    """Collapse sample features into a per-label metric summary."""
    lr = LabelReport(label=samples[0].label, samples=len(samples))
    lr.rejected_samples = int(rejected_by_label.get(lr.label, 0))

    dup_count = _count_duplicates(samples)
    lr.duplicate_pct = round(dup_count / len(samples) * 100.0, 2)

    mouths = [s for s in samples if not s.is_full_frame]
    blur_count = sum(1 for s in samples if s.blur < MIN_LAPLACIAN_VARIANCE)
    lr.blur_pct = round(blur_count / len(samples) * 100.0, 2)
    lr.full_frame_count = len(samples) - len(mouths)

    b = [s.brightness for s in samples]
    c = [s.contrast for s in samples]
    lr.brightness_mean = round(float(np.mean(b)), 2)
    lr.brightness_std = round(float(np.std(b)), 2)
    lr.contrast_mean = round(float(np.mean(c)), 2)
    lr.contrast_std = round(float(np.std(c)), 2)

    if mouths:
        w = [s.width for s in mouths]
        h = [s.height for s in mouths]
        lr.mouth_w_mean = round(float(np.mean(w)), 1)
        lr.mouth_w_std = round(float(np.std(w)), 1)
        lr.mouth_h_mean = round(float(np.mean(h)), 1)
        lr.mouth_h_std = round(float(np.std(h)), 1)
        lr.mouth_area_mean = round(float(np.mean([s.width * s.height for s in mouths])), 1)

    sessions = {s.session_id for s in samples if s.session_id is not None}
    lr.recording_sessions = len(sessions) or (1 if samples else 0)
    lr.unique_speakers = _estimate_speakers(samples)
    return lr


def _speed_thresholds(motions: List[float]) -> Tuple[float, float]:
    """Global slow/medium/fast thresholds from dataset-wide motion percentiles."""
    if not motions or len(motions) < 3:
        return 0.0, 0.0
    lo = float(np.percentile(motions, SPEED_PERCENTILES[0]))
    hi = float(np.percentile(motions, SPEED_PERCENTILES[1]))
    return lo, max(hi, lo + 1e-6)


def _bin_speeds(samples: List[SampleFeatures], lo: float, hi: float,
                ) -> Tuple[int, int, int]:
    """Count each sample's motion into slow / medium / fast using the global cutoffs."""
    if lo <= 0.0 or hi <= lo:
        return 0, 0, 0
    slow = med = fast = 0
    for s in samples:
        if s.motion < 0:
            continue
        if s.motion < lo:
            slow += 1
        elif s.motion > hi:
            fast += 1
        else:
            med += 1
    return slow, med, fast


def _balance_ratio(labels: List[LabelReport]) -> float:
    counts = [lr.samples for lr in labels if lr.samples > 0]
    if not counts or len(counts) < 2:
        return 1.0 if counts else 0.0
    return min(counts) / max(counts)


def _correlation_matrix(labels: List[LabelReport]) -> Tuple[List[str], Optional[List[List[float]]]]:
    """Pearson correlation between per-label metric columns (needs >= 3 labels)."""
    if len(labels) < 3:
        return [], None
    metrics = ["samples", "duplicate_pct", "blur_pct", "brightness_mean",
               "contrast_mean", "mouth_area_mean", "recording_sessions",
               "unique_speakers", "quality_score"]
    rows = np.array([[getattr(lr, m) for m in metrics] for lr in labels], dtype=np.float64)
    try:
        corr = np.corrcoef(rows.T)
    except Exception:  # noqa: BLE001
        return metrics, None
    if not np.all(np.isfinite(corr)):
        return metrics, None
    return metrics, corr.round(3).tolist()


def _load_manifest_map(dataset_root: Path) -> Dict[str, str]:
    """Map filename -> saved_at from the (possibly stale) saved_samples manifest."""
    manifest = dataset_root / "saved_samples.json"
    if not manifest.exists():
        return {}
    try:
        records = load_json(manifest) or []
    except Exception:  # noqa: BLE001
        return {}
    return {str(r.get("file", "")).replace("\\", "/").split("/")[-1]: r.get("saved_at", "")
            for r in records if r.get("file") and r.get("saved_at")}


def _scan_rejected(dataset_root: Path) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Read rejected-sample sidecars: per-label counts and per-reason counts."""
    rejected_root = dataset_root / REJECTED_ROOT_NAME
    by_label: Dict[str, int] = {}
    by_reason: Dict[str, int] = {}
    if not rejected_root.is_dir():
        return by_label, by_reason
    for reason_dir in sorted(rejected_root.iterdir()):
        if not reason_dir.is_dir():
            continue
        reason = reason_dir.name
        count = 0
        for f in sorted(reason_dir.iterdir()):
            if f.suffix.lower() == ".json":
                try:
                    rec = load_json(f) or {}
                    lbl = rec.get("label")
                    if lbl:
                        by_label[lbl] = by_label.get(lbl, 0) + 1
                except Exception:  # noqa: BLE001
                    pass
                count += 1
            elif f.suffix.lower() in IMAGE_EXTENSIONS:
                count += 1
        by_reason[reason] = count
    return by_label, by_reason


# ---------------------------------------------------------------------------
# Chart generation (matplotlib, dataviz-consistent styling)
# ---------------------------------------------------------------------------

_SEQUENTIAL = ["#eaf1fb", "#d8e6f8", "#bcd8f3", "#9cc8ed", "#77b4e6",
               "#509dda", "#2a78d6", "#1a5ab3", "#0f3f8f"]
_DIVERGING = ["#e34948", "#f2c1a6", "#f5f4f1", "#a9c6ec", "#2a78d6"]


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _label_colors(labels: List[str]) -> Dict[str, str]:
    """Fixed-order categorical colours; labels beyond the palette become 'Other'."""
    colors: Dict[str, str] = {}
    for i, label in enumerate(labels):
        colors[label] = CATEGORICAL[i % len(CATEGORICAL)]
    return colors


def _fold_other(labels: List[str], counts: List[int]) -> Tuple[List[str], List[int], Dict[str, str]]:
    """Fold labels beyond the palette size into a single 'Other' slice."""
    order = sorted(zip(labels, counts), key=lambda x: -x[1])
    if len(order) <= len(CATEGORICAL):
        keep = order
        return [l for l, _ in keep], [c for _, c in keep], _label_colors([l for l, _ in keep])
    keep, others = order[: len(CATEGORICAL)], order[len(CATEGORICAL):]
    labels_out = [l for l, _ in keep] + ["Other"]
    counts_out = [c for _, c in keep] + [sum(c for _, c in others)]
    colors = _label_colors(labels_out)
    return labels_out, counts_out, colors


def _chart_class_balance(inspection: DatasetInspection, out: Path) -> None:
    plt = _mpl()
    labels = [lr.label for lr in inspection.labels]
    counts = [lr.samples for lr in inspection.labels]
    labels, counts, colors = _fold_other(labels, counts)
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
    ax.pie(counts, labels=labels, colors=[colors[l] for l in labels],
           autopct="%1.1f%%", startangle=90, counterclock=False,
           wedgeprops={"edgecolor": "#ffffff", "linewidth": 1.2},
           textprops={"color": "#262624", "fontsize": 9})
    ax.set_title("Class Balance (sample share)", fontsize=13, loc="left", pad=14)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _chart_rejected_reasons(inspection: DatasetInspection, out: Path) -> None:
    plt = _mpl()
    reasons = sorted(inspection.rejected_by_reason.items(), key=lambda x: -x[1])
    if not reasons:
        return
    labels = [r for r, _ in reasons]
    counts = [c for _, c in reasons]
    colors = _label_colors(labels)
    fig, ax = plt.subplots(figsize=(7, 5.2), dpi=150)
    ax.pie(counts, labels=labels, colors=[colors[l] for l in labels],
           autopct="%1.1f%%", startangle=90, counterclock=False,
           wedgeprops={"edgecolor": "#ffffff", "linewidth": 1.2},
           textprops={"color": "#262624", "fontsize": 9})
    ax.set_title("Rejected Samples by Reason", fontsize=13, loc="left", pad=14)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _chart_hist_overlay(label_sets: List[Tuple[LabelReport, List[SampleFeatures]]],
                        getter, out: Path, title: str, xlabel: str,
                        bins: int = 40, max_labels: int = 8) -> None:
    """Per-label overlaid histograms of one per-sample feature."""
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(9.5, 5), dpi=150)
    shown = label_sets[:max_labels]
    colors = _label_colors([lr.label for lr, _ in shown])
    for lr, samples in shown:
        vals = [getter(s) for s in samples if getter(s) is not None]
        if not vals:
            continue
        ax.hist(vals, bins=bins, alpha=0.45, color=colors[lr.label],
                label=f"{lr.label} (n={lr.samples})", histtype="stepfilled",
                edgecolor="#ffffff", linewidth=0.4)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Samples")
    ax.set_title(title, fontsize=13, loc="left", pad=12)
    ax.grid(True, axis="y", color="#d9d8d5", alpha=0.6, linewidth=0.7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if len(shown) > 1:
        ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _chart_mouth_size(label_sets: List[Tuple[LabelReport, List[SampleFeatures]]],
                      out: Path) -> None:
    """Two-panel width & height distribution of the mouth crops."""
    plt = _mpl()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)
    shown = label_sets[:8]
    colors = _label_colors([lr.label for lr, _ in shown])
    for ax, dim, title in ((axes[0], "width", "Mouth Width (px)"),
                           (axes[1], "height", "Mouth Height (px)")):
        for lr, samples in shown:
            vals = [getattr(s, dim) for s in samples if not s.is_full_frame]
            if not vals:
                continue
            ax.hist(vals, bins=30, alpha=0.45, color=colors[lr.label],
                    label=lr.label, histtype="stepfilled",
                    edgecolor="#ffffff", linewidth=0.4)
        ax.set_xlabel(title)
        ax.set_ylabel("Samples")
        ax.set_title(title, fontsize=12, loc="left", pad=10)
        ax.grid(True, axis="y", color="#d9d8d5", alpha=0.6, linewidth=0.7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _chart_speed(label_sets: List[Tuple[LabelReport, List[SampleFeatures]]],
                 out: Path) -> None:
    """Stacked bars: slow / medium / fast speaking-speed share per label."""
    plt = _mpl()
    bins = ["slow", "medium", "fast"]
    colors = [CATEGORICAL[0], CATEGORICAL[1], CATEGORICAL[2]]
    labels = [lr.label for lr, _ in label_sets]
    counts = np.array([[lr.speed_slow, lr.speed_medium, lr.speed_fast]
                       for lr, _ in label_sets], dtype=float)
    fig, ax = plt.subplots(figsize=(9.5, 5), dpi=150)
    bottom = np.zeros(len(labels))
    for i, (bin_name, color) in enumerate(zip(bins, colors)):
        ax.barh(labels, counts[:, i], left=bottom, color=color,
                label=bin_name, height=0.62, edgecolor="#ffffff", linewidth=0.5)
        bottom += counts[:, i]
    ax.set_xlabel("Samples (motion-proxy estimate)")
    ax.set_title("Speaking-Speed Distribution by Label", fontsize=13, loc="left", pad=12)
    ax.grid(True, axis="x", color="#d9d8d5", alpha=0.6, linewidth=0.7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _chart_per_label_heatmap(inspection: DatasetInspection, out: Path) -> None:
    """Per-label metric heatmap, each column normalised to [0, 1]."""
    if not inspection.labels:
        return
    plt = _mpl()
    metrics = ["samples", "duplicate_pct", "blur_pct", "brightness_mean",
               "contrast_mean", "mouth_area_mean", "recording_sessions",
               "unique_speakers", "quality_score"]
    labels = [lr.label for lr in inspection.labels]
    rows = np.array([[getattr(lr, m) for m in metrics] for lr in inspection.labels],
                    dtype=float)
    nrm = np.zeros_like(rows)
    for j in range(rows.shape[1]):
        col = rows[:, j]
        lo, hi = float(col.min()), float(col.max())
        if hi > lo:
            nrm[:, j] = (col - lo) / (hi - lo)
    cmap = _cmap_from(_SEQUENTIAL)
    fig, ax = plt.subplots(figsize=(10.5, max(3.2, 0.45 * len(labels))), dpi=150)
    im = ax.imshow(nrm, aspect="auto", cmap=cmap)
    ax.set_xticks(range(len(metrics)), metrics, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(metrics)):
            ax.text(j, i, f"{rows[i, j]:.1f}", ha="center", va="center",
                    fontsize=6.5, color="#262624")
    ax.set_title("Per-Label Metric Heatmap (column-normalised)", fontsize=13, loc="left", pad=12)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _chart_correlation(inspection: DatasetInspection, out: Path) -> None:
    """Correlation matrix across per-label metrics (diverging)."""
    if inspection.correlation is None:
        return
    plt = _mpl()
    metrics = inspection.correlation_metrics
    corr = np.array(inspection.correlation, dtype=float)
    cmap = _cmap_from(_DIVERGING)
    fig, ax = plt.subplots(figsize=(9.5, 7.8), dpi=150)
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap=cmap)
    ax.set_xticks(range(len(metrics)), metrics, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(metrics)), metrics, fontsize=8)
    for i in range(len(metrics)):
        for j in range(len(metrics)):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title("Per-Label Metric Correlation Matrix", fontsize=13, loc="left", pad=12)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _cmap_from(colors: List[str]):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("dvz", colors)


def generate_charts(inspection: DatasetInspection,
                    label_sets: List[Tuple[LabelReport, List[SampleFeatures]]],
                    charts_dir: Path) -> None:
    """Render every chart into ``charts_dir`` and record the filenames."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    charts: Dict[str, str] = {}

    def _save(name: str) -> Path:
        path = charts_dir / name
        charts[name] = path.name
        return path

    _chart_class_balance(inspection, _save("class_balance.png"))
    _chart_rejected_reasons(inspection, _save("rejected_reasons.png"))
    _chart_hist_overlay(label_sets, lambda s: s.brightness, _save("brightness.png"),
                        "Brightness Distribution", "Mean intensity (0-255)")
    _chart_hist_overlay(label_sets, lambda s: s.contrast, _save("contrast.png"),
                        "Contrast Distribution", "Intensity std")
    _chart_hist_overlay(label_sets, lambda s: s.blur, _save("blur.png"),
                        "Blur Distribution", "Laplacian variance")
    _chart_mouth_size(label_sets, _save("mouth_size.png"))
    _chart_speed(label_sets, _save("speed.png"))
    _chart_per_label_heatmap(inspection, _save("per_label_heatmap.png"))
    _chart_correlation(inspection, _save("correlation.png"))
    # Only reference charts that were actually rendered (e.g. correlation is
    # skipped when there are fewer than 3 labels).
    inspection.charts = {k: v for k, v in charts.items() if (charts_dir / v).exists()}


def _methodology_note() -> Dict[str, str]:
    return {
        "sessions": "Samples grouped into recording bursts when the gap between "
                    "consecutive timestamps exceeds 60s.",
        "speakers": "Estimated by clustering per-session perceptual hashes of the "
                    "mouth crops; not identity-verified.",
        "speaking_speed": "Estimated as per-session mean inter-frame mouth-motion "
                          "energy (a proxy), binned slow/medium/fast by dataset "
                          "percentiles; not derived from audio.",
        "duplicates": "Perceptual near-duplicates via pHash Hamming distance <= 6.",
        "blur": "Fraction of crops below the Laplacian-variance sharpness gate.",
        "mouth_size": "Source-pixel dimensions of the stored mouth crops.",
    }
