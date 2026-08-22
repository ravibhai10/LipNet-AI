"""Dataset statistics dashboard and quality audit for Streamlit.

Provides two main entry points:

- :func:`render_dataset_stats`  — full dashboard panel (bar charts, quality
  gauges, class-balance warnings, per-class tables).
- :func:`render_quality_audit_button`  — one-click audit that scans every
  image in ``dataset/<label>/``, validates each crop, moves rejects into
  ``dataset/rejected/<reason>/``, and refreshes the UI.

The module is Streamlit-only and should be imported inside ``with research_tab:``
or equivalent Streamlit context.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from dataset_validator import (
    ALL_REASONS,
    DatasetStats,
    DatasetStatsBuilder,
    DatasetValidator,
    Rejection,
    ValidationReport,
    MIN_MEAN_BRIGHTNESS,
    MIN_LAPLACIAN_VARIANCE,
    MIN_IMAGE_VARIANCE,
    MIN_FACE_COVERAGE,
    MAX_HAMMING_DISTANCE,
    REASON_EMPTY,
    REASON_DARK,
    REASON_BLURRY,
    REASON_NO_FACE,
    REASON_PARTIAL,
    REASON_DUPLICATE,
    compute_phash,
)
from logging_setup import get_logger

log = get_logger("dataset_stats")

DATASET_ROOT = Path(__file__).resolve().parent.parent / "dataset"
REJECTED_ROOT = DATASET_ROOT / "rejected"

# ─── Reason display labels ───────────────────────────────────────────────────

REASON_LABELS: Dict[str, str] = {
    REASON_EMPTY:     "🔲 Empty Crop",
    REASON_DARK:      "🌑 Dark Frame",
    REASON_BLURRY:    "🔍 Blurry",
    REASON_NO_FACE:   "👤 No Face Detected",
    REASON_PARTIAL:   "👁️ Partial Visibility",
    REASON_DUPLICATE: "🔁 Duplicate",
}


# ─── Dashboard renderer ──────────────────────────────────────────────────────

def render_dataset_stats(dataset_root: Optional[Path] = None) -> None:
    """Render the full dataset statistics dashboard inside a Streamlit context."""
    root = dataset_root or DATASET_ROOT
    builder = DatasetStatsBuilder(root)
    stats = builder.build()

    if stats.total_samples == 0:
        st.info("No dataset samples found. Start collecting to see statistics here.")
        return

    # ── Top-level summary ──
    st.markdown("---")
    st.subheader("📊 Dataset Quality Dashboard")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Samples", stats.total_samples)
    col2.metric("Classes", stats.total_classes)
    col3.metric("Balance Ratio", f"{stats.balance_ratio:.0%}")
    col4.metric("Overall Blur", f"{stats.overall_mean_blur:.1f}")

    col5, col6, col7, col8 = st.columns(4)
    col5.metric("Mean Brightness", f"{stats.overall_mean_brightness:.1f}")
    col6.metric("Brightness Target", "128.0")
    total_rejected = sum(stats.rejected_counts.values())
    col7.metric("Rejected Samples", total_rejected)
    col8.metric("Rejection Reasons", len(stats.rejected_counts))

    # ── Balance warning ──
    if stats.balance_warning:
        if stats.balance_ratio < 0.25:
            st.error(f"⚠️ {stats.balance_warning}")
        else:
            st.warning(f"⚠️ {stats.balance_warning}")

    # ── Per-class bar chart ──
    st.markdown("#### Samples per Class")
    label_counts = {cs.label: cs.sample_count for cs in stats.per_class if cs.sample_count > 0}
    if label_counts:
        st.bar_chart(label_counts, x_label="Label", y_label="Samples")

    # ── Per-class quality table ──
    st.markdown("#### Per-Class Quality Metrics")
    rows: List[Dict[str, Any]] = []
    for cs in stats.per_class:
        if cs.sample_count == 0:
            continue
        avg_size = np.mean(cs.file_sizes_kb) if cs.file_sizes_kb else 0.0
        rows.append({
            "Label": cs.label,
            "Samples": cs.sample_count,
            "Mean Brightness": f"{cs.mean_brightness:.1f}",
            "Mean Blur (Laplacian)": f"{cs.mean_blur:.1f}",
            "Avg File KB": f"{avg_size:.2f}",
        })
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)

    # ── Rejection breakdown ──
    if stats.rejected_counts:
        st.markdown("#### Rejected Samples Breakdown")
        reject_rows = [
            {"Reason": REASON_LABELS.get(r, r), "Count": c}
            for r, c in sorted(stats.rejected_counts.items(), key=lambda x: -x[1])
        ]
        st.dataframe(reject_rows, use_container_width=True, hide_index=True)
        st.bar_chart(
            {REASON_LABELS.get(r, r): c for r, c in stats.rejected_counts.items()},
            x_label="Rejection Reason",
            y_label="Count",
        )


def render_quality_thresholds() -> None:
    """Show the current quality thresholds in an expandable panel."""
    with st.expander("🔧 Quality Thresholds (informational)", expanded=False):
        st.caption(
            "Only **wrong/blurry** images are ever rejected. Small mouths, "
            "slightly soft focus and near-duplicate neighbours are all still "
            "valid *continuous* frames for the LSTM — they lower the selection "
            "score, they do not reject.")
        cols = st.columns(3)
        cols[0].markdown(f"""
**Blur (hard reject only at the extreme)**
- Full-gate reject below Laplacian `{MIN_LAPLACIAN_VARIANCE}`
- Live temporal pipeline rejects below `5.0`; softer frames are kept
""")
        cols[1].markdown(f"""
**Brightness**
- Mean intensity ≥ `{MIN_MEAN_BRIGHTNESS}`
- Completely black frames (e.g. covered lens) are rejected
""")
        cols[2].markdown(f"""
**Score-only signals (never reject)**
- Partial visibility / face coverage `{MIN_FACE_COVERAGE:.1%}`
- Perceptual duplicate Hamming ≤ `{MAX_HAMMING_DISTANCE}`
""")
        st.caption(
            f"Empty crop variance < `{MIN_IMAGE_VARIANCE}` · "
            f"Face coverage < `{MIN_FACE_COVERAGE:.1%}`"
        )


# ─── One-click quality audit ─────────────────────────────────────────────────

def render_quality_audit_button() -> None:
    """Render the audit button and handle the audit flow in Streamlit."""
    st.markdown("#### 🔬 Run Full Quality Audit")
    st.caption(
        "Scan every image in all dataset label folders, validate quality, "
        "and move bad samples to `dataset/rejected/` with rejection reasons."
    )

    if st.button("🔍 Run Quality Audit", type="primary", key="run_quality_audit_btn"):
        _run_quality_audit()


def _run_quality_audit() -> None:
    """Execute the full audit of all existing dataset samples."""
    validator = DatasetValidator(DATASET_ROOT)

    # Scan all label directories
    label_dirs = sorted(
        d for d in DATASET_ROOT.iterdir()
        if d.is_dir() and d.name != "rejected"
    )
    if not label_dirs:
        st.warning("No dataset label folders found.")
        return

    total_accepted = 0
    total_rejected = 0
    rejection_log: List[Dict[str, Any]] = []
    per_class_results: Dict[str, Dict[str, int]] = {}

    progress_bar = st.progress(0, text="Scanning dataset...")
    status_text = st.empty()

    # Count total files for progress
    all_files = []
    for label_dir in label_dirs:
        for fpath in label_dir.iterdir():
            if fpath.is_file() and fpath.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                all_files.append(fpath)
    total_files = len(all_files)

    if total_files == 0:
        st.warning("No image files found in dataset label folders.")
        return

    processed = 0
    for label_dir in label_dirs:
        label = label_dir.name
        accepted = 0
        rejected = 0

        files_to_check = sorted(
            f for f in label_dir.iterdir()
            if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )

        for fpath in files_to_check:
            img = cv2.imread(str(fpath), cv2.IMREAD_GRAYSCALE)
            if img is None:
                # Can't even read — move to no_face
                dummy_report = ValidationReport(
                    accepted=False,
                    rejections=[Rejection(
                        reason=REASON_NO_FACE,
                        detail="File is unreadable / corrupt",
                    )],
                )
                validator.reject_and_move(
                    np.zeros((46, 140), dtype=np.uint8),
                    label,
                    dummy_report,
                    source_path=fpath,
                )
                rejected += 1
                rejection_log.append({
                    "file": str(fpath.relative_to(DATASET_ROOT)),
                    "label": label,
                    "reason": REASON_NO_FACE,
                    "detail": "Unreadable file",
                })
                processed += 1
                continue

            report = validator.validate_single(
                img,
                used_fallback=False,
                label=label,
                # Only wrong/blurry images are rejects.  A small mouth or a
                # near-identical neighbour is a valid continuous frame for the
                # LSTM, so partial_visibility / duplicate never move a file.
                hard_only=True,
            )

            if report.accepted:
                accepted += 1
                validator.register_accepted(img, str(fpath.relative_to(DATASET_ROOT)), report)
            else:
                # Move to rejected
                validator.reject_and_move(img, label, report, source_path=fpath)
                rejected += 1
                rejection_log.append({
                    "file": str(fpath.relative_to(DATASET_ROOT)),
                    "label": label,
                    "reason": report.first_rejection_reason,
                    "detail": report.rejections[0].detail if report.rejections else "",
                })

            processed += 1
            progress_bar.progress(
                processed / total_files,
                text=f"Processed {processed}/{total_files} ({label})…",
            )

        per_class_results[label] = {"accepted": accepted, "rejected": rejected}
        total_accepted += accepted
        total_rejected += rejected

    # Save index and log
    validator.save_index()
    if rejection_log:
        validator.save_rejection_log(rejection_log)

    progress_bar.progress(1.0, text="Audit complete!")
    status_text.empty()

    # ── Summary ──
    st.markdown("---")
    st.markdown("### ✅ Audit Complete")
    summary_cols = st.columns(3)
    summary_cols[0].metric("Accepted", total_accepted)
    summary_cols[1].metric("Rejected", total_rejected)
    summary_cols[2].metric(
        "Accept Rate",
        f"{total_accepted / max(total_accepted + total_rejected, 1):.1%}",
    )

    if per_class_results:
        st.markdown("#### Per-Class Results")
        result_rows = [
            {
                "Label": label,
                "Accepted": res["accepted"],
                "Rejected": res["rejected"],
                "Accept Rate": f"{res['accepted'] / max(res['accepted'] + res['rejected'], 1):.0%}",
            }
            for label, res in sorted(per_class_results.items())
        ]
        st.dataframe(result_rows, use_container_width=True, hide_index=True)

    if rejection_log:
        st.markdown("#### Rejected Samples")
        reject_display = [
            {
                "Label": entry["label"],
                "Reason": REASON_LABELS.get(entry["reason"], entry["reason"]),
                "Detail": entry["detail"][:80],
            }
            for entry in rejection_log[:50]
        ]
        st.dataframe(reject_display, use_container_width=True, hide_index=True)
        if len(rejection_log) > 50:
            st.caption(f"Showing 50 of {len(rejection_log)} rejected samples.")


__all__ = [
    "render_dataset_stats",
    "render_quality_audit_button",
    "render_quality_thresholds",
]
