"""Minimal Streamlit review workflow for the production pipeline.

Provides the review screen (stage -> approve/reject -> commit), the dataset
version list, and the latest training-report viewer.  Kept deliberately plain —
the pipeline work happens in the ``pipeline`` package; this module only renders
its state.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Make ``pipeline`` importable regardless of the process working directory.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from pipeline.review import ReviewQueue
from pipeline.dataset_versioning import DatasetVersioning
from pipeline.stats import build_enhanced_stats, load_enhanced_stats

DATASET_ROOT = _PROJECT_ROOT / "dataset"


# ---------------------------------------------------------------------------
# Review screen
# ---------------------------------------------------------------------------

def _make_sheet(session: Dict[str, Any], queue: ReviewQueue, cols: int = 12) -> np.ndarray:
    """Build a labelled contact-sheet image for a staged session."""
    samples = session.get("samples", [])
    tile_w, tile_h, label_h = 112, 37, 15
    cols = max(1, min(cols, len(samples)))
    rows = max(1, int(np.ceil(len(samples) / cols)))
    sheet = np.full((rows * (tile_h + label_h) + 4, cols * tile_w + 4, 3), 245,
                    dtype=np.uint8)
    for i, sample in enumerate(samples):
        r, c = divmod(i, cols)
        try:
            crop = queue.read_crop(session["session_id"], sample["crop_file"])
            tile = cv2.resize(crop, (tile_w, tile_h))
        except Exception:
            tile = np.full((tile_h, tile_w), 128, dtype=np.uint8)
        y0 = r * (tile_h + label_h) + 2
        x0 = c * tile_w + 2
        sheet[y0:y0 + tile_h, x0:x0 + tile_w, :] = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
        verdict = sample.get("verdict", "accept")
        color = (30, 160, 60) if verdict == "accept" else (60, 60, 220)
        sheet = cv2.rectangle(sheet, (x0, y0), (x0 + tile_w, y0 + tile_h), color, 2)
        label = f"{i} ({sample.get('source_video', '')[:12]}:{sample.get('frame_index', '')})"
        cv2.putText(sheet, label, (x0 + 2, y0 + tile_h + label_h - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (40, 40, 40), 1, cv2.LINE_AA)
    return sheet


def render_review_screen(dataset_root: Path = DATASET_ROOT) -> None:
    """Render the production review workflow (pending sessions + commit)."""
    st.markdown("### ✅ Review staged mouth crops")
    queue = ReviewQueue(dataset_root)
    sessions = queue.list_sessions()

    if not sessions:
        st.caption("No pending review sessions. Ingest a video with the "
                   "**Production pipeline** below to create one.")
        return

    labels = {s["session_id"]: f"{s['session_id']} — {s.get('label', '')} "
                               f"({s.get('total_staged', 0)} staged)"
              for s in sessions}
    choice = st.selectbox("Pending session", list(labels.keys()),
                          format_func=lambda sid: labels[sid],
                          key="review_session_select")
    if not choice:
        return

    try:
        session = queue.load(choice)
    except FileNotFoundError:
        st.info("That session no longer exists.")
        return

    samples = session.get("samples", [])
    st.caption(f"Source videos: {', '.join(session.get('source_videos', []))} · "
               f"auto-rejected at ingest: "
               f"{dict(session.get('auto_rejected_summary', {})) or 'none'}")

    st.image(_make_sheet(session, queue), use_container_width=True,
             caption="Green border = accept, red border = reject. Edit verdicts in the table below.")

    # Verdict editor.
    df = pd.DataFrame([{
        "idx": s["index"],
        "verdict": s.get("verdict", "accept"),
        "label": s.get("label", ""),
        "pass": "yes" if s.get("quality_pass", True) else "no",
        "dup_of": s.get("near_duplicate_of", ""),
        "qual": s.get("quality_score", 0.0),
        "bright": s.get("brightness", 0.0),
        "blur": s.get("blur", 0.0),
        "pose": f"{s.get('pose_yaw', 0.0):.0f}/{s.get('pose_roll', 0.0):.0f}",
        "spk": s.get("speaker_id", -1),
        "sess": s.get("recording_session", ""),
        "ts": s.get("timestamp_s", 0.0),
        "activity": s.get("activity", 0.0),
        "source": f"{s.get('source_video', '')}:{s.get('frame_index', '')}",
    } for s in samples])
    edited = st.data_editor(
        df, key="review_verdicts", num_rows="fixed",
        column_config={
            "idx": st.column_config.NumberColumn("idx", disabled=True),
            "verdict": st.column_config.SelectboxColumn(
                "verdict", options=["accept", "reject"], required=True),
            "label": st.column_config.TextColumn("label", width="small"),
            "pass": st.column_config.TextColumn("pass", disabled=True),
            "dup_of": st.column_config.NumberColumn("dup_of", disabled=True),
            "qual": st.column_config.NumberColumn("qual", disabled=True, format="%.1f"),
            "bright": st.column_config.NumberColumn("bright", disabled=True, format="%.1f"),
            "blur": st.column_config.NumberColumn("blur", disabled=True, format="%.1f"),
            "pose": st.column_config.TextColumn("pose", disabled=True),
            "spk": st.column_config.NumberColumn("spk", disabled=True),
            "sess": st.column_config.TextColumn("sess", disabled=True),
            "ts": st.column_config.NumberColumn("ts", disabled=True, format="%.2f"),
            "activity": st.column_config.NumberColumn("activity", disabled=True, format="%.2f"),
            "source": st.column_config.TextColumn("source", disabled=True),
        },
        hide_index=True,
    )

    n_accept = int((edited["verdict"] == "accept").sum())
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button(f"💾 Save approved ({n_accept})", type="primary",
                     disabled=n_accept <= 0):
            verdicts = {int(r["idx"]): r["verdict"] for _, r in edited.iterrows()}
            queue.update_verdicts(choice, verdicts)
            try:
                result = queue.commit(choice)
                st.success(f"Committed {result.approved} approved, "
                           f"{result.review_rejected} rejected "
                           f"(dataset version {result.version_id}).")
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"Commit failed: {exc}")
    with c2:
        if st.button("🗑 Discard session"):
            queue.discard(choice)
            st.rerun()


# ---------------------------------------------------------------------------
# Versions panel
# ---------------------------------------------------------------------------

def render_versions_panel(dataset_root: Path = DATASET_ROOT) -> None:
    """Show the dataset version ledger and the latest snapshot."""
    st.markdown("### 🗂 Dataset versions")
    versioning = DatasetVersioning(dataset_root)
    versions = versioning.list_versions()
    if not versions:
        st.caption("No dataset versions recorded yet. Committing a review "
                   "session or training creates one.")
        return
    st.dataframe(pd.DataFrame(versions), use_container_width=True, hide_index=True)
    latest_id = versions[0].get("version_id")
    if latest_id and st.button("Show latest version details"):
        snap = versioning.load_snapshot(latest_id)
        if snap:
            st.json({
                "version_id": snap["version_id"],
                "created_at": snap["created_at"],
                "reason": snap["reason"],
                "notes": snap["notes"],
                "total_samples": snap["total_samples"],
                "total_classes": snap["total_classes"],
                "balance_ratio": snap.get("balance_ratio"),
                "per_class": snap.get("per_class", {}),
                "rejected_counts": snap.get("rejected_counts", {}),
                "split_counts": snap.get("split_counts", {}),
            })


# ---------------------------------------------------------------------------
# Enhanced stats panel
# ---------------------------------------------------------------------------

def render_enhanced_stats(dataset_root: Path = DATASET_ROOT) -> None:
    """Show duplicate %, avg mouth size and other production stats."""
    stats = load_enhanced_stats(dataset_root)
    if not stats:
        build_enhanced_stats(dataset_root)
        stats = load_enhanced_stats(dataset_root)
    if not stats:
        st.caption("No dataset yet.")
        return

    c = st.columns(5)
    c[0].metric("Samples", stats.get("total_samples", 0))
    c[1].metric("Classes", stats.get("total_classes", 0))
    c[2].metric("Duplicate %", f"{stats.get('duplicate_percent', 0):.1f}%")
    size = stats.get("avg_mouth_size_px", {})
    c[3].metric("Avg mouth", f"{size.get('width', '—')}×{size.get('height', '—')}px")
    c[4].metric("Balance", f"{stats.get('balance_ratio', 0):.3f}")
    if warning := stats.get("balance_warning"):
        st.warning(warning)


# ---------------------------------------------------------------------------
# Training report viewer
# ---------------------------------------------------------------------------

def render_training_report_viewer() -> None:
    """Embed the latest training report HTML and show key metrics."""
    st.markdown("### 📈 Latest training report")
    report_path = _PROJECT_ROOT / "reports" / "latest_training_report.html"
    history_path = _PROJECT_ROOT / "models" / "training_history.json"

    if report_path.exists():
        try:
            import streamlit.components.v1 as components
            html = report_path.read_text(encoding="utf-8")
            components.html(html, height=900, scrolling=True)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not embed report: {exc}")
    else:
        st.caption("No training report yet. Run **Train / refresh** to generate one.")

    if history_path.exists():
        import json
        history = json.loads(history_path.read_text(encoding="utf-8"))
        if history:
            recent = pd.DataFrame(history[-5:][::-1])[
                ["run_id", "dataset_version_id", "created_at", "train_accuracy",
                 "val_accuracy", "test_accuracy", "macro_f1"]]
            st.markdown("**Recent training runs**")
            st.dataframe(recent, use_container_width=True, hide_index=True)


__all__ = [
    "render_enhanced_stats",
    "render_review_screen",
    "render_training_report_viewer",
    "render_versions_panel",
]
