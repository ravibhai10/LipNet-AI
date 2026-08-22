"""Streamlit "Auto dataset builder" screen — v2, non-freezing.

Fronts ``pipeline.builder`` (the redesigned streaming, score-based builder).

What changed vs v1
------------------
- **YouTube is gone from the UI** (Option A).  The screen now accepts
  *Upload MP4* and *Select Local Folder* only.  YouTube remains available on
  the CLI, where the video is downloaded first and then verified (Option B).
- **No more UI freeze.**  The heavy build runs in a background thread; this
  script only renders a live snapshot and then calls ``st.rerun()`` after a
  short sleep.  Each script run is a few hundred ms, so the rest of the app
  stays responsive instead of busy-looping inside one script run.
- **Live stage checklist**: Verifying → Reading Frames → Tracking Face →
  Finding Speaking Segments → Scoring Frames → Selecting Best Frames →
  Saving Dataset → Complete, with counts and a progress bar.
- **Final report panel**: accepted/rejected, average quality/blur/brightness/
  mouth-size/pose, processing time, average FPS, top-10 best & top-10 rejected
  samples with score breakdowns, files modified, the architecture diagram and
  the reason for every architectural change (downloadable as a self-contained
  HTML report).
"""

from __future__ import annotations

import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

# Make ``pipeline`` importable regardless of the process working directory.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
import streamlit as st

from pipeline.builder import AutoBuildConfig, BuildProgress, build as autobuild
from pipeline.review import ReviewQueue

DATASET_ROOT = _PROJECT_ROOT / "dataset"

# Session-state keys this screen owns.
_K_INPUTS = "autobuild_inputs"      # current input configuration (stable widget keys)
_K_PROGRESS = "autobuild_progress"
_K_WORKER = "autobuild_worker"
_K_HOLDER = "autobuild_holder"      # plain dict shared with the worker thread
_K_RESULT = "autobuild_result"
_K_STAGED = "autobuild_staged"

_VIDEO_TYPES = ["mp4", "avi", "mov", "mkv", "webm"]

# (phase -> friendly label) in display order.
_STAGE_ORDER = [
    ("resolving", "Resolving inputs"),
    ("verifying", "Verifying video"),
    ("reading", "Reading frames"),
    ("tracking", "Tracking face"),
    ("speech", "Finding speaking segments"),
    ("scoring", "Scoring frames"),
    ("ranking", "Selecting best frames"),
    ("writing", "Saving dataset"),
    ("done", "Complete"),
]
_TERMINAL = {"error", "cancelled"}
_READ_GROUP = {"reading", "tracking", "speech", "scoring"}


# ---------------------------------------------------------------------------
# Progress rendering
# ---------------------------------------------------------------------------

def _stage_index(phase: str) -> int:
    if phase in _TERMINAL:
        return len(_STAGE_ORDER)  # after all stages
    for i, (p, _) in enumerate(_STAGE_ORDER):
        if p == phase:
            return i
    return 0


def _render_stage_checklist(snap: BuildProgress) -> None:
    """Verifying ✅ → Reading ⏳ → Tracking ⏳ → … → Complete."""
    if snap.phase in _TERMINAL:
        return
    current = _stage_index(snap.phase)
    cols = st.columns(len(_STAGE_ORDER))
    for col, (phase, label) in zip(cols, _STAGE_ORDER):
        idx = _stage_index(phase)
        if idx < current or (snap.phase == "done" and phase == "done"):
            col.markdown(f"<div style='text-align:center'><div>✅</div>"
                         f"<div style='font-size:11px'>{label}</div></div>",
                         unsafe_allow_html=True)
        elif idx == current or (snap.phase in _READ_GROUP and phase in _READ_GROUP):
            col.markdown(f"<div style='text-align:center'><div>⏳</div>"
                         f"<div style='font-size:11px;color:#e2b714'>{label}</div></div>",
                         unsafe_allow_html=True)
        else:
            col.markdown(f"<div style='text-align:center'><div>⬜</div>"
                         f"<div style='font-size:11px;color:#888'>{label}</div></div>",
                         unsafe_allow_html=True)


def _render_live(snap: BuildProgress) -> None:
    st.markdown("### ⚙️ Auto Dataset Builder — running")
    _render_stage_checklist(snap)

    bar = st.progress(min(max(snap.fraction, 0.0), 1.0))
    status = f"**{snap.phase}**"
    parts = []
    if snap.video_name:
        parts.append(f"video {snap.video_idx + 1}/{snap.total_videos}: `{snap.video_name}`")
    if snap.total_frames:
        parts.append(f"{snap.frame}/{snap.total_frames} frames")
    if snap.candidates:
        parts.append(f"{snap.candidates} candidates")
    if snap.rejected:
        parts.append(f"{snap.rejected} rejected")
    if snap.segments:
        parts.append(f"{snap.segments} segments")
    if snap.fallback:
        parts.append("⚠️ no speech detected — scoring all frames")
    st.caption(" · ".join(parts))

    if snap.verify_info:
        st.info(f"Verified: {snap.verify_info}")
    if snap.error:
        st.error(snap.error)
    if snap.preview is not None:
        st.image(snap.preview, width=140,
                 caption=f"latest accepted crop (#{snap.candidates})")

    if st.button("⏹ Stop build", key="autobuild_stop"):
        snap.update(cancelled=True)
        st.caption("Stopping after the current video…")


# ---------------------------------------------------------------------------
# Final report rendering
# ---------------------------------------------------------------------------

def _read_crop(session_dir: Path, crop_file: str) -> Optional[object]:
    try:
        if crop_file.startswith("rejected/"):
            path = DATASET_ROOT / crop_file
        else:
            path = session_dir / crop_file
        if not path.exists():
            return None
        return cv2.imread(str(path))
    except Exception:  # noqa: BLE001
        return None


def _render_report(report: Dict, summary: Dict) -> None:
    session_dir = Path(summary.get("session_dir", DATASET_ROOT / "_pending"))
    mouth = report.get("avg_mouth_size") or [0, 0]
    pose = report.get("avg_pose") or [0, 0]

    st.markdown("## ✅ Build complete")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accepted", report.get("accepted", 0))
    m2.metric("Rejected", report.get("rejected", 0))
    m3.metric("Avg Quality", f"{report.get('avg_quality', 0)}/100")
    m4.metric("Avg Blur", f"{report.get('avg_blur', 0)}/100")
    m5.metric("Avg Brightness", f"{report.get('avg_brightness', 0)}/100")
    m6, m7, m8, m9 = st.columns(4)
    m6.metric("Avg Mouth Size", f"{mouth[0]:.0f}×{mouth[1]:.0f} px")
    m7.metric("Avg Pose", f"yaw {pose[0]:.0f}° / roll {pose[1]:.0f}°")
    m8.metric("Processing Time", f"{report.get('processing_time_s', 0):.1f} s")
    m9.metric("Average FPS", f"{report.get('avg_fps', 0):.1f}")

    with st.expander("📊 Full report (downloadable HTML)", expanded=True):
        html_path = _write_html_report(report, summary, session_dir)
        if html_path is not None:
            st.download_button(
                "⬇️ Download HTML report",
                data=html_path.read_bytes(),
                file_name=f"autobuild_report_{time.strftime('%Y%m%d_%H%M%S')}.html",
                mime="text/html",
                key="autobuild_download_html",
            )

        best = report.get("top_best", [])[:10]
        if best:
            st.subheader("🏆 Top 10 best samples")
            for i in range(0, len(best), 5):
                cols = st.columns(5)
                for col, row in zip(cols, best[i:i + 5]):
                    with col:
                        img = _read_crop(session_dir, row.get("crop_file", ""))
                        if img is not None:
                            st.image(img, width=120)
                        c = row.get("components", {})
                        st.caption(
                            f"**{row.get('score', 0):.0f}/100** · {row.get('label', '')}\n"
                            f"blur {c.get('blur', 0):.0f} · pose {c.get('pose', 0):.0f}\n"
                            f"speech {c.get('speech', 0):.0f} · mouth {c.get('mouth_size', 0):.0f}")

        rej = report.get("top_rejected", [])[:10]
        if rej:
            st.subheader("🗑️ Top 10 rejected samples")
            for i in range(0, len(rej), 5):
                cols = st.columns(5)
                for col, row in zip(cols, rej[i:i + 5]):
                    with col:
                        img = _read_crop(session_dir, row.get("crop_file", ""))
                        if img is not None:
                            st.image(img, width=120)
                        c = row.get("components", {})
                        st.caption(
                            f"❌ **{row.get('reason', '')}** · {row.get('score', 0):.0f}/100\n"
                            f"blur {c.get('blur', 0):.0f} · pose {c.get('pose', 0):.0f}\n"
                            f"bright {c.get('brightness', 0):.0f}")

        if report.get("files_modified"):
            st.subheader("📁 Files modified")
            st.code("\n".join(report["files_modified"]), language="text")


def _write_html_report(report: Dict, summary: Dict, session_dir: Path) -> Optional[Path]:
    """Render the same self-contained HTML report the CLI produces."""
    try:
        from pipeline.ingest_report import render_run_summary
        # render_run_summary needs a ProcessResult; the summary already holds
        # everything we need, so build a tiny holder object.
        class _R:
            pass
        r = _R()
        r.summary = summary
        r.candidates = []
        r.rejected = []
        tmp = Path(tempfile.mkdtemp(prefix="autobuild_report_")) / "report.html"
        render_run_summary(r, out_html=tmp)
        return tmp
    except Exception as exc:  # noqa: BLE001
        st.caption(f"HTML report unavailable: {exc}")
        return None


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def _collect_inputs() -> List[Path]:
    """Uploaded files are saved to disk; folder videos are globbed."""
    paths: List[Path] = []
    uploads = st.session_state.get("autobuild_uploads") or []
    upload_dir = DATASET_ROOT / "_pending" / "_uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    for up in uploads:
        if up is None:
            continue
        target = upload_dir / up.name
        target.write_bytes(up.getvalue())
        paths.append(target)

    folder = (st.session_state.get("autobuild_folder") or "").strip()
    if folder:
        fdir = Path(folder)
        if fdir.exists() and fdir.is_dir():
            for ext in _VIDEO_TYPES:
                paths.extend(sorted(fdir.glob(f"*.{ext}")))
        elif paths:
            st.warning(f"Folder not found, ignoring: {folder}")
        else:
            st.error(f"Folder not found: {folder}")
    return paths


def _render_inputs() -> None:
    st.markdown("### ⚙️ Auto Dataset Builder")
    st.caption("Turn complete videos into top-quality mouth crops. Selection is "
               "score-based — every frame is scored (0-100) and only the best "
               "are kept; rejected frames are saved with a reason. "
               "The dataset is **supervised**: you must enter a label name, "
               "and every crop is saved under `dataset/<label>/`.")

    col_u, col_f = st.columns(2)
    with col_u:
        st.file_uploader(
            "Upload MP4", type=_VIDEO_TYPES, accept_multiple_files=True,
            key="autobuild_uploads",
            help="One or more video files. Uploaded videos are copied to "
                 "dataset/_pending/_uploads/ before building.")
    with col_f:
        st.text_input(
            "Select Local Folder (paste a folder path)",
            value=str(_PROJECT_ROOT / "videos"),
            key="autobuild_folder",
            help="All MP4/AVI/MOV/MKV/WEBM files inside this folder are "
                 "processed. (Streamlit has no native folder picker; paste "
                 "the path.)")

    with st.expander("Build options", expanded=False):
        c1, c2, c3 = st.columns(3)
        label = c1.text_input("Label (required — supervised dataset)",
                              value="", key="autobuild_label",
                              placeholder="e.g. hello, yes, no")
        top_k = c2.slider("Top frames per segment", 1, 30, 10,
                          key="autobuild_topk")
        max_per_video = c3.slider("Max accepted per video", 10, 500, 120,
                                  key="autobuild_maxvideo")
        c4, c5, c6 = st.columns(3)
        stride = c4.slider("Frame stride", 1, 10, 2, key="autobuild_stride")
        dedup = c5.slider("Dedup distance", 0, 10, 3, key="autobuild_dedup")
        use_audio = c6.checkbox("Use audio speech detection", value=True,
                                key="autobuild_audio")

    if st.button("▶️ Start build", type="primary", key="autobuild_start"):
        paths = _collect_inputs()
        if not paths:
            st.error("Add at least one video (upload an MP4 or point at a "
                     "folder that contains videos).")
            return
        label = "".join(ch for ch in label.strip().lower()
                        if ch.isalnum() or ch in "_-")
        if not label:
            st.error("Enter a label name first — the auto builder makes a "
                     "supervised dataset and every crop is saved under "
                     "`dataset/<label>/`.")
            return

        config = AutoBuildConfig(
            dataset_root=DATASET_ROOT,
            label=label.strip(),
            stride=int(stride),
            top_per_segment=int(top_k),
            max_per_video=int(max_per_video),
            speech_gate=True,
            audio_vad=bool(use_audio),
            num_faces=5,
            face_detect_every=1,
            dedup_distance=int(dedup),
            verify=True,
            cache=True,
        )

        progress = BuildProgress()
        holder: Dict = {"progress": progress}
        worker = threading.Thread(
            target=_run_build,
            args=([str(p) for p in paths], config, holder),
            daemon=True,
        )
        st.session_state[_K_PROGRESS] = progress
        st.session_state[_K_HOLDER] = holder
        st.session_state[_K_RESULT] = None
        st.session_state[_K_STAGED] = None
        st.session_state[_K_WORKER] = worker
        worker.start()
        time.sleep(0.1)
        st.rerun()


def _run_build(paths: List[str], config: AutoBuildConfig, holder: Dict) -> None:
    """Background entry point: build, then stage the session for review."""
    from pipeline.ingest_report import render_run_summary
    try:
        result = autobuild(paths, config,
                           progress=holder.get("progress"))
        if not result.candidates and not result.summary.get("_cached"):
            holder["error"] = (
                "Build finished but produced no candidates. "
                "Check the report for the reason (e.g. every frame lost to "
                "a specific component).")
        else:
            queue = ReviewQueue(config.dataset_root)
            staged = queue.stage(result, auto_approve=False,
                                 notes=config.label or "autobuild")
            holder["staged"] = staged.session_id
            holder["result"] = result
            # Write the standalone HTML report next to the pending session.
            try:
                render_run_summary(result,
                                   out_html=config.dataset_root / "_pending"
                                   / result.summary["session_id"] / "build_report.html")
            except Exception as exc:  # noqa: BLE001
                print(f"[autobuild] report write skipped: {exc}")
    except Exception as exc:  # noqa: BLE001
        holder["error"] = str(exc)
        p = holder.get("progress")
        if p is not None:
            p.update(phase="error", error=str(exc), done=True)
    finally:
        holder["done"] = True


# ---------------------------------------------------------------------------
# Screen entry point
# ---------------------------------------------------------------------------

def render_autobuild_screen() -> None:
    worker: Optional[threading.Thread] = st.session_state.get(_K_WORKER)
    holder: Optional[Dict] = st.session_state.get(_K_HOLDER)
    progress: Optional[BuildProgress] = st.session_state.get(_K_PROGRESS)

    # ── Running: render live progress, then rerun (never blocks the app) ──
    if worker is not None and worker.is_alive():
        snap = progress.snapshot() if progress is not None else BuildProgress()
        _render_live(snap)
        time.sleep(0.25)
        st.rerun()
        return

    # ── Just finished: show the result / error ──
    if worker is not None and holder is not None and holder.get("done"):
        error = holder.get("error")
        if error:
            st.error(f"Build failed: {error}")
        result = holder.get("result")
        if result is not None:
            report = result.summary.get("_report") or {}
            _render_report(report, result.summary)
            st.session_state[_K_STAGED] = holder.get("staged")
            if holder.get("staged"):
                st.success(f"Session staged for review: `{holder.get('staged')}` "
                           "→ open the Review panel to approve/commit.")
        # Clear the worker state so the inputs can run a fresh build.
        for key in (_K_WORKER, _K_HOLDER, _K_PROGRESS, _K_RESULT):
            if key in st.session_state:
                del st.session_state[key]
        st.divider()

    # ── Idle: inputs ──
    _render_inputs()
