"""Per-run final report for the automatic dataset builder (v2).

Renders the full end-of-build report for one ``ProcessResult``: accepted /
rejected counts, average quality metrics, processing time and FPS, the top-10
best and top-10 rejected samples with their score breakdowns, the files this
run modified, the architecture diagram and the reason behind every
architectural change.

The numbers are produced by the builder and carried in
``result.summary["_report"]``; this module only *renders* them (console +
a self-contained dark HTML page with inline base64 thumbnails).  When the
``_report`` key is absent (non-autobuild paths) a minimal fallback is used.
"""

from __future__ import annotations

import base64
import html as _html
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from training.utils import log

from pipeline.video_ingest import ProcessResult

# ---------------------------------------------------------------------------
# Architecture documentation (static content shown at the end of every report)
# ---------------------------------------------------------------------------

ARCHITECTURE_DIAGRAM = """\
  Input
    |
    v
  [ 1. Verify video ]  readable / fps / resolution / frames / codec /
  |                    duration / face present   -> HARD STOP w/ message
    v
  [ 2. Read metadata ]  PyAV probe -> VideoInfo
    |
    v
  [ 3. Reader thread ]  decode frame-by-frame (never buffers the video)
  |   face detect + track, mouth crop
  |     |  bounded frame queue
    v
  [ 4. Worker/Processor ]
  |   causal speech gate (audio OR visual) -> segments
  |   score EVERY frame: blur/brightness/pose/speech/mouth_size/
  |       occlusion/motion/face confidence + Overall (0-100)
  |   rank top-K per segment + pHash dedup (bounded heaps)
  |     |  accepted crops
    v
  [ 5. Writer thread ]  async disk write (crops + rejected + sidecars)
    |
    v
  [ 6. Best-frame selection ]  per-video cap by Overall score
    |
    v
  [ 7. Review queue ]  stage -> human approve/reject -> commit
    |
    v
  [ 8. Dataset ]
"""

ARCHITECTURE_NOTES: List[Dict[str, str]] = [
    {
        "what": "Hard reject gates removed; replaced by 8-component scoring.",
        "why": "A single weak signal (slight blur, small mouth, modest head "
               "turn) used to reject the whole frame.  That is why almost "
               "every real video produced 'no candidates'.  Now every frame "
               "with a face gets a 0-100 Overall score and selection is by "
               "ranking, so a video always yields its best frames.",
    },
    {
        "what": "Verification now stops the build on structural problems.",
        "why": "Unreadable files, no FPS, tiny resolution, zero frames, no "
               "codec, or no face at all can never produce mouth crops.  "
               "Failing fast with a human-readable error avoids minutes of "
               "wasted decoding and surfaces the real problem.",
    },
    {
        "what": "'No speech detected' is a warning, never a gate.",
        "why": "Speech detection is fallible (silent videos, music, no audio "
               "stream).  Treating it as a hard gate silently discarded "
               "whole videos.  It now only adds a *warning* and the builder "
               "auto-falls back to scoring every frame after 60% of the "
               "video if no segment was found.",
    },
    {
        "what": "Speech-gate auto-fallback (score all frames).",
        "why": "Together with score-only selection this makes zero-candidate "
               "builds impossible whenever at least one face frame exists — "
               "the #1 reported failure mode.",
    },
    {
        "what": "YouTube removed from the UI (Option A).",
        "why": "yt-dlp/ffmpeg URL ingestion was unreliable and slow.  The UI "
               "now only accepts 'Upload MP4' or 'Select Local Folder'.  The "
               "CLI still accepts URLs but always downloads first and runs "
               "the same verification before processing (Option B).",
    },
    {
        "what": "Non-blocking progress UI.",
        "why": "The old screen busy-polled inside a single script run, so "
               "the rest of the app was unresponsive for the whole build.  "
               "The new screen renders a stage checklist and re-runs briefly "
               "between polls, so the UI stays live while the worker "
               "thread processes.",
    },
    {
        "what": "Bounded streaming pipeline (reader -> queue -> worker -> writer).",
        "why": "The video is never buffered in RAM.  Frames are decoded "
               "stream-wise, only small crops travel through bounded queues, "
               "and disk writes happen on a dedicated async thread.",
    },
    {
        "what": "Every rejected frame carries a reason + full score breakdown.",
        "why": "Reviewers must know *why* a frame lost out.  The reject "
               "reason is the frame's weakest component (e.g. 'blur') and "
               "the sidecar/report include all eight component scores.",
    },
    {
        "what": "Motion diff now uses the previous *processed* crop.",
        "why": "v1 fed the causal gate's 'last crop' as the previous frame, "
               "which was actually the current one — the motion signal was "
               "always ~0.  The processor now tracks its own previous crop, "
               "so motion blur is scored honestly.",
    },
    {
        "what": "Per-video accepted cap by Overall score.",
        "why": "A long video can otherwise flood the review queue.  The cap "
               "keeps the highest-scored crops and records the overflow as "
               "'ranked_out' rejects with reasons.",
    },
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _read_thumb(path: Path, max_side: int = 140) -> Optional[str]:
    """Return a base64 JPEG data-URI for a small preview, or None."""
    try:
        import cv2
        if not path.exists():
            return None
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        if max(img.shape[:2]) > max_side:
            scale = max_side / max(img.shape[:2])
            img = cv2.resize(img, (int(img.shape[1] * scale),
                                   int(img.shape[0] * scale)),
                             interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if not ok:
            return None
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    except Exception:  # noqa: BLE001
        return None


def _pct(value: float) -> str:
    return f"{value:.0f}%"


def _row_html(headers: List[str], rows: List[List[Any]]) -> str:
    thead = "".join(f"<th>{_html.escape(str(h))}</th>" for h in headers)
    body = ""
    for row in rows:
        body += "<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>"
    return f"<table><thead><tr>{thead}</tr></thead><tbody>{body}</tbody></table>"


def _metric(icon: str, label: str, value: str, sub: str = "") -> str:
    return (f'<div class="metric"><div class="icon">{icon}</div>'
            f'<div class="val">{_html.escape(value)}</div>'
            f'<div class="lab">{_html.escape(label)}</div>'
            f'<div class="sub">{_html.escape(sub)}</div></div>')


def _component_bars(components: Dict[str, float]) -> str:
    order = ("blur", "brightness", "pose", "speech", "mouth_size",
             "occlusion", "motion", "face")
    out = []
    for key in order:
        v = float(components.get(key, 0.0) or 0.0)
        out.append(
            f'<div class="bar-row"><span class="bname">{key}</span>'
            f'<div class="bar"><div class="fill" style="width:{v:.0f}%"></div></div>'
            f'<span class="bval">{v:.0f}</span></div>')
    return "".join(out)


# ---------------------------------------------------------------------------
# Public renderer
# ---------------------------------------------------------------------------

def _report_dict(result: ProcessResult) -> Dict[str, Any]:
    return result.summary.get("_report") or {}


def _fallback_report(result: ProcessResult) -> Dict[str, Any]:
    """Minimal metrics when the builder did not attach a ``_report``."""
    acc = result.candidates
    rej = result.rejected

    def _mean(vals: List[float]) -> float:
        vals = [v for v in vals if v is not None]
        return round(sum(vals) / len(vals), 1) if vals else 0.0

    return {
        "accepted": len(acc), "rejected": len(rej),
        "avg_quality": _mean([c.quality_score for c in acc]),
        "avg_blur": _mean([c.quality_components.get("blur", 0.0) for c in acc]),
        "avg_brightness": _mean([c.quality_components.get("brightness", 0.0) for c in acc]),
        "avg_mouth_size": [0.0, 0.0], "avg_pose": [0.0, 0.0],
        "processing_time_s": float(result.summary.get("elapsed_s", 0.0)),
        "avg_fps": float(result.summary.get("fps", 0.0)),
        "top_best": [], "top_rejected": [],
        "files_modified": [], "videos": [],
        "no_face_frames": 0, "out_of_scope_frames": 0,
    }


def _resolve_thumb(crop_file: str, summary: Dict[str, Any]) -> Optional[str]:
    if not crop_file:
        return None
    dataset_root = Path(summary.get("dataset_root", "dataset"))
    session_dir = Path(summary.get("session_dir", dataset_root / "_pending"))
    if crop_file.startswith("rejected/"):
        path = dataset_root / crop_file
    elif crop_file.startswith("crops/"):
        path = session_dir / crop_file
    else:
        path = session_dir / crop_file
    return _read_thumb(path)


def render_run_summary(
    result: ProcessResult,
    *,
    out_html: Optional[Path] = None,
) -> Dict[str, Any]:
    """Print a console report of an auto-build run; optionally write HTML.

    Returns a machine-readable summary dict (the builder's ``_report``).
    """
    report = _report_dict(result) or _fallback_report(result)
    summary = result.summary
    session_dir = Path(summary.get("session_dir", "dataset/_pending"))

    # ── Console ──
    print("=" * 72)
    print("Automatic dataset build report")
    print("=" * 72)
    print(f"Accepted frames        : {report.get('accepted', 0)}")
    print(f"Rejected frames        : {report.get('rejected', 0)}")
    print(f"  no-face (aggregated) : {report.get('no_face_frames', 0)}")
    print(f"  out-of-scope         : {report.get('out_of_scope_frames', 0)}")
    print(f"Average quality        : {report.get('avg_quality', 0)}/100")
    print(f"Average blur           : {report.get('avg_blur', 0)}/100")
    print(f"Average brightness     : {report.get('avg_brightness', 0)}/100")
    mouth = report.get("avg_mouth_size") or [0, 0]
    print(f"Average mouth size     : {mouth[0]}x{mouth[1]} px")
    pose = report.get("avg_pose") or [0, 0]
    print(f"Average pose           : yaw {pose[0]:.1f}° / roll {pose[1]:.1f}°")
    print(f"Processing time        : {report.get('processing_time_s', 0):.1f}s")
    print(f"Average FPS            : {report.get('avg_fps', 0):.1f}")

    labels = summary.get("labels") or {}
    if labels:
        print("Per-label counts       : " + ", ".join(
            f"{k}={v}" for k, v in sorted(labels.items())))

    print("\nTop 10 best samples (by Overall score):")
    for i, row in enumerate(report.get("top_best", [])[:10], 1):
        print(f"  {i:>2}. {row.get('label',''):<16} score={row.get('score',0):>5.1f} "
              f"blur={row.get('components',{}).get('blur',0):>5.1f} "
              f"pose={row.get('components',{}).get('pose',0):>5.1f} "
              f"speech={row.get('components',{}).get('speech',0):>5.1f} "
              f"@t={row.get('timestamp_s',0):>6.2f}s")
    print("\nTop 10 rejected samples (by score):")
    for i, row in enumerate(report.get("top_rejected", [])[:10], 1):
        print(f"  {i:>2}. reason={row.get('reason',''):<12} score={row.get('score',0):>5.1f} "
              f"blur={row.get('components',{}).get('blur',0):>5.1f} "
              f"pose={row.get('components',{}).get('pose',0):>5.1f}")
    if report.get("files_modified"):
        print("\nFiles modified:")
        for f in report["files_modified"][:20]:
            print(f"  + {f}")
    print("\nArchitecture diagram:")
    print(ARCHITECTURE_DIAGRAM)
    print("Reasons for architectural changes:")
    for i, note in enumerate(ARCHITECTURE_NOTES, 1):
        print(f"  {i}. {note['what']}")
        print(f"     why: {note['why']}")
    print("=" * 72)

    if out_html is not None:
        _write_html_report(result, report, summary, session_dir, out_html)
    return report


def _write_html_report(result: ProcessResult, report: Dict[str, Any],
                       summary: Dict[str, Any], session_dir: Path,
                       out_html: Path) -> None:
    def _cell(o: Any) -> str:
        return f"<td>{_html.escape(str(o))}</td>"

    mouth = report.get("avg_mouth_size") or [0, 0]
    pose = report.get("avg_pose") or [0, 0]
    metrics = (
        _metric("✅", str(report.get("accepted", 0)), "Accepted Frames")
        + _metric("🚫", str(report.get("rejected", 0)), "Rejected Frames")
        + _metric("⭐", f"{report.get('avg_quality', 0)}/100", "Average Quality")
        + _metric("🔍", f"{report.get('avg_blur', 0)}/100", "Average Blur")
        + _metric("☀️", f"{report.get('avg_brightness', 0)}/100", "Average Brightness")
        + _metric("👄", f"{mouth[0]:.0f}×{mouth[1]:.0f} px", "Average Mouth Size")
        + _metric("🙂", f"yaw {pose[0]:.0f}° / roll {pose[1]:.0f}°", "Average Pose")
        + _metric("⏱️", f"{report.get('processing_time_s', 0):.1f} s", "Processing Time")
        + _metric("🎞️", f"{report.get('avg_fps', 0):.1f}", "Average FPS")
    )

    def _sample_card(row: Dict[str, Any], *, rejected: bool) -> str:
        tag = "rej" if rejected else "ok"
        thumb = _resolve_thumb(row.get("crop_file", ""), summary)
        img = (f'<img src="{thumb}">' if thumb
               else '<div class="noimg">no preview</div>')
        badge = (f'<span class="badge {tag}">{_html.escape(row.get("reason", "accepted"))}</span>'
                 if rejected else "")
        comps = _component_bars(row.get("components", {}))
        sub = (f"label <b>{_html.escape(row.get('label',''))}</b>"
               f" · t={row.get('timestamp_s',0):.2f}s"
               f"{' · seg ' + str(row.get('recording_session','')) if not rejected else ''}")
        return (
            f'<div class="card"><div class="thumb">{img}</div>'
            f'<div class="body"><div class="score">Overall {row.get("score",0):.0f}/100 {badge}</div>'
            f'<div class="sub">{sub}</div>{comps}</div></div>')

    best_cards = "".join(_sample_card(r, rejected=False)
                         for r in report.get("top_best", [])[:10]) or "<p>No accepted samples.</p>"
    rej_cards = "".join(_sample_card(r, rejected=True)
                        for r in report.get("top_rejected", [])[:10]) or "<p>No rejected samples.</p>"

    files_rows = "".join(
        f"<tr>{_cell(f)}</tr>" for f in report.get("files_modified", [])) or "<tr><td>—</td></tr>"
    videos_rows = "".join(
        f"<tr>{_cell(v)}</tr>" for v in report.get("videos", [])) or "<tr><td>—</td></tr>"

    notes_html = "".join(
        f'<li><b>{_html.escape(n["what"])}</b><p>{_html.escape(n["why"])}</p></li>'
        for n in ARCHITECTURE_NOTES)

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Autobuild Report · {datetime.now().strftime('%Y-%m-%d %H:%M')}</title>
<style>
:root {{ --bg:#0e1117; --card:#161b22; --line:#21262d; --fg:#e6edf3;
        --muted:#8b949e; --acc:#58a6ff; --ok:#3fb950; --rej:#f85149; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--fg);
        font:14px/1.5 ui-sans-serif, system-ui, sans-serif; padding:32px; }}
h1 {{ font-size:24px; margin:0 0 4px; }}
h2 {{ font-size:17px; margin:32px 0 12px; border-bottom:1px solid var(--line); padding-bottom:6px; }}
.sub {{ color:var(--muted); font-size:13px; }}
.metrics {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
            gap:10px; margin-top:20px; }}
.metric {{ background:var(--card); border:1px solid var(--line); border-radius:10px;
           padding:12px 14px; }}
.metric .icon {{ font-size:16px; }}
.metric .val {{ font-size:22px; font-weight:700; margin-top:2px; }}
.metric .lab {{ color:var(--muted); font-size:12px; }}
.metric .sub {{ color:var(--muted); font-size:11px; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr));
          gap:10px; margin-top:8px; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:10px;
         padding:10px; display:flex; gap:12px; }}
.thumb img {{ width:100px; height:100%; object-fit:contain; border-radius:6px; background:#000; }}
.thumb .noimg {{ width:100px; height:46px; display:flex; align-items:center;
                 justify-content:center; color:var(--muted); font-size:11px;
                 background:#0b0e13; border-radius:6px; }}
.body {{ flex:1; min-width:0; }}
.score {{ font-size:15px; font-weight:700; }}
.badge {{ display:inline-block; padding:1px 8px; border-radius:99px; font-size:11px;
          margin-left:6px; vertical-align:middle; }}
.badge.ok {{ background:#12281b; color:var(--ok); }}
.badge.rej {{ background:#2d1414; color:var(--rej); }}
.sub {{ color:var(--muted); font-size:11px; margin:2px 0 6px; }}
.bar-row {{ display:flex; align-items:center; gap:6px; font-size:11px; margin:1px 0; }}
.bname {{ width:70px; color:var(--muted); text-align:right; }}
.bar {{ flex:1; background:#0b0e13; border-radius:4px; height:6px; overflow:hidden; }}
.fill {{ background:linear-gradient(90deg,#58a6ff,#3fb950); height:100%; }}
.bval {{ width:26px; color:var(--muted); text-align:right; }}
table {{ width:100%; border-collapse:collapse; margin-top:8px; font-size:13px; }}
th, td {{ text-align:left; padding:6px 10px; border-bottom:1px solid var(--line); }}
th {{ color:var(--muted); font-weight:600; }}
pre.diagram {{ background:#0b0e13; border:1px solid var(--line); border-radius:10px;
               padding:16px; overflow-x:auto; font-size:12px; line-height:1.45; }}
ol.notes li {{ margin:10px 0; }}
ol.notes p {{ color:var(--muted); margin:4px 0 0; }}
</style></head><body>
<h1>🧠 Automatic Dataset Build Report</h1>
<div class="sub">{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ·
session <b>{_html.escape(str(summary.get("session_id", "")))}</b></div>
<div class="metrics">{metrics}</div>

<h2>📊 Aggregate</h2>
<table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>
<tr><td>Accepted frames</td><td>{report.get("accepted", 0)}</td></tr>
<tr><td>Rejected frames</td><td>{report.get("rejected", 0)}</td></tr>
<tr><td>No-face frames (aggregated)</td><td>{report.get("no_face_frames", 0)}</td></tr>
<tr><td>Out-of-scope frames (aggregated)</td><td>{report.get("out_of_scope_frames", 0)}</td></tr>
<tr><td>Average quality</td><td>{report.get("avg_quality", 0)}/100</td></tr>
<tr><td>Average blur</td><td>{report.get("avg_blur", 0)}/100</td></tr>
<tr><td>Average brightness</td><td>{report.get("avg_brightness", 0)}/100</td></tr>
<tr><td>Average mouth size</td><td>{mouth[0]:.1f} × {mouth[1]:.1f} px</td></tr>
<tr><td>Average pose</td><td>yaw {pose[0]:.1f}° · roll {pose[1]:.1f}°</td></tr>
<tr><td>Processing time</td><td>{report.get("processing_time_s", 0):.1f} s</td></tr>
<tr><td>Average FPS</td><td>{report.get("avg_fps", 0):.1f}</td></tr>
</tbody></table>

<h2>🏆 Top 10 best samples</h2>
<div class="cards">{best_cards}</div>

<h2>🗑️ Top 10 rejected samples</h2>
<div class="cards">{rej_cards}</div>

<h2>📁 Files modified</h2>
<table><thead><tr><th>Path</th></tr></thead><tbody>{files_rows}</tbody></table>

<h2>🎞️ Input videos</h2>
<table><thead><tr><th>Video</th></tr></thead><tbody>{videos_rows}</tbody></table>

<h2>🏗️ Architecture diagram</h2>
<pre class="diagram">{_html.escape(ARCHITECTURE_DIAGRAM)}</pre>

<h2>🧾 Reason for every architectural change</h2>
<ol class="notes">{notes_html}</ol>
</body></html>"""

    try:
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(page, encoding="utf-8")
        log.info("Wrote build report to %s", out_html)
    except OSError as exc:  # noqa: BLE001
        log.warning("Could not write HTML report: %s", exc)


__all__ = ["render_run_summary", "ARCHITECTURE_DIAGRAM", "ARCHITECTURE_NOTES"]
