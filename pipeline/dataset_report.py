"""Self-contained HTML Dataset Quality Report.

Renders a :class:`~pipeline.dataset_inspector.DatasetInspection` into a
single-file HTML report with inline CSS and base64-embedded charts — no
external assets, works offline, opens in any browser.

Usage::

    from pipeline.dataset_inspector import inspect_dataset
    from pipeline.dataset_report import render_dataset_report

    insp = inspect_dataset(dataset_root, charts_dir=work / "charts")
    render_dataset_report(insp, work / "charts", work / "report.html")
"""

from __future__ import annotations

import base64
import html as html_mod
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from training.utils import log

_ACCENT = "#2a78d6"
_GRADES = {"A": "#008300", "B": "#2a78d6", "C": "#eda100",
           "D": "#eb6834", "F": "#e34948"}

_CSS = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { font-family: -apple-system, "Segoe UI", Roboto, Arial, sans-serif;
       margin: 0; background: #f5f4f1; color: #262624; }
.wrap { max-width: 1060px; margin: 0 auto; padding: 28px 20px 60px; }
header.hero { display: flex; align-items: center; gap: 28px; flex-wrap: wrap;
       background: #ffffff; border: 1px solid #e2e0dc; border-radius: 14px;
       padding: 22px 26px; margin-bottom: 22px; }
h1 { margin: 0 0 4px; font-size: 22px; }
.sub { color: #52514e; font-size: 13px; }
.score { display: flex; align-items: center; gap: 16px; margin-left: auto; }
.score-num { font-size: 46px; font-weight: 700; line-height: 1; }
.grade { font-size: 30px; font-weight: 800; color: #fff; width: 58px; height: 58px;
       border-radius: 50%; display: grid; place-items: center; }
.bar { width: 190px; height: 10px; background: #e8e6e1; border-radius: 6px;
       overflow: hidden; margin-top: 6px; }
.bar-fill { height: 100%; border-radius: 6px; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
       gap: 12px; margin-bottom: 22px; }
.card { background: #fff; border: 1px solid #e2e0dc; border-radius: 12px; padding: 14px 16px; }
.card-label { font-size: 12px; color: #6c6a66; text-transform: uppercase;
       letter-spacing: .04em; margin-bottom: 6px; }
.card-value { font-size: 22px; font-weight: 700; }
.card-sub { font-size: 12px; color: #52514e; margin-top: 4px; }
section { background: #fff; border: 1px solid #e2e0dc; border-radius: 14px;
       padding: 20px 24px; margin-bottom: 22px; }
section h2 { margin: 0 0 14px; font-size: 16px; }
.charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
       gap: 18px; }
.charts img { width: 100%; border-radius: 8px; border: 1px solid #ecebe7; }
table { border-collapse: collapse; width: 100%; font-size: 12.5px; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #ecebe7;
       white-space: nowrap; }
th { background: #faf9f7; color: #6c6a66; font-weight: 600; font-size: 11.5px;
       text-transform: uppercase; letter-spacing: .03em; }
tbody tr:hover { background: #faf9f7; }
.num { text-align: right; font-variant-numeric: tabular-nums; }
.score-cell { font-weight: 700; }
.recs { margin: 0; padding-left: 20px; }
.recs li { margin: 4px 0; }
.pill { display: inline-block; padding: 2px 9px; border-radius: 999px;
       font-size: 11.5px; font-weight: 600; background: #eef2fa; color: #1f4e97;
       margin: 2px 4px 2px 0; }
.pill.warn { background: #fdf3e3; color: #8a5b00; }
.pill.bad  { background: #fdebec; color: #a11b1a; }
.footnote { font-size: 12px; color: #6c6a66; line-height: 1.55; }
.footnote dt { font-weight: 600; color: #52514e; }
.footnote dd { margin: 0 0 8px; }
.empty { color: #6c6a66; font-size: 13px; }
"""


def _img_b64(path: Path) -> Optional[str]:
    try:
        if not path.exists():
            return None
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"
    except OSError:
        return None


def _esc(value: Any) -> str:
    return html_mod.escape(str(value) if value is not None else "—")


def _num(value: Any, nd: int = 1) -> str:
    try:
        return f"{float(value):.{nd}f}"
    except (TypeError, ValueError):
        return "—"


def _card(label: str, value: str, sub: str = "") -> str:
    return f"""<div class="card"><div class="card-label">{label}</div>
    <div class="card-value">{value}</div>{f'<div class="card-sub">{sub}</div>' if sub else ''}</div>"""


def _chart_embed(charts_dir: Path, filename: str) -> str:
    data = _img_b64(charts_dir / filename)
    return f'<img src="{data}" alt="{_esc(filename)}">' if data else ""


def render_dataset_report(inspection, charts_dir: Path, out_html: Path) -> Path:
    """Render the inspection to a self-contained HTML report."""
    charts_dir = Path(charts_dir)
    labels = inspection.labels or []

    # ── Hero ────────────────────────────────────────────────────────────────
    grade_color = _GRADES.get(inspection.grade, "#6c6a66")
    bar_color = grade_color
    hero = f"""
    <header class="hero">
      <div>
        <h1>📊 Dataset Quality Inspector</h1>
        <div class="sub">{_esc(inspection.dataset_root)} · computed {_esc(inspection.computed_at)}</div>
      </div>
      <div class="score">
        <div class="score-num" style="color:{bar_color}">{_num(inspection.overall_score, 0)}</div>
        <div>
          <div style="font-size:12px;color:#6c6a66;text-transform:uppercase;letter-spacing:.04em">Quality score</div>
          <div class="bar"><div class="bar-fill" style="width:{max(0,min(100,float(inspection.overall_score))):.0f}%;background:{bar_color}"></div></div>
        </div>
        <div class="grade" style="background:{grade_color}">{_esc(inspection.grade)}</div>
      </div>
    </header>"""

    # ── Summary cards ───────────────────────────────────────────────────────
    avg_w = sum(lr.mouth_w_mean for lr in labels) / len(labels) if labels else 0
    avg_h = sum(lr.mouth_h_mean for lr in labels) / len(labels) if labels else 0
    total_sessions = sum(lr.recording_sessions for lr in labels)
    total_speakers = sum(lr.unique_speakers for lr in labels)
    dup_pct = (sum(lr.duplicate_pct * lr.samples for lr in labels)
               / inspection.total_samples) if inspection.total_samples else 0.0
    cards = "".join([
        _card("Samples", f"{inspection.total_samples:,}"),
        _card("Classes", f"{inspection.total_classes}"),
        _card("Balance", _num(inspection.balance_ratio, 2),
              "min/max ratio"),
        _card("Duplicates", f"{_num(dup_pct, 1)}%"),
        _card("Avg mouth size", f"{avg_w:.0f}×{avg_h:.0f} px"),
        _card("Recording sessions", f"{total_sessions}",
              "estimated"),
        _card("Unique speakers", f"{total_speakers}",
              "estimated"),
        _card("Rejected samples", f"{sum(inspection.rejected_by_reason.values())}"),
    ])

    # ── Recommendations ─────────────────────────────────────────────────────
    recs_html = "".join(f"<li>{_esc(r)}</li>" for r in inspection.recommendations) \
        if inspection.recommendations else "<li class='empty'>No urgent dataset-wide issues detected.</li>"
    rec_section = f"""
    <section>
      <h2>🎯 Automatic Recommendations</h2>
      <ul class="recs">{recs_html}</ul>
    </section>"""

    # ── Per-label table ─────────────────────────────────────────────────────
    rows = ""
    for lr in labels:
        pill = ""
        if lr.quality_score >= 75:
            pill = "<span class='pill'>good</span>"
        elif lr.quality_score >= 60:
            pill = "<span class='pill warn'>fair</span>"
        else:
            pill = "<span class='pill bad'>poor</span>"
        mouth = f"{_num(lr.mouth_w_mean, 0)}×{_num(lr.mouth_h_mean, 0)}" \
            if lr.mouth_w_mean else "—"
        rows += f"""
        <tr>
          <td><strong>{_esc(lr.label)}</strong></td>
          <td class="num">{lr.samples}</td>
          <td class="num">{_num(lr.duplicate_pct, 1)}%</td>
          <td class="num">{_num(lr.blur_pct, 1)}%</td>
          <td class="num">{_num(lr.brightness_mean, 0)}</td>
          <td class="num">{_num(lr.contrast_mean, 0)}</td>
          <td class="num">{mouth}</td>
          <td class="num">{lr.speed_slow}/{lr.speed_medium}/{lr.speed_fast}</td>
          <td class="num">{lr.recording_sessions}</td>
          <td class="num">{lr.unique_speakers}</td>
          <td class="num">{lr.rejected_samples}</td>
          <td class="num score-cell">{_num(lr.quality_score, 0)}</td>
          <td>{pill}</td>
        </tr>"""
    table = f"""
    <section>
      <h2>📋 Per-Label Metrics</h2>
      <div style="overflow-x:auto">
      <table>
        <thead><tr>
          <th>Label</th><th class="num">Samples</th><th class="num">Dup %</th>
          <th class="num">Blur %</th><th class="num">Brightness</th>
          <th class="num">Contrast</th><th class="num">Mouth (W×H)</th>
          <th class="num">Speed S/M/F</th><th class="num">Sessions</th>
          <th class="num">Speakers</th><th class="num">Rejected</th>
          <th class="num">Score</th><th></th>
        </tr></thead>
        <tbody>{rows}</tbody>
      </table>
      </div>
      <p class="footnote" style="margin-top:10px">Speed shows slow / medium / fast
        motion-proxy counts. Speakers and sessions are estimates (see methodology).</p>
    </section>"""

    # ── Charts ──────────────────────────────────────────────────────────────
    chart_names = ["class_balance.png", "rejected_reasons.png", "brightness.png",
                   "contrast.png", "blur.png", "mouth_size.png", "speed.png",
                   "per_label_heatmap.png", "correlation.png"]
    embeds = "".join(_chart_embed(charts_dir, name) for name in chart_names)
    charts = f"""
    <section>
      <h2>📈 Visualisations</h2>
      <div class="charts">{embeds}</div>
    </section>"""

    # ── Per-label recommendations ───────────────────────────────────────────
    per_label_recs = ""
    for lr in labels:
        if not lr.recommendations:
            continue
        pills = "".join(f"<span class='pill warn'>{_esc(r)}</span>"
                        for r in lr.recommendations)
        per_label_recs += f"<div style='margin:8px 0'><strong>{_esc(lr.label)}:</strong> {pills}</div>"
    plr_section = f"""
    <section>
      <h2>🔎 Per-Label Recommendations</h2>
      {per_label_recs or '<span class="empty">No per-label recommendations.</span>'}
    </section>"""

    # ── Methodology ─────────────────────────────────────────────────────────
    method = "".join(f"<dt>{_esc(k.replace('_', ' '))}</dt><dd>{_esc(v)}</dd>"
                     for k, v in inspection.methodology.items())
    footnote = f"""
    <section>
      <h2>🧪 Methodology</h2>
      <dl class="footnote">{method}</dl>
      <p class="footnote">Quality score: 0-100 composite penalising insufficient
        samples, duplicates, blur, poor lighting, low speaker/session diversity and
        missing speech-rate range. Overall score is the sample-count-weighted mean
        of the per-label scores.</p>
    </section>"""

    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dataset Quality Inspector — {_esc(inspection.grade)} ({_num(inspection.overall_score, 0)})</title>
<style>{_CSS}</style></head>
<body><div class="wrap">
{hero}
<div class="cards">{cards}</div>
{rec_section}
{plr_section}
{table}
{charts}
{footnote}
<p class="footnote" style="text-align:center;margin-top:26px">
  Generated {datetime.now().strftime("%Y-%m-%d %H:%M")} · LipNet AI Dataset Inspector</p>
</div></body></html>"""

    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")
    log.info("Dataset quality report written: %s", out_html)
    return out_html
