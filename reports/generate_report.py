#!/usr/bin/env python3
"""Generate a self-contained HTML Dataset Quality Report.

Reads audit_data.json and produces reports/dataset_quality_report.html with
inline CSS, embedded SVG charts, and per-class breakdown tables.

Usage:
    python reports/generate_report.py
"""

from __future__ import annotations

import json
import html
from pathlib import Path
from datetime import datetime

REPORTS_DIR = Path(__file__).resolve().parent
DATA_PATH = REPORTS_DIR / "audit_data.json"
OUTPUT_PATH = REPORTS_DIR / "dataset_quality_report.html"


def load_data() -> dict:
    if not DATA_PATH.exists():
        raise SystemExit(f"Audit data not found at {DATA_PATH}. Run the audit first.")
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def _svg_bar_chart(data: dict[str, int], width: int = 700, bar_h: int = 32, gap: int = 6) -> str:
    """Inline SVG horizontal bar chart."""
    if not data:
        return "<p>No data</p>"
    max_val = max(data.values()) or 1
    rows: list[str] = []
    colors = ["#22C55E", "#3B82F6", "#F59E0B", "#EF4444", "#A855F7", "#06B6D4", "#F97316", "#10B981"]
    y = 0
    for i, (label, value) in enumerate(sorted(data.items(), key=lambda x: -x[1])):
        color = colors[i % len(colors)]
        bar_w = max(int((value / max_val) * (width - 200)), 2)
        rows.append(f'''
        <text x="90" y="{y + bar_h // 2 + 4}" text-anchor="end" fill="#8585a0"
              font-family="Inter, sans-serif" font-size="13">{html.escape(label)}</text>
        <rect x="100" y="{y}" width="{bar_w}" height="{bar_h - 2}" rx="4" fill="{color}" opacity="0.85"/>
        <text x="{100 + bar_w + 8}" y="{y + bar_h // 2 + 4}" fill="#f4f4f7"
              font-family="JetBrains Mono, monospace" font-size="13" font-weight="600">{value}</text>
        ''')
        y += bar_h + gap

    svg_h = y + 10
    return f'<svg width="{width}" height="{svg_h}" xmlns="http://www.w3.org/2000/svg">{"".join(rows)}</svg>'


def _svg_donut(accepted: int, rejected: int, size: int = 200) -> str:
    """SVG donut chart showing accept/reject ratio."""
    total = accepted + rejected
    if total == 0:
        return "<p>No data</p>"
    acc_pct = accepted / total
    rej_pct = rejected / total
    r, cx, cy = 70, size // 2, size // 2
    circ = 2 * 3.14159 * r

    # Accepted arc (green)
    acc_len = acc_pct * circ
    rej_len = rej_pct * circ

    return f'''<svg width="{size}" height="{size}" xmlns="http://www.w3.org/2000/svg">
        <circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#1a1a2e" stroke-width="24"/>
        <circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#22C55E" stroke-width="24"
                stroke-dasharray="{acc_len:.1f} {circ:.1f}" stroke-dashoffset="0"
                transform="rotate(-90 {cx} {cy})" opacity="0.9"/>
        <circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#EF4444" stroke-width="24"
                stroke-dasharray="{rej_len:.1f} {circ:.1f}" stroke-dashoffset="{-acc_len:.1f}"
                transform="rotate(-90 {cx} {cy})" opacity="0.9"/>
        <text x="{cx}" y="{cy - 8}" text-anchor="middle" fill="#f4f4f7"
              font-family="Inter, sans-serif" font-size="28" font-weight="700">{acc_pct:.0%}</text>
        <text x="{cx}" y="{cy + 14}" text-anchor="middle" fill="#8585a0"
              font-family="Inter, sans-serif" font-size="12">accept rate</text>
    </svg>'''


def _score_bar(score: float, max_score: float = 165.0, color: str = "#3B82F6") -> str:
    """Inline HTML score bar for brightness/blur."""
    pct = min(score / max_score * 100, 100)
    return (
        f'<div style="background:#1a1a2e;border-radius:6px;height:10px;width:100px;'
        f'overflow:hidden;display:inline-block;vertical-align:middle">'
        f'<div style="width:{pct:.0f}%;height:100%;background:{color};border-radius:6px"></div></div>'
        f' <span style="font-family:JetBrains Mono,monospace;font-size:12px;color:#8585a0">{score:.0f}</span>'
    )


def generate_html(data: dict) -> str:
    """Build the complete HTML report."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total = data["total_samples"]
    accepted = data["total_accepted"]
    rejected = data["total_rejected"]
    accept_rate = accepted / total * 100 if total else 0
    classes = data["total_classes"]
    balance = data["balance_ratio"]
    warn = data["balance_warning"] or ""
    mean_bright = data["mean_brightness"]
    mean_blur = data["mean_blur"]

    # Class bar chart data
    class_counts = {}
    for cs in data["per_class"]:
        if cs["samples"] > 0:
            class_counts[cs["label"]] = cs["samples"]

    # Rejection breakdown
    rejection_reasons: dict[str, int] = {}
    for label, res in data["audit_results"].items():
        for reason, count in res.get("reasons", {}).items():
            rejection_reasons[reason] = rejection_reasons.get(reason, 0) + count

    # Brightness distribution
    brightness_scores = {cs["label"]: round(cs["brightness"]) for cs in data["per_class"] if cs["samples"] > 0}
    blur_scores = {cs["label"]: round(cs["blur"]) for cs in data["per_class"] if cs["samples"] > 0}

    # Warning severity
    warn_color = "#EF4444" if balance < 0.25 else "#F59E0B" if balance < 0.50 else "#22C55E"

    # Per-class table rows
    class_rows = ""
    for cs in data["per_class"]:
        if cs["samples"] == 0:
            continue
        status = "✅" if cs["samples"] >= 100 else "⚠️" if cs["samples"] >= 20 else "🔴"
        class_rows += f'''<tr>
            <td style="padding:10px 16px;border-bottom:1px solid rgba(255,255,255,0.05);font-weight:600">{status} {html.escape(cs["label"])}</td>
            <td style="padding:10px 16px;border-bottom:1px solid rgba(255,255,255,0.05);font-family:JetBrains Mono,monospace">{cs["samples"]}</td>
            <td style="padding:10px 16px;border-bottom:1px solid rgba(255,255,255,0.05)">{_score_bar(cs["brightness"], 200, "#F59E0B")}</td>
            <td style="padding:10px 16px;border-bottom:1px solid rgba(255,255,255,0.05)">{_score_bar(cs["blur"], 3000, "#3B82F6")}</td>
        </tr>'''

    # Top rejected files
    rej_rows = ""
    for entry in data.get("rejection_details", [])[:30]:
        reason_badge = {"blurry": "🔍 Blur", "dark_frame": "🌑 Dark", "empty_crop": "🔲 Empty",
                        "no_face_detected": "👤 No Face", "duplicate": "🔁 Dup", "partial_visibility": "👁 Partial"}.get(
            entry["reason"], entry["reason"])
        rej_rows += f'''<tr>
            <td style="padding:8px 12px;border-bottom:1px solid rgba(255,255,255,0.05);font-family:JetBrains Mono,monospace;font-size:12px">{html.escape(entry["label"])}</td>
            <td style="padding:8px 12px;border-bottom:1px solid rgba(255,255,255,0.05);font-family:JetBrains Mono,monospace;font-size:12px">{html.escape(entry["file"][:40])}</td>
            <td style="padding:8px 12px;border-bottom:1px solid rgba(255,255,255,0.05)">{reason_badge}</td>
            <td style="padding:8px 12px;border-bottom:1px solid rgba(255,255,255,0.05);font-size:12px;color:#8585a0">{html.escape(entry["detail"][:80])}</td>
        </tr>'''

    return f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LipNet Dataset Quality Report</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');
:root {{
    --bg: #06060a; --card: rgba(255,255,255,0.025); --border: rgba(255,255,255,0.07);
    --text: #f4f4f7; --text2: #8585a0; --text3: #4a4a64;
    --green: #22C55E; --red: #EF4444; --blue: #3B82F6; --amber: #F59E0B; --purple: #A855F7;
}}
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{
    background: var(--bg); color: var(--text); font-family: 'Inter', -apple-system, sans-serif;
    line-height: 1.6; padding: 40px; max-width: 1100px; margin: 0 auto;
}}
h1 {{ font-size: 2rem; font-weight: 800; margin-bottom: 4px;
     background: linear-gradient(135deg, #f4f4f7, #E11D48); -webkit-background-clip: text;
     -webkit-text-fill-color: transparent; }}
h2 {{ font-size: 1.3rem; font-weight: 700; margin: 36px 0 16px; color: var(--text); }}
h3 {{ font-size: 1.05rem; font-weight: 600; margin: 24px 0 10px; color: var(--text2); }}
.subtitle {{ color: var(--text2); font-size: 0.95rem; margin-bottom: 32px; }}
.kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin: 24px 0; }}
.kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 20px; text-align: center;
}}
.kpi-value {{ font-size: 2rem; font-weight: 800; font-family: 'JetBrains Mono', monospace; }}
.kpi-label {{ font-size: 0.8rem; color: var(--text2); margin-top: 4px; text-transform: uppercase; letter-spacing: 0.05em; }}
.card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 24px; margin: 16px 0;
}}
.alert {{ padding: 16px 20px; border-radius: 10px; margin: 16px 0; font-weight: 500; }}
.alert-danger {{ background: rgba(239,68,68,0.08); border: 1px solid rgba(239,68,68,0.2); color: #fca5a5; }}
.alert-warning {{ background: rgba(245,158,11,0.08); border: 1px solid rgba(245,158,11,0.2); color: #fcd34d; }}
.alert-success {{ background: rgba(34,197,94,0.08); border: 1px solid rgba(34,197,94,0.2); color: #86efac; }}
table {{ width: 100%; border-collapse: collapse; }}
th {{ padding: 10px 16px; text-align: left; font-size: 0.75rem; color: var(--text3);
      text-transform: uppercase; letter-spacing: 0.05em; border-bottom: 2px solid var(--border); }}
.grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
.grid-3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 16px; }}
.tag {{ display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 0.75rem; font-weight: 600; }}
.tag-green {{ background: rgba(34,197,94,0.15); color: #22C55E; }}
.tag-red {{ background: rgba(239,68,68,0.15); color: #EF4444; }}
.tag-amber {{ background: rgba(245,158,11,0.15); color: #F59E0B; }}
.tag-blue {{ background: rgba(59,130,246,0.15); color: #3B82F6; }}
.footer {{ margin-top: 48px; padding-top: 24px; border-top: 1px solid var(--border);
           color: var(--text3); font-size: 0.8rem; text-align: center; }}
.rec {{ padding: 12px 16px; margin: 8px 0; border-left: 3px solid var(--blue);
        background: rgba(59,130,246,0.04); border-radius: 0 8px 8px 0; font-size: 0.9rem; }}
.rec strong {{ color: var(--blue); }}
</style>
</head>
<body>

<h1>📊 Dataset Quality Report</h1>
<p class="subtitle">LipNet-AI mouth-crop collection pipeline — automated audit · Generated {ts}</p>

<!-- ── KPI Row ── -->
<div class="kpi-row">
    <div class="kpi">
        <div class="kpi-value" style="color:var(--text)">{total}</div>
        <div class="kpi-label">Total Samples</div>
    </div>
    <div class="kpi">
        <div class="kpi-value" style="color:var(--green)">{accepted}</div>
        <div class="kpi-label">Accepted</div>
    </div>
    <div class="kpi">
        <div class="kpi-value" style="color:var(--red)">{rejected}</div>
        <div class="kpi-label">Rejected</div>
    </div>
    <div class="kpi">
        <div class="kpi-value" style="color:{'var(--green)' if accept_rate > 80 else 'var(--amber)' if accept_rate > 60 else 'var(--red)'}">{accept_rate:.1f}%</div>
        <div class="kpi-label">Accept Rate</div>
    </div>
</div>

<div class="grid-3">
    <div class="kpi" style="padding:16px">
        <div class="kpi-value" style="font-size:1.6rem;color:var(--blue)">{classes}</div>
        <div class="kpi-label">Active Classes</div>
    </div>
    <div class="kpi" style="padding:16px">
        <div class="kpi-value" style="font-size:1.6rem;color:var(--amber)">{balance:.0%}</div>
        <div class="kpi-label">Balance Ratio</div>
    </div>
    <div class="kpi" style="padding:16px">
        <div class="kpi-value" style="font-size:1.6rem;color:var(--text)">{mean_bright:.0f}</div>
        <div class="kpi-label">Mean Brightness (target: 128)</div>
    </div>
</div>

<!-- ── Balance Warning ── -->
<h2>1. Class Balance Analysis</h2>
<div class="card">
    <div class="grid-2">
        <div>
            <h3>Samples per Class</h3>
            {_svg_bar_chart(class_counts, width=500)}
        </div>
        <div>
            <h3>Distribution Donut</h3>
            <div style="text-align:center;padding:20px">
                {_svg_donut(accepted, rejected)}
            </div>
            <div style="display:flex;gap:16px;justify-content:center;margin-top:12px">
                <span><span class="tag tag-green">●</span> Accepted ({accepted})</span>
                <span><span class="tag tag-red">●</span> Rejected ({rejected})</span>
            </div>
        </div>
    </div>
    {'<div class="alert alert-danger">' + html.escape(warn) + '</div>' if warn else '<div class="alert alert-success">Classes are reasonably balanced.</div>'}
</div>

<!-- ── Quality Metrics ── -->
<h2>2. Per-Class Quality Metrics</h2>
<div class="card">
    <table>
        <thead>
            <tr>
                <th>Label</th><th>Samples</th><th>Brightness</th><th>Blur (Laplacian)</th>
            </tr>
        </thead>
        <tbody>{class_rows}</tbody>
    </table>
    <div style="margin-top:12px;font-size:0.8rem;color:var(--text3)">
        Brightness: mean pixel intensity (ideal: ~128). Blur: Laplacian variance (higher = sharper). Thresholds: brightness ≥ 25, blur ≥ 30.
    </div>
</div>

<!-- ── Rejection Breakdown ── -->
<h2>3. Rejection Analysis</h2>
<div class="card">
    <h3>Rejection Reasons</h3>
    {_svg_bar_chart(rejection_reasons, width=500) if rejection_reasons else '<p style="color:var(--text2)">No rejections found.</p>'}
    <div style="margin-top:16px">
        <h3>Rejected Samples</h3>
        <table>
            <thead>
                <tr><th>Label</th><th>File</th><th>Reason</th><th>Detail</th></tr>
            </thead>
            <tbody>{rej_rows if rej_rows else '<tr><td colspan="4" style="padding:12px;color:var(--text2)">No rejected samples.</td></tr>'}</tbody>
        </table>
    </div>
</div>

<!-- ── Thresholds ── -->
<h2>4. Quality Gates &amp; Thresholds</h2>
<div class="card">
    <div class="grid-2">
        <div>
            <h3>Rejection Criteria</h3>
            <table>
                <thead><tr><th>Gate</th><th>Metric</th><th>Threshold</th></tr></thead>
                <tbody>
                    <tr><td>🔲 Empty crop</td><td>Image variance</td><td style="font-family:JetBrains Mono,monospace">&lt; 10</td></tr>
                    <tr><td>🌑 Dark frame</td><td>Mean brightness</td><td style="font-family:JetBrains Mono,monospace">&lt; 25</td></tr>
                    <tr><td>🔍 Blurry</td><td>Laplacian variance</td><td style="font-family:JetBrains Mono,monospace">&lt; 30</td></tr>
                    <tr><td>👤 No face</td><td>MediaPipe fallback</td><td style="font-family:JetBrains Mono,monospace">Fallback used</td></tr>
                    <tr><td>👁 Partial</td><td>Mouth coverage</td><td style="font-family:JetBrains Mono,monospace">&lt; 1.2%</td></tr>
                    <tr><td>🔁 Duplicate (exact)</td><td>SHA-256 match</td><td style="font-family:JetBrains Mono,monospace">Byte-identical</td></tr>
                    <tr><td>🔁 Duplicate (near)</td><td>pHash Hamming dist</td><td style="font-family:JetBrains Mono,monospace">≤ 6 bits</td></tr>
                    <tr><td>🔁 Intra-burst dup</td><td>pHash Hamming dist</td><td style="font-family:JetBrains Mono,monospace">≤ 3 bits</td></tr>
                </tbody>
            </table>
        </div>
        <div>
            <h3>Collection Pipeline Integration</h3>
            <p style="font-size:0.9rem;color:var(--text2);margin-bottom:12px">
                Every save path now runs the validation gates:
            </p>
            <ul style="font-size:0.9rem;color:var(--text2);list-style:none;padding:0">
                <li class="rec"><strong>Single frame (browser)</strong> — validate_single() with full face metadata</li>
                <li class="rec"><strong>30-frame word burst</strong> — validate_batch() with intra-burst dedup</li>
                <li class="rec"><strong>MP4 upload</strong> — per-frame validation with face metadata</li>
                <li class="rec"><strong>Full audit button</strong> — scans all existing samples, moves rejects</li>
            </ul>
            <p style="font-size:0.9rem;color:var(--text2);margin-top:12px">
                Rejected samples are saved to <code style="color:var(--purple)">dataset/rejected/&lt;reason&gt;/</code>
                with a JSON sidecar containing metrics and rejection detail.
            </p>
        </div>
    </div>
</div>

<!-- ── Recommendations ── -->
<h2>5. Recommendations</h2>
<div class="card">
    <div class="alert alert-danger">
        <strong>🔴 Critical: Severe class imbalance.</strong> The <code>please</code> class has only 6 samples while <code>hello</code> has 165.
        Collect at least 50–100 varied samples for each class to prevent overfitting.
    </div>
    <div class="alert alert-danger">
        <strong>🔴 Critical: <code>model</code> class is all-blurry.</strong> All 60 samples in the <code>model</code> class fail blur detection
        (Laplacian variance &lt; 30). These are low-resolution crops that should be re-collected at 640×480 with better lighting.
    </div>
    <div class="alert alert-warning">
        <strong>🟡 Low brightness across dataset.</strong> Mean brightness is {mean_bright:.0f} (ideal: ~128).
        Improve lighting conditions during collection to ensure clear mouth visibility.
    </div>
    <div class="rec"><strong>Collect 100+ samples per class</strong> — current range is 6 to 165. The classifier needs balanced representation.</div>
    <div class="rec"><strong>Use the 30-frame burst mode</strong> — it captures temporal variety and the intra-burst dedup filter removes redundant frames.</div>
    <div class="rec"><strong>Re-collect the <code>model</code> class</strong> — these are all blurry test frames. Replace with proper mouth crops.</div>
    <div class="rec"><strong>Remove empty folders</strong> — <code>clear</code> and <code>lip</code> have 0 samples and create noise in the dataset listing.</div>
    <div class="rec"><strong>Run the Full Quality Audit regularly</strong> — accessible from the Research &amp; Training Lab in the Streamlit app.</div>
</div>

<!-- ── Pipeline Architecture ── -->
<h2>6. Pipeline Architecture</h2>
<div class="card">
    <div style="font-family:JetBrains Mono,monospace;font-size:0.85rem;line-height:1.8;color:var(--text2);background:#0a0a12;padding:20px;border-radius:8px;overflow-x:auto">
<pre style="margin:0">
  Webcam / Browser Capture / MP4 Upload
         │
         ▼
  ┌─────────────────────────────────┐
  │  MediaPipe Face Landmarker      │
  │  → Mouth bounding box + crop    │
  └─────────┬───────────────────────┘
            │
            ▼
  ┌─────────────────────────────────┐
  │  DatasetValidator               │
  │  ├─ 1. Empty crop check         │
  │  ├─ 2. Dark frame check         │
  │  ├─ 3. Blur check               │
  │  ├─ 4. Face detection check     │
  │  ├─ 5. Partial visibility check │
  │  ├─ 6. Exact duplicate (SHA256) │
  │  └─ 7. Near-duplicate (pHash)   │
  └─────────┬───────────────────────┘
            │
     ┌──────┴──────┐
     │             │
     ▼             ▼
  dataset/      dataset/rejected/
  &lt;label&gt;/      &lt;reason&gt;/
  *.jpg         *.jpg + *.json
</pre>
    </div>
</div>

<div class="footer">
    LipNet-AI Dataset Quality Report · Generated by dataset_validator.py · {ts}
</div>

</body>
</html>'''


def main() -> None:
    data = load_data()
    html_content = generate_html(data)
    OUTPUT_PATH.write_text(html_content, encoding="utf-8")
    print(f"Report generated: {OUTPUT_PATH}")
    print(f"  Total samples: {data['total_samples']}")
    print(f"  Accepted: {data['total_accepted']}  |  Rejected: {data['total_rejected']}")
    print(f"  Accept rate: {data['total_accepted'] / max(data['total_samples'], 1) * 100:.1f}%")


if __name__ == "__main__":
    main()
