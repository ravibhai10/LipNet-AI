"""Publication-quality HTML evaluation report for the mouth-label classifier.

Renders an :class:`~pipeline.evaluation.EvaluationResult` into a self-contained
HTML report with all metrics, embedded charts, per-class tables, cross-validation
results, speaker analysis, false-positive / false-negative analysis, and a
misclassified-samples gallery.
"""

from __future__ import annotations

import base64
import html as html_mod
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from training.utils import log

_CSS = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { font-family: -apple-system, "Segoe UI", Roboto, Arial, sans-serif;
       margin: 0; background: #f5f4f1; color: #262624; }
.wrap { max-width: 1100px; margin: 0 auto; padding: 28px 20px 60px; }
header.hero { display: flex; align-items: center; gap: 24px; flex-wrap: wrap;
       background: #fff; border: 1px solid #e2e0dc; border-radius: 14px;
       padding: 22px 26px; margin-bottom: 22px; }
h1 { margin: 0 0 4px; font-size: 22px; }
h2 { margin: 30px 0 14px; font-size: 16px; }
.sub { color: #52514e; font-size: 13px; }
.kpi { font-size: 42px; font-weight: 700; color: #2a78d6; line-height: 1; }
.kpi-label { font-size: 11px; color: #6c6a66; text-transform: uppercase; letter-spacing: .04em; }
.kpi-group { display: flex; align-items: center; gap: 22px; margin-left: auto; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
       gap: 12px; margin-bottom: 22px; }
.card { background: #fff; border: 1px solid #e2e0dc; border-radius: 12px; padding: 14px 16px; }
.card-label { font-size: 11px; color: #6c6a66; text-transform: uppercase;
       letter-spacing: .04em; margin-bottom: 4px; }
.card-value { font-size: 20px; font-weight: 700; }
.card-sub { font-size: 11px; color: #52514e; margin-top: 3px; }
section { background: #fff; border: 1px solid #e2e0dc; border-radius: 14px;
       padding: 20px 24px; margin-bottom: 22px; }
table { border-collapse: collapse; width: 100%; font-size: 12.5px; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #ecebe7; }
th { background: #faf9f7; color: #6c6a66; font-weight: 600; font-size: 11.5px;
       text-transform: uppercase; letter-spacing: .03em; }
tbody tr:hover { background: #faf9f7; }
.num { text-align: right; font-variant-numeric: tabular-nums; }
.pill { display: inline-block; padding: 2px 9px; border-radius: 999px;
       font-size: 11.5px; font-weight: 600; background: #eef2fa; color: #1f4e97;
       margin: 2px 2px; }
.pill.good { background: #e6f5e6; color: #1a6e1a; }
.pill.warn { background: #fdf3e3; color: #8a5b00; }
.pill.bad  { background: #fdebec; color: #a11b1a; }
.charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
       gap: 18px; }
.charts img { width: 100%; border-radius: 8px; border: 1px solid #ecebe7; }
.empty { color: #6c6a66; font-size: 13px; font-style: italic; }
.footnote { font-size: 12px; color: #6c6a66; line-height: 1.55; margin-top: 12px; }
.footer { text-align: center; margin-top: 30px; color: #6c6a66; font-size: 12px; }
"""


def _img_b64(path: Path) -> Optional[str]:
    try:
        if not path.exists():
            return None
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"
    except OSError:
        return None


def _esc(v: Any) -> str:
    return html_mod.escape(str(v) if v is not None else "—")


def _num(v: Any, nd: int = 1) -> str:
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "—"


def _pct(v: Any) -> str:
    return _num(v) + "%"


def _card(label: str, value: str, sub: str = "") -> str:
    return f"""<div class="card"><div class="card-label">{label}</div>
    <div class="card-value">{value}</div>{f'<div class="card-sub">{sub}</div>' if sub else ''}</div>"""


def _embed(charts_dir: Path, name: str) -> str:
    data = _img_b64(charts_dir / name)
    return f'<img src="{data}" alt="{_esc(name)}">' if data else ""


def render_evaluation_report(result, charts_dir: Path, out_html: Path,
                             dataset_root: Optional[str] = None) -> Path:
    """Render the evaluation to a self-contained HTML report."""
    charts_dir = Path(charts_dir)
    dataset_root = dataset_root or result.dataset_root
    labels = result.label_names or []
    lc = len(labels) or 1

    # ── KPI cards ───────────────────────────────────────────────────────────
    cards = "".join([
        _card("Top-1 Accuracy", _pct(result.top1_accuracy * 100)),
        _card("Top-3 Accuracy", _pct(result.top3_accuracy * 100)),
        _card("Macro F1", _num(result.macro_f1)),
        _card("Weighted F1", _num(result.weighted_f1)),
        _card("ROC AUC", _num(result.roc_macro_auc)),
        _card("PR AUC", _num(result.pr_macro_auc)),
        _card("ECE", _num(result.calibration_ece)),
        _card("Macro Precision", _num(result.macro_precision)),
        _card("Macro Recall", _num(result.macro_recall)),
    ])

    # ── Per-class table ─────────────────────────────────────────────────────
    pc_rows = "".join(
        f"""<tr>
          <td><strong>{_esc(m["label"])}</strong></td>
          <td class="num">{m["support"]}</td>
          <td class="num">{_num(m["precision"])}</td>
          <td class="num">{_num(m["recall"])}</td>
          <td class="num">{_num(m["f1"])}</td>
        </tr>"""
        for m in result.per_class)

    # ── Confusion table (normalised) ────────────────────────────────────────
    if result.confusion_norm is not None:
        cm_header = "".join(f"<th>{_esc(l)}</th>" for l in labels)
        cm_rows = ""
        for i, row_name in enumerate(labels):
            cells = ""
            for j in range(lc):
                val = float(result.confusion_norm[i, j]) if i < result.confusion_norm.shape[0] and j < result.confusion_norm.shape[1] else 0
                bg = f"rgba(42,120,214,{min(val, 1.0):.2f})" if val > 0 else ""
                cells += f'<td class="num" style="background:{bg}">{val:.2f}</td>'
            cm_rows += f"<tr><td><b>{_esc(row_name)}</b></td>{cells}</tr>"
        cm_table = f"""<div style="overflow-x:auto">
          <table><thead><tr><th>True \ Pred</th>{cm_header}</tr></thead>
          <tbody>{cm_rows}</tbody></table></div>"""
    else:
        cm_table = '<span class="empty">No confusion matrix available.</span>'

    # ── CV table ────────────────────────────────────────────────────────────
    cv_section = ""
    if result.cv_folds:
        cv_rows = "".join(
            f"""<tr>
              <td>{f["fold"] + 1}</td>
              <td class="num">{f["train_size"]}</td>
              <td class="num">{f["test_size"]}</td>
              <td class="num">{_pct(f["top1"] * 100)}</td>
              <td class="num">{_pct(f["top3"] * 100)}</td>
              <td class="num">{_num(f["macro_f1"])}</td>
              <td class="num">{_num(f["weighted_f1"])}</td>
            </tr>"""
            for f in result.cv_folds)
        cv_section = f"""
        <section>
          <h2>Cross-Validation ({len(result.cv_folds)}-fold)</h2>
          <p class="footnote">Each fold trains a fresh model on K−1 partitions and evaluates
          on the held-out partition. Top-1: <b>{_pct(result.cv_mean_top1 * 100)}</b>
          ±{_pct(result.cv_std_top1 * 100)} &nbsp; Macro F1: <b>{_num(result.cv_mean_f1)}</b>
          ±{_num(result.cv_std_f1)} &nbsp; Weighted F1: <b>{_num(result.cv_mean_f1)}</b>
          ±{_num(result.cv_std_f1)}</p>
          <div style="overflow-x:auto">
          <table>
            <thead><tr><th>Fold</th><th class="num">Train</th><th class="num">Test</th>
              <th class="num">Top-1</th><th class="num">Top-3</th>
              <th class="num">Macro F1</th><th class="num">Weighted F1</th>
            </tr></thead>
            <tbody>{cv_rows}</tbody>
          </table>
          </div>
          {_embed(charts_dir, "cv_folds.png")}
        </section>"""

    # ── Speaker section ─────────────────────────────────────────────────────
    speaker_section = ""
    if result.speaker_top1:
        spk_rows = ""
        for spk_id in sorted(result.speaker_top1):
            held = result.speaker_top1.get(spk_id, 0)
            loso = result.speaker_loso.get(spk_id, 0) if result.speaker_loso else 0
            badge = ("good" if held >= 0.8 else "warn" if held >= 0.6 else "bad")
            spk_rows += f"""<tr>
              <td>Speaker {spk_id}</td>
              <td class="num">{_pct(held * 100)}
                <span class="pill {badge}">{badge}</span></td>
              <td class="num">{_pct(loso * 100)}</td>
            </tr>"""
        speaker_section = f"""
        <section>
          <h2>Speaker Analysis</h2>
          <p class="footnote">Held-out: accuracy on the default test set, broken down by
          estimated speaker. LOSO: leave-one-speaker-out (train on all other speakers).
          Mean held-out: <b>{_pct(result.speaker_mean_top1 * 100)}</b> &nbsp;
          Mean LOSO: <b>{_pct(result.speaker_mean_loso * 100)}</b></p>
          <table>
            <thead><tr><th>Speaker</th><th class="num">Held-out Acc</th>
              <th class="num">LOSO Acc</th></tr></thead>
            <tbody>{spk_rows}</tbody>
          </table>
          {_embed(charts_dir, "speaker_accuracy.png")}
        </section>"""

    # ── FP / FN analysis ────────────────────────────────────────────────────
    def _pair_table(pairs, title):
        if not pairs:
            return f'<p class="empty">{title}: no error pairs found.</p>'
        rows = "".join(
            f"""<tr><td>{_esc(p["true_label"])}</td><td>{_esc(p["pred_label"])}</td>
            <td class="num">{p["count"]}</td></tr>"""
            for p in pairs[:12])
        return f"""
        <table>
          <thead><tr><th>True Label</th><th>Predicted As</th><th class="num">Count</th></tr></thead>
          <tbody>{rows}</tbody>
        </table>"""

    fp_fn_section = f"""
      <section>
        <h2>Error Analysis</h2>
        <div class="charts">
          <div>
            <h3>False Positives</h3>
            {_pair_table(result.fp_pairs, "False Positives")}
            {_embed(charts_dir, "fp_analysis.png")}
          </div>
          <div>
            <h3>False Negatives</h3>
            {_pair_table(result.fn_pairs, "False Negatives")}
            {_embed(charts_dir, "fn_analysis.png")}
          </div>
        </div>
      </section>"""

    # ── Misclassified gallery ───────────────────────────────────────────────
    gallery = ""
    if result.misclassified:
        items = result.misclassified[:20]
        cells = ""
        for item in items:
            img_data = _img_b64(Path(item["file"])) if os.path.exists(item["file"]) else ""
            cells += f"""<div style="text-align:center;padding:6px">
              <img src="{img_data}" style="width:80px;height:80px;border-radius:6px;border:1px solid #ecebe7" alt="">
              <div style="font-size:11px;margin-top:4px;color:#52514e">
                T:<b>{_esc(item["true"])}</b> → P:<b style="color:#a11b1a">{_esc(item["predicted"])}</b>
                <br><span style="color:#6c6a66">{item["confidence"]:.0%}</span>
              </div>
            </div>"""
        gallery = f"""
        <section>
          <h2>Misclassified Samples Gallery</h2>
          <div style="display:flex;flex-wrap:wrap;gap:8px;justify-content:start">{cells}</div>
        </section>"""

    # ── Assemble ────────────────────────────────────────────────────────────
    hero = f"""
    <header class="hero">
      <div>
        <h1>📊 Model Evaluation Report</h1>
        <div class="sub">{_esc(dataset_root)} · model {_esc(os.path.basename(str(result.model_path)))}
          · generated {_esc(result.timestamp)}</div>
      </div>
    </header>"""

    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Evaluation Report — Top-1 {_pct(result.top1_accuracy * 100)} · F1 {_num(result.macro_f1)}</title>
<style>{_CSS}</style></head>
<body><div class="wrap">
{hero}
<div class="cards">{cards}</div>

<section>
  <h2>Confusion Matrix (row-normalised)</h2>
  {cm_table}
  {_embed(charts_dir, "confusion.png")}
</section>

<section>
  <h2>Per-Class Metrics</h2>
  <table>
    <thead><tr><th>Label</th><th class="num">Support</th>
      <th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th>
    </tr></thead>
    <tbody>{pc_rows}</tbody>
  </table>
  {_embed(charts_dir, "per_class.png")}
</section>

<section>
  <h2>ROC &amp; PR Curves</h2>
  <div class="charts">
    <div>{_embed(charts_dir, "roc.png")}</div>
    <div>{_embed(charts_dir, "pr.png")}</div>
  </div>
</section>

<section>
  <h2>Calibration</h2>
  <p class="footnote">The reliability diagram shows predicted confidence vs observed
  accuracy. A well-calibrated model follows the diagonal. Expected Calibration Error
  (ECE): <b>{_num(result.calibration_ece)}</b>.</p>
  {_embed(charts_dir, "calibration.png")}
</section>

{cv_section}
{speaker_section}
{fp_fn_section}
{gallery}

<section>
  <h2>Methodology</h2>
  <dl class="footnote">
    <dt>Held-out evaluation</dt>
    <dd>Model was evaluated on the default stratified test split of the dataset.
      Accuracy computed as exact-match (top-1) and top-3 correct-in-set.</dd>
    <dt>Cross-validation</dt>
    <dd>Each fold trains a fresh model (same architecture, random init) on K−1
      partitions and evaluates on the held-out fold, giving an unbiased
      performance estimate with variance.</dd>
    <dt>Speaker analysis</dt>
    <dd>Speakers are estimated via perceptual-hash clustering of per-session
      representative mouth crops; not identity-verified. Held-out accuracy
      measures how the production model performs per speaker. LOSO measures
      generalisation to unseen speakers (train on all others).</dd>
    <dt>ROC / PR</dt>
    <dd>One-vs-rest curves per class. Macro AUC is the unweighted mean over all classes.</dd>
    <dt>Calibration</dt>
    <dd>Predictions are binned by confidence; the fraction correct in each bin is
      plotted. ECE = mean |fraction correct − mean confidence| weighted by bin count.</dd>
  </dl>
</section>

<div class="footer">LipNet AI · Model Evaluation Report</div>
</div></body></html>"""

    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")
    log.info("Evaluation report written: %s", out_html)
    return out_html
