"""Self-contained HTML training report for the mouth-label classifier.

Renders a professional, shareable report from the artifacts produced by
``pipeline.train.run_incremental_training``:

- run metadata + dataset version reference
- dataset summary cards (samples, classes, balance, duplicate %, avg mouth size)
- train / val / test split counts
- training curves and confusion-matrix heatmap (embedded as base64 PNGs)
- per-class precision / recall / F1 / accuracy / support table + macro averages
- recent training-history ledger

Output: ``reports/training_report_<run_id>.html`` and a rolling
``reports/latest_training_report.html``.  No external assets are referenced.
"""

from __future__ import annotations

import base64
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from training.utils import load_json, log


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _img_b64(path: Path) -> Optional[str]:
    """Return a base64 data-URI for an image (or None if missing)."""
    try:
        if not path.exists():
            return None
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"
    except OSError:
        return None


def _safe(records: Any) -> List[Dict[str, Any]]:
    return records if isinstance(records, list) else []


def _fmt_pct(value: Any) -> str:
    try:
        return f"{float(value):.2f}%"
    except (TypeError, ValueError):
        return "—"


def _card(label: str, value: str, sub: str = "") -> str:
    return f"""
    <div class="card">
      <div class="card-label">{label}</div>
      <div class="card-value">{value}</div>
      <div class="card-sub">{sub}</div>
    </div>"""


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def generate_training_report(
    *,
    reports_dir: Path,
    plots_dir: Path,
    models_dir: Path,
    label_names: List[str],
    stats: Optional[Dict[str, Any]] = None,
    split_counts: Optional[Dict[str, Dict[str, int]]] = None,
    run: Optional[Dict[str, Any]] = None,
) -> Path:
    """Build and persist the HTML training report; returns its path."""
    reports_dir = Path(reports_dir)
    plots_dir = Path(plots_dir)
    models_dir = Path(models_dir)
    run = run or {}
    stats = stats or {}
    split_counts = split_counts or {}

    per_label = load_json(models_dir / "per_label_metrics.json")
    per_label = _safe(per_label)
    class_report = load_json(reports_dir / "classification_report.json")
    if not isinstance(class_report, dict):
        class_report = {}
    per_class = class_report.get("per_class", {})
    macro = class_report.get("macro_avg", {})

    # Per-class table rows (prefer classification-report F1, fall back to the
    # per-label metrics the UI already stores).
    rows = []
    for name in label_names:
        cr = per_class.get(name, {})
        pl = next((r for r in per_label if r.get("Label") == name), {})
        support = cr.get("support", pl.get("Validation samples", 0))
        rows.append(f"""
        <tr>
          <td class="lbl"><b>{name}</b></td>
          <td>{support}</td>
          <td>{_fmt_pct(cr.get('precision', pl.get('Precision', 0)))}</td>
          <td>{_fmt_pct(cr.get('recall', pl.get('Recall', 0)))}</td>
          <td>{_fmt_pct(cr.get('f1_score', pl.get('F1 Score', 0)))}</td>
          <td>{_fmt_pct(pl.get('Validation accuracy (%)', 0))}</td>
        </tr>""")

    # Metric cards.
    cards = [
        _card("Total samples", str(stats.get("total_samples", "—"))),
        _card("Classes", str(stats.get("total_classes", len(label_names)))),
        _card("Balance ratio", f"{stats.get('balance_ratio', 0):.3f}" if isinstance(stats.get("balance_ratio"), float) else "—",
              "min/max class size"),
        _card("Duplicate %", f"{stats.get('duplicate_percent', 0):.1f}%"),
        _card("Avg mouth size", _avg_size(stats), "source pixels"),
        _card("Test accuracy", _fmt_pct(run.get("test_accuracy", 0))),
        _card("Macro F1", _fmt_pct(macro.get("f1_score", 0))),
        _card("Val accuracy", _fmt_pct(run.get("val_accuracy", 0))),
        _card("Val Macro F1", _fmt_pct(run.get("val_macro_f1", 0))),
    ]

    # Training-quality configuration (requirement 15 auditability).
    cfg = run.get("config") or {}
    tq_cards = []
    if cfg:
        tq_cards.append(_card("Augmentation", cfg.get("augment", "—")))
        tq_cards.append(_card("Label smoothing", f"{cfg.get('label_smoothing', 0):g}"))
        tq_cards.append(_card("Class balance", "on" if cfg.get("class_balance") else "off"))
        tq_cards.append(_card("Class weights", "on" if cfg.get("class_weights") else "off"))
        tq_cards.append(_card("MixUp", f"{cfg.get('mixup_alpha', 0):g}" if cfg.get("mixup_alpha") else "off"))
        tq_cards.append(_card("CutMix", f"{cfg.get('cutmix_alpha', 0):g}" if cfg.get("cutmix_alpha") else "off"))
        tq_cards.append(_card("Focal γ", f"{cfg.get('focal_gamma', 0):g}" if cfg.get("focal_gamma") else "off"))
        tq_cards.append(_card("EMA", "on" if cfg.get("ema") else "off"))
        tq_cards.append(_card("SWA", "on" if cfg.get("swa") else "off"))
        tq_cards.append(_card("Hard mining", "on" if cfg.get("hard_mining") else "off"))
        tq_cards.append(_card("Cosine LR", "on" if cfg.get("cosine") else "off"))
        tq_cards.append(_card("Checkpoint", "macro F1" if cfg.get("use_macro_f1", True) else "accuracy"))

    # Split table.
    split_rows = []
    for split_name in ("train", "val", "test"):
        counts = split_counts.get(split_name, {})
        n = sum(counts.values()) if counts else run.get(f"{split_name}_samples", 0)
        top = ", ".join(f"{k} ({v})" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])[:5]) or "—"
        split_rows.append(
            f"<tr><td class='lbl'><b>{split_name.title()}</b></td><td>{n}</td><td>{top}</td></tr>"
        )

    # Training history ledger (most recent 8 runs).
    history = load_json(models_dir / "training_history.json")
    history = history if isinstance(history, list) else []
    history_rows = []
    for h in history[-8:][::-1]:
        history_rows.append(
            f"<tr><td>{h.get('run_id', '')}</td>"
            f"<td>{h.get('dataset_version_id', '')}</td>"
            f"<td>{h.get('created_at', '')[:19]}</td>"
            f"<td>{_fmt_pct(h.get('test_accuracy', 0))}</td>"
            f"<td>{_fmt_pct(h.get('macro_f1', 0))}</td>"
            f"<td>{'transfer' if h.get('class_transfer') else 'resume'}</td></tr>"
        )

    overview = _img_b64(plots_dir / "training_overview.png")
    confusion = _img_b64(plots_dir / "confusion_matrix.png")
    per_label_img = _img_b64(plots_dir / "per_label_metrics.png")

    overview_html = (f"<img src='{overview}' alt='training curves'/>" if overview
                     else "<p class='muted'>No training overview available.</p>")
    confusion_html = (f"<img src='{confusion}' alt='confusion matrix'/>" if confusion
                      else "<p class='muted'>No confusion matrix available.</p>")
    per_label_html = (f"<img src='{per_label_img}' alt='per-label metrics'/>" if per_label_img
                      else "")

    html = _TEMPLATE.format(
        title=f"Training Report — {run.get('run_id', 'untitled')}",
        generated=datetime.now().isoformat(timespec="seconds"),
        run_id=run.get("run_id", "—"),
        dataset_version=run.get("dataset_version_id", "—"),
        mode=run.get("mode", "custom"),
        created=run.get("created_at", "—")[:19],
        total_epochs=run.get("total_epochs", 0),
        initial_epoch=run.get("initial_epoch", 0),
        epochs_run=run.get("epochs_run", 0),
        batch_size=run.get("batch_size", "—"),
        class_transfer="Yes (class transfer)" if run.get("class_transfer") else "No (resume)",
        test_acc=_fmt_pct(run.get("test_accuracy", 0)),
        val_acc=_fmt_pct(run.get("val_accuracy", 0)),
        macro_f1=_fmt_pct(macro.get("f1_score", 0)),
        cards="".join(cards),
        tq_cards="".join(tq_cards),
        split_rows="".join(split_rows),
        class_rows="".join(rows) if rows else
        "<tr><td colspan='6' class='muted'>No per-class metrics recorded.</td></tr>",
        history_rows="".join(history_rows) if history_rows else
        "<tr><td colspan='6' class='muted'>No prior runs recorded.</td></tr>",
        overview_html=overview_html,
        confusion_html=confusion_html,
        per_label_html=per_label_html,
    )

    out = reports_dir / f"training_report_{run.get('run_id', 'latest')}.html"
    out.write_text(html, encoding="utf-8")
    latest = reports_dir / "latest_training_report.html"
    latest.write_text(html, encoding="utf-8")
    log.info("Training report written: %s (and latest_training_report.html)", out)
    return out


def _avg_size(stats: Dict[str, Any]) -> str:
    size = stats.get("avg_mouth_size_px")
    if isinstance(size, dict) and size.get("width"):
        return f"{size['width']:.0f}×{size['height']:.0f}px"
    return "—"


# ---------------------------------------------------------------------------
# Template
# ---------------------------------------------------------------------------

_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    font-family: 'Segoe UI', -apple-system, Helvetica, Arial, sans-serif;
    background: #0b1220; color: #e6edf7; margin: 0; padding: 28px; line-height: 1.5;
  }}
  h1 {{ font-size: 22px; margin: 0 0 4px; }}
  h2 {{ font-size: 16px; margin: 34px 0 10px; color: #8ab4ff; border-bottom: 1px solid #1e2a44; padding-bottom: 6px; }}
  .sub {{ color: #7f8db0; font-size: 13px; margin-bottom: 20px; }}
  .meta {{ background: #111b30; border: 1px solid #1e2a44; border-radius: 10px; padding: 14px 18px; font-size: 13px; }}
  .meta table {{ border-collapse: collapse; width: 100%; }}
  .meta td {{ padding: 3px 12px 3px 0; color: #aab7d6; }}
  .meta td:first-child {{ color: #7f8db0; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 12px; margin: 14px 0; }}
  .card {{ background: #111b30; border: 1px solid #1e2a44; border-radius: 10px; padding: 14px; }}
  .card-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: .05em; color: #7f8db0; }}
  .card-value {{ font-size: 20px; font-weight: 600; margin-top: 4px; color: #8ab4ff; }}
  .card-sub {{ font-size: 11px; color: #5c6a8c; margin-top: 2px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #1e2a44; text-align: left; }}
  th {{ color: #8ab4ff; font-weight: 600; }}
  td.lbl {{ color: #ffd479; }}
  .muted {{ color: #5c6a8c; }}
  img {{ max-width: 100%; border-radius: 8px; border: 1px solid #1e2a44; margin: 6px 0; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  @media (max-width: 800px) {{ .grid2 {{ grid-template-columns: 1fr; }} }}
  .footer {{ margin-top: 30px; color: #5c6a8c; font-size: 12px; }}
</style>
</head>
<body>
  <h1>📊 {title}</h1>
  <div class="sub">Generated {generated} · self-contained report · no external assets</div>

  <div class="meta">
    <table>
      <tr><td>Run ID</td><td>{run_id}</td><td>Dataset version</td><td>{dataset_version}</td></tr>
      <tr><td>Created</td><td>{created}</td><td>Mode</td><td>{mode}</td></tr>
      <tr><td>Total epochs</td><td>{total_epochs} ({initial_epoch} prior + {epochs_run} new)</td>
          <td>Batch size</td><td>{batch_size}</td></tr>
      <tr><td>Class transfer</td><td>{class_transfer}</td>
          <td>Test / Val accuracy</td><td>{test_acc} / {val_acc}</td></tr>
    </table>
  </div>

  <h2>Dataset summary</h2>
  <div class="cards">{cards}</div>

  <h2>Training configuration</h2>
  <div class="cards">{tq_cards}</div>

  <h2>Train / Validation / Test split</h2>
  <table>
    <tr><th>Split</th><th>Samples</th><th>Largest classes</th></tr>
    {split_rows}
  </table>

  <h2>Training curves</h2>
  {overview_html}

  <h2>Confusion matrix (test set)</h2>
  {confusion_html}
  {per_label_html}

  <h2>Per-class metrics</h2>
  <table>
    <tr><th>Class</th><th>Support</th><th>Precision</th><th>Recall</th><th>F1</th><th>Accuracy</th></tr>
    {class_rows}
  </table>
  <p class="muted">Macro average → precision: —, recall: —, F1: {macro_f1}</p>

  <h2>Training history (recent runs)</h2>
  <table>
    <tr><th>Run</th><th>Dataset version</th><th>When</th><th>Test acc</th><th>Macro F1</th><th>Mode</th></tr>
    {history_rows}
  </table>

  <div class="footer">LipNet-AI · Production Dataset &amp; Training Pipeline</div>
</body>
</html>
"""


__all__ = ["generate_training_report"]
