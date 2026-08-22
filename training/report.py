"""Training report generation in HTML and PDF formats.

Produces a professional research-grade report containing:
- Dataset statistics.
- Model architecture summary.
- Training history (accuracy, loss, F1 curves embedded as base64 PNGs).
- Confusion matrix heatmap.
- Classification report (precision, recall, F1, support).
- Per-label metrics.
- Training configuration summary.
"""

from __future__ import annotations

import base64
import logging
import os
import shutil
import subprocess
import tempfile

import tensorflow as tf
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from training.utils import log

# ---------------------------------------------------------------------------
# Base64 encoding helper
# ---------------------------------------------------------------------------

def _img_to_base64(path: Path) -> str:
    """Read an image file and return its base64-encoded data URI."""
    data = path.read_bytes()
    ext = path.suffix.lower().lstrip(".")
    mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "svg": "image/svg+xml"}
    return f"data:{mime.get(ext, 'image/png')};base64,{base64.b64encode(data).decode()}"


# ---------------------------------------------------------------------------
# HTML template
# ---------------------------------------------------------------------------

_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LipNet-AI Training Report</title>
<style>
  @page { margin: 20mm 15mm; }
  * { box-sizing: border-box; }
  body {
    font-family: 'Segoe UI', -apple-system, Helvetica, Arial, sans-serif;
    color: #1a1a2e;
    line-height: 1.5;
    max-width: 1100px;
    margin: 0 auto;
    padding: 20px;
    background: #f5f6fa;
  }
  .report-header {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    color: white;
    padding: 40px;
    border-radius: 12px;
    margin-bottom: 24px;
    text-align: center;
  }
  .report-header h1 { margin: 0 0 8px; font-size: 28px; }
  .report-header p { margin: 4px 0; opacity: 0.85; font-size: 14px; }
  .section {
    background: white;
    border-radius: 10px;
    padding: 24px 28px;
    margin-bottom: 20px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    page-break-inside: avoid;
  }
  .section h2 {
    margin: 0 0 16px;
    padding-bottom: 8px;
    border-bottom: 2px solid #e0e0e0;
    font-size: 20px;
    color: #0f3460;
  }
  .section h3 { font-size: 16px; color: #16213e; margin: 16px 0 8px; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  .grid-3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 16px; }
  .metric-card {
    background: #f8f9fc;
    border-radius: 8px;
    padding: 14px 16px;
    text-align: center;
  }
  .metric-card .value { font-size: 28px; font-weight: 700; color: #0f3460; }
  .metric-card .label { font-size: 12px; color: #666; margin-top: 4px; text-transform: uppercase; }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    margin: 12px 0;
  }
  th {
    background: #0f3460;
    color: white;
    padding: 10px 12px;
    text-align: left;
    font-weight: 600;
  }
  td { padding: 8px 12px; border-bottom: 1px solid #e8e8e8; }
  tr:nth-child(even) { background: #f8f9fc; }
  img.chart {
    max-width: 100%;
    height: auto;
    border-radius: 6px;
    margin: 8px 0;
    border: 1px solid #e8e8e8;
  }
  .flex-row { display: flex; flex-wrap: wrap; gap: 12px; }
  .flex-row img { flex: 1; min-width: 300px; }
  .insight {
    background: #e8f4fd;
    border-left: 4px solid #0f3460;
    padding: 12px 16px;
    border-radius: 4px;
    margin: 12px 0;
    font-size: 13px;
  }
  .warning {
    background: #fff3e0;
    border-left: 4px solid #f57c00;
    padding: 12px 16px;
    border-radius: 4px;
    margin: 12px 0;
    font-size: 13px;
  }
  .footer {
    text-align: center;
    color: #999;
    font-size: 12px;
    padding: 20px;
  }
  @media print {
    body { background: white; padding: 0; }
    .report-header { border-radius: 0; }
    .section { box-shadow: none; border: 1px solid #ddd; }
  }
</style>
</head>
<body>

<div class="report-header">
  <h1>🧠 LipNet 3D Training Report</h1>
  <p>Generated: {generated_at}</p>
  <p>Training duration: {training_duration}</p>
</div>

<!-- 1. Dataset Summary -->
<div class="section">
  <h2>📊 Dataset Summary</h2>
  <div class="grid-3">
    <div class="metric-card">
      <div class="value">{total_samples}</div>
      <div class="label">Total Samples</div>
    </div>
    <div class="metric-card">
      <div class="value">{total_speakers}</div>
      <div class="label">Speakers</div>
    </div>
    <div class="metric-card">
      <div class="value">{avg_samples_per_speaker}</div>
      <div class="label">Avg Samples / Speaker</div>
    </div>
  </div>

  <h3>Speaker Distribution</h3>
  <table>
    <tr><th>Speaker</th><th>Samples</th></tr>
    {speaker_distribution_rows}
  </table>
  {imbalance_warning}
</div>

<!-- 2. Training Configuration -->
<div class="section">
  <h2>⚙️ Training Configuration</h2>
  <table>
    <tr><th>Parameter</th><th>Value</th></tr>
    {config_rows}
  </table>
</div>

<!-- 3. Model Architecture -->
<div class="section">
  <h2>🏗️ Model Architecture</h2>
  <pre style="background:#f4f4f4;padding:12px;border-radius:6px;font-size:12px;overflow-x:auto;">
{model_summary_text}
  </pre>
  <div class="grid-3">
    <div class="metric-card">
      <div class="value">{total_params:,}</div>
      <div class="label">Total Parameters</div>
    </div>
    <div class="metric-card">
      <div class="value">{trainable_params:,}</div>
      <div class="label">Trainable</div>
    </div>
    <div class="metric-card">
      <div class="value">{non_trainable_params:,}</div>
      <div class="label">Non-Trainable</div>
    </div>
  </div>
</div>

<!-- 4. Training Results -->
<div class="section">
  <h2>📈 Training Results</h2>
  <div class="grid-3">
    <div class="metric-card">
      <div class="value">{best_val_loss:.4f}</div>
      <div class="label">Best Validation Loss</div>
    </div>
    <div class="metric-card">
      <div class="value">{cer:.4f}</div>
      <div class="label">Character Error Rate</div>
    </div>
    <div class="metric-card">
      <div class="value">{best_epoch}</div>
      <div class="label">Best Epoch</div>
    </div>
  </div>
  <div class="grid-3">
    <div class="metric-card">
      <div class="value">{wer:.4f}</div>
      <div class="label">Word Error Rate</div>
    </div>
    <div class="metric-card">
      <div class="value">{word_accuracy:.2%}</div>
      <div class="label">Word Accuracy</div>
    </div>
    <div class="metric-card">
      <div class="value">{sample_count}</div>
      <div class="label">Test Samples</div>
    </div>
  </div>
  <div class="insight">Training completed in {total_epochs} epochs. Best model at epoch {best_epoch}.</div>

  <h3>Training Curves</h3>
  <img class="chart" src="{overview_curve}" alt="Training Overview" />
  <div class="flex-row">
    <img class="chart" src="{loss_curve}" alt="Loss Curve" />
    <img class="chart" src="{cer_curve}" alt="CER Curve" />
  </div>
  <img class="chart" src="{lr_curve}" alt="Learning Rate Curve" />
</div>

<!-- 5. Confusion Matrix -->
<div class="section">
  <h2>🔢 Character Confusion Matrix</h2>
  <img class="chart" src="{confusion_matrix}" alt="Confusion Matrix" />
</div>

<!-- 6. Feature Maps -->
<div class="section">
  <h2>🧠 Feature Maps</h2>
  <img class="chart" src="{feature_maps_b64}" alt="Conv3D Feature Maps" />
  <img class="chart" src="{sample_video_b64}" alt="Sample Video Frames" />
</div>

<!-- 7. Saved Files -->
<div class="section">
  <h2>💾 Saved Files</h2>
  <table>
    <tr><th>File</th><th>Path</th></tr>
    {saved_files_rows}
  </table>
</div>

<div class="footer">
  Generated by LipNet-AI Training Pipeline v2.0.0
</div>

</body>
</html>
"""


# ---------------------------------------------------------------------------
# Report generator
# ---------------------------------------------------------------------------

class TrainingReport:
    """Generates comprehensive HTML and PDF training reports."""

    def __init__(
        self,
        config: Any,  # Config
        report_dir: Path,
    ) -> None:
        self.config = config
        self.report_dir = report_dir
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self._data: Dict[str, Any] = {}

    def add_data(self, key: str, value: Any) -> None:
        self._data[key] = value

    def _render_table_row(self, cells: List[str], tag: str = "td") -> str:
        inner = "".join(f"<{tag}>{c}</{tag}>" for c in cells)
        return f"<tr>{inner}</tr>"

    def generate(self) -> Path:
        """Generate the HTML report and write it to disk.

        Returns
        -------
        Path
            Path to the generated HTML file.
        """
        data = self._data
        cfg = self.config

        # --- Dataset summary ---
        report = data.get("dataset_report")
        if report:
            # Speaker distribution rows
            dist_rows = ""
            for speaker, count in sorted(report.speaker_distribution.items()):
                dist_rows += self._render_table_row([
                    speaker,
                    str(count),
                    str(count),
                ])

            imbalance_warning = ""
            if report.total_speakers > 1:
                imbalance_ratio = max(report.speaker_distribution.values()) / max(
                    min(report.speaker_distribution.values()), 1
                )
                if imbalance_ratio > 2.0:
                    imbalance_warning = (
                        '<div class="warning">'
                        f'⚠️ Speaker imbalance detected: largest speaker has {imbalance_ratio:.1f}× '
                        f'more samples than the smallest.</div>'
                    )
        else:
            dist_rows = "<tr><td colspan='2'>No data</td></tr>"
            imbalance_warning = ""

        # --- Config rows ---
        config_rows = ""
        config_items = [
            ("Epochs", str(cfg.training.epochs)),
            ("Batch Size", str(cfg.training.batch_size)),
            ("Initial Learning Rate", str(cfg.training.initial_learning_rate)),
            ("Min Learning Rate", str(cfg.training.min_learning_rate)),
            ("Warmup Epochs", str(cfg.training.warmup_epochs)),
            ("Optimiser", "Adam"),
            ("Loss Function", "Sparse Categorical Crossentropy"),
            ("Mixed Precision", cfg.training.mixed_precision),
            ("Gradient Clipping", str(cfg.training.gradient_clip_norm)),
            ("Early Stopping Patience", str(cfg.training.early_stopping_patience)),
            ("Image Size", str(cfg.image.target_size)),
            ("Class Weights", str(cfg.training.use_class_weights)),
        ]
        for param, value in config_items:
            config_rows += self._render_table_row([param, value])

        # --- Model summary ---
        model = data.get("model")
        if model:
            string_list: List[str] = []
            model.summary(print_fn=lambda s: string_list.append(s))
            model_summary_text = "\n".join(string_list)
            total_params = int(model.count_params())
            trainable = int(sum(tf.size(w).numpy() for w in model.trainable_weights))
            non_trainable = total_params - trainable
        else:
            model_summary_text = "N/A"
            total_params = trainable = non_trainable = 0

        # --- Training metrics ---
        history = data.get("history", {})
        best_epoch = data.get("best_epoch", 1)
        best_val_loss = data.get("best_val_loss", 0.0)
        total_epochs = len(history.get("loss", []))

        # --- Test report (CTC metrics) ---
        test_report = data.get("test_report")
        cer = test_report.get("cer", 0.0) if test_report else 0.0
        wer = test_report.get("wer", 0.0) if test_report else 0.0
        word_accuracy = test_report.get("word_accuracy", 0.0) if test_report else 0.0
        sample_count = test_report.get("sample_count", 0) if test_report else 0
        per_sample = test_report.get("per_sample", []) if test_report else []

        # --- Graph images (base64) ---
        plots_dir = self.config.paths.plots
        loss_curve = _img_to_base64(plots_dir / "loss_curve.png") if (plots_dir / "loss_curve.png").exists() else ""
        lr_curve = _img_to_base64(plots_dir / "lr_curve.png") if (plots_dir / "lr_curve.png").exists() else ""
        cer_curve = _img_to_base64(plots_dir / "cer_curve.png") if (plots_dir / "cer_curve.png").exists() else ""
        confusion_matrix_path = plots_dir / "confusion_matrix.png"
        confusion_matrix = _img_to_base64(confusion_matrix_path) if confusion_matrix_path.exists() else ""
        overview_path = plots_dir / "training_overview.png"
        overview_curve = _img_to_base64(overview_path) if overview_path.exists() else ""
        feature_maps_path = plots_dir / "feature_maps_conv3d.png"
        feature_maps_b64 = _img_to_base64(feature_maps_path) if feature_maps_path.exists() else ""
        sample_video_path = plots_dir / "sample_video_frames.png"
        sample_video_b64 = _img_to_base64(sample_video_path) if sample_video_path.exists() else ""

        # --- Saved files ---
        saved_files: List[Tuple[str, str]] = [
            ("Best Model", str(cfg.paths.best_model_path)),
            ("Last Model", str(cfg.paths.last_model_path)),
            ("Vocabulary", str(cfg.paths.labels_path)),
            ("Training History", str(cfg.paths.history_path)),
            ("Test Report", str(self.report_dir / "classification_report.json")),
            ("Per-Sample Results", str(self.report_dir / "per_sample_results.json")),
        ]
        saved_rows = "".join(
            self._render_table_row([name, path])
            for name, path in saved_files
        )

        # --- Training duration ---
        training_duration = data.get("training_duration", "N/A")

        # --- Render ---
        html = _HTML_TEMPLATE.format(
            generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            training_duration=training_duration,
            total_samples=report.total_samples if report else 0,
            num_classes=cfg.num_classes,
            total_speakers=report.total_speakers if report else 0,
            avg_samples_per_speaker=f"{report.avg_samples_per_speaker:.1f}" if report else "0",
            speaker_distribution_rows=dist_rows,
            imbalance_warning=imbalance_warning,
            config_rows=config_rows,
            model_summary_text=model_summary_text,
            total_params=total_params,
            trainable_params=trainable,
            non_trainable_params=non_trainable,
            cer=cer,
            wer=wer,
            word_accuracy=word_accuracy,
            sample_count=sample_count,
            best_epoch=best_epoch,
            best_val_loss=best_val_loss,
            total_epochs=total_epochs,
            loss_curve=loss_curve,
            cer_curve=cer_curve,
            lr_curve=lr_curve,
            overview_curve=overview_curve,
            confusion_matrix=confusion_matrix,
            feature_maps_b64=feature_maps_b64,
            sample_video_b64=sample_video_b64,
            saved_files_rows=saved_rows,
        )

        html_path = self.report_dir / "training_report.html"
        html_path.write_text(html, encoding="utf-8")
        log.info("HTML report generated: %s", html_path)
        return html_path

    def export_pdf(self, html_path: Optional[Path] = None) -> Optional[Path]:
        """Export the HTML report to PDF.

        Requires ``weasyprint`` or ``wkhtmltopdf`` to be installed.

        Parameters
        ----------
        html_path : Path, optional
            Path to the HTML file.  If ``None``, generates it first.

        Returns
        -------
        Optional[Path]
            Path to the generated PDF, or ``None`` if conversion failed.
        """
        if html_path is None:
            html_path = self.generate()

        pdf_path = self.report_dir / "training_report.pdf"

        # Try weasyprint first
        try:
            import weasyprint
            weasyprint.HTML(filename=str(html_path)).write_pdf(str(pdf_path))
            log.info("PDF report generated: %s", pdf_path)
            return pdf_path
        except ImportError:
            pass

        # Fallback to wkhtmltopdf
        try:
            subprocess.run(
                ["wkhtmltopdf", str(html_path), str(pdf_path)],
                capture_output=True, check=True, timeout=60,
            )
            log.info("PDF report generated (wkhtmltopdf): %s", pdf_path)
            return pdf_path
        except (subprocess.SubprocessError, FileNotFoundError):
            log.warning(
                "PDF export requires weasyprint or wkhtmltopdf. "
                "Install one: pip install weasyprint"
            )
            return None


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def generate_training_report(
    config: Any,
    trainer_output: Dict[str, Any],
    output_dir: Optional[Path] = None,
) -> Tuple[Path, Optional[Path]]:
    """Generate both HTML and PDF training reports.

    Parameters
    ----------
    config : Config
        Training configuration.
    trainer_output : Dict
        Dictionary containing all training results (history, metrics, etc.)
    output_dir : Path, optional
        Output directory.  Defaults to ``config.paths.reports``.

    Returns
    -------
    Tuple[Path, Optional[Path]]
        ``(html_path, pdf_path_or_none)``.
    """
    out = output_dir or config.paths.reports
    report = TrainingReport(config, out)

    for key, value in trainer_output.items():
        report.add_data(key, value)

    html_path = report.generate()
    pdf_path = report.export_pdf(html_path)
    return html_path, pdf_path
