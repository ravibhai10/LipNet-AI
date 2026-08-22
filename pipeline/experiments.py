"""Experiment management — every training run is saved and comparable.

Each run gets its own directory under ``reports/experiments/``:

    reports/experiments/<name>__<run_id>/
        config.json                  # TrainingConfig
        metrics.json                 # test/val metrics + macro F1
        history.json                 # full keras history
        classification_report.json
        confusion_matrix.npy
        augmentation_preview.png
        training_report.html
        summary.json                 # dataset version, model path, timings

``index.json`` is an append-only registry mapping experiment -> run_id -> key
metrics, used by ``python -m pipeline experiments``.  ``run_comparison`` runs
two legs of the same config (augmentation off vs on) and writes
``comparison.json`` + a small HTML table so requirement 14 ("compare training
with and without augmentation") is a first-class output.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from training.utils import log

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "reports" / "experiments"


def _now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _run_id() -> str:
    return f"run_{_now_stamp()}"


class ExperimentRun:
    """A single experiment directory."""

    def __init__(self, root: Path, name: str, run_id: str, created_at: str) -> None:
        self.root = root
        self.name = name
        self.run_id = run_id
        self.created_at = created_at
        self.dir = root / f"{name}__{run_id}"
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, *parts: str) -> Path:
        return self.dir.joinpath(*parts)

    def write_json(self, filename: str, data: Any) -> Path:
        out = self.path(filename)
        out.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        return out

    def write_npy(self, filename: str, arr: Any) -> Path:
        import numpy as np
        out = self.path(filename)
        np.save(out, np.asarray(arr))
        return out

    def write_binary(self, filename: str, data: bytes) -> Path:
        out = self.path(filename)
        out.write_bytes(data)
        return out


class ExperimentManager:
    """Registry of experiment runs under a root directory."""

    def __init__(self, root: Path = DEFAULT_ROOT) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._index_path = self.root / "index.json"

    # -- run lifecycle ------------------------------------------------------

    def new_run(self, name: str) -> ExperimentRun:
        return ExperimentRun(self.root, name or "default", _run_id(), _now_stamp())

    def register(
        self,
        run: ExperimentRun,
        metrics: Dict[str, Any],
        config: Optional[Dict[str, Any]] = None,
        dataset_version: Optional[str] = None,
        experiment_kind: str = "single",
    ) -> None:
        """Append a run record to ``index.json``."""
        record = {
            "name": run.name,
            "run_id": run.run_id,
            "created_at": run.created_at,
            "kind": experiment_kind,
            "dataset_version": dataset_version,
            "config": config or {},
            "metrics": metrics,
        }
        index = self.list_runs()
        index.append(record)
        self._index_path.write_text(json.dumps(index, indent=2, default=str),
                                    encoding="utf-8")
        log.info("Experiment recorded: %s (%s)", run.name, run.run_id)

    # -- introspection ------------------------------------------------------

    def list_runs(self) -> List[Dict[str, Any]]:
        if not self._index_path.exists():
            return []
        try:
            return json.loads(self._index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []

    def list_run_dirs(self) -> List[Path]:
        return sorted(
            (p for p in self.root.iterdir() if p.is_dir()),
            key=lambda p: p.name,
            reverse=True,
        )

    # -- comparison (requirement 14) ----------------------------------------

    def write_comparison(
        self,
        name: str,
        base: Dict[str, Any],
        variant: Dict[str, Any],
        out_dir: Optional[Path] = None,
    ) -> Path:
        """Compare two legs of the same training and persist ``comparison.json``
        plus a small HTML table.

        ``base`` / ``variant`` each carry ``{"label", "config", "metrics"}``.
        """
        out_dir = Path(out_dir) if out_dir else self.root / f"comparison__{name}"
        out_dir.mkdir(parents=True, exist_ok=True)
        comparison = {
            "name": name,
            "created_at": _now_stamp(),
            "base": base,
            "variant": variant,
            "summary": {
                "macro_f1": {
                    "base": base.get("metrics", {}).get("macro_f1"),
                    "variant": variant.get("metrics", {}).get("macro_f1"),
                },
                "test_accuracy": {
                    "base": base.get("metrics", {}).get("test_accuracy"),
                    "variant": variant.get("metrics", {}).get("test_accuracy"),
                },
                "val_macro_f1": {
                    "base": base.get("metrics", {}).get("val_macro_f1"),
                    "variant": variant.get("metrics", {}).get("val_macro_f1"),
                },
            },
        }
        (out_dir / "comparison.json").write_text(
            json.dumps(comparison, indent=2, default=str), encoding="utf-8")
        (out_dir / "comparison.html").write_text(
            _comparison_html(comparison), encoding="utf-8")
        log.info("Augmentation comparison written: %s", out_dir / "comparison.html")
        return out_dir / "comparison.html"


def _comparison_html(comparison: Dict[str, Any]) -> str:
    rows = []
    metrics = ["macro_f1", "test_accuracy", "val_macro_f1"]
    for m in metrics:
        b = comparison["summary"].get(m, {}).get("base")
        v = comparison["summary"].get(m, {}).get("variant")
        delta = ""
        if isinstance(b, (int, float)) and isinstance(v, (int, float)):
            d = v - b
            # (Python 3.10 cannot parse nested same-type quotes inside an
            # f-string expression, so build the colour/sign first.)
            colour = "#2e7d32" if d >= 0 else "#c62828"
            sign = "+" if d >= 0 else ""
            delta = f"<span style='color:{colour}'>{sign}{d:.4f}</span>"
        rows.append(
            f"<tr><td>{m}</td><td>{'%.4f' % b if b is not None else '—'}</td>"
            f"<td>{'%.4f' % v if v is not None else '—'}</td><td>{delta}</td></tr>")
    base_cfg = comparison["base"].get("config", {})
    variant_cfg = comparison["variant"].get("config", {})
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Comparison</title>
<style>
 body{{font-family:system-ui,sans-serif;margin:24px;color:#222}}
 table{{border-collapse:collapse;margin-top:12px}}
 td,th{{border:1px solid #ddd;padding:6px 12px;text-align:left}}
 th{{background:#f5f5f5}}
 h2{{margin-bottom:4px}}
</style></head><body>
<h2>Augmentation comparison — {comparison['name']}</h2>
<p>Created {comparison['created_at']}</p>
<p><b>Base</b> (augment=none): {base_cfg.get('augment', 'none')} ·
 <b>Variant</b>: {variant_cfg.get('augment', 'strong')} (label_smoothing=
 {variant_cfg.get('label_smoothing')}, class_balance={variant_cfg.get('class_balance')})</p>
<table><tr><th>Metric</th><th>Base</th><th>Variant</th><th>&Delta;</th></tr>
{''.join(rows)}</table>
</body></html>"""


__all__ = ["ExperimentManager", "ExperimentRun"]
