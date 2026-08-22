"""Persistent prediction log — every prediction + running average confidence.

Writes each prediction the app produces to ``logs/predictions.jsonl`` (one JSON
object per line) so the user can see, after the fact, *what the model actually
predicted and how confident it was* — the whole point of "save prediction and
avg confidence from now on, so I can tell what's going wrong."

Key behaviours
--------------
- :func:`append_prediction_log` is the single choke point.  It appends one
  record, recomputes the running average confidence across the whole file and
  stores it on the new record, so a reader that only wants the last line already
  has the cumulative average.
- Records survive restarts (unlike the in-memory Streamlit history).
- Writes are guarded by a lock and trimmed at a large cap so the file can never
  grow without bound on a long-running webcam session.
- All functions are best-effort: they never raise, so prediction performance is
  never degraded by logging.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREDICTION_LOG_PATH = PROJECT_ROOT / "logs" / "predictions.jsonl"

# Safety cap: keep the most recent N records so the file cannot grow forever.
_MAX_RECORDS = 10000

_write_lock = threading.Lock()


def _read_all() -> List[dict]:
    """Return every parsed record currently in the log (oldest first)."""
    records: List[dict] = []
    try:
        if PREDICTION_LOG_PATH.exists():
            with PREDICTION_LOG_PATH.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    except OSError:
        pass
    return records


def load_prediction_log() -> List[dict]:
    """Return every record in the log (oldest first)."""
    with _write_lock:
        return _read_all()


def _running_avg_conf(records: List[dict]) -> Optional[float]:
    confs = [float(r["confidence"]) for r in records
             if r.get("confidence") is not None]
    return (sum(confs) / len(confs)) if confs else None


def append_prediction_log(record: Dict) -> None:
    """Append one prediction record to the disk log with a running avg_conf.

    ``record`` follows the app's history schema (prediction, confidence, wer,
    …).  A full ISO timestamp and the cumulative average confidence are added
    before writing.
    """
    try:
        with _write_lock:
            records = _read_all()
            avg_conf = _running_avg_conf(records)
            entry: Dict = {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "time": record.get("time") or datetime.now().strftime("%H:%M:%S"),
                "prediction": record.get("prediction", ""),
                "confidence": record.get("confidence"),
                "avg_conf": round(avg_conf, 4) if avg_conf is not None else None,
                "wer": record.get("wer"),
                "inference_time_ms": record.get("inference_time_ms"),
                "quality_score": record.get("quality_score"),
                "latency_ms": record.get("latency_ms"),
                "fps": record.get("fps"),
                "state": record.get("state"),
            }
            records.append(entry)
            if len(records) > _MAX_RECORDS:
                records = records[-_MAX_RECORDS:]
            PREDICTION_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with PREDICTION_LOG_PATH.open("w", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(json.dumps(rec) + "\n")
    except OSError:
        pass


def prediction_log_summary() -> Dict:
    """Return ``{total, avg_conf, last}`` over the whole persisted log."""
    with _write_lock:
        records = _read_all()
        avg_conf = _running_avg_conf(records)
        return {
            "total": len(records),
            "avg_conf": round(avg_conf, 4) if avg_conf is not None else None,
            "last": records[-1] if records else None,
        }


def clear_prediction_log() -> None:
    """Empty the persisted prediction log."""
    try:
        with _write_lock:
            PREDICTION_LOG_PATH.unlink(missing_ok=True)
    except OSError:
        pass


__all__ = [
    "PREDICTION_LOG_PATH",
    "append_prediction_log",
    "load_prediction_log",
    "prediction_log_summary",
    "clear_prediction_log",
]
