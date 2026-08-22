"""Production-grade dataset generation and training pipeline.

Pure-backend modules (no Streamlit imports) that orchestrate the existing
quality-gate and training machinery into a review-driven workflow:

- ``speech_segments``    visual speaking-segment detection (mouth motion)
- ``video_ingest``       batch video -> speech-gated, quality-gated candidates
- ``autobuild``          automatic builder: videos/URLs -> scored, labeled crops
- ``video_verify``       structural verification (readable/fps/resolution/
                        frames/codec/duration/face present) + human-readable stops
- ``sources``            input resolution + YouTube download (yt-dlp)
- ``audio_vad``          audio speech/silence mask (PyAV, zero extra deps)
- ``face_tracking``      largest face, pose, occlusion, speaker-id tracklets
- ``scoring``            score-based quality model (blur/brightness/pose/speech/
                        mouth-size/occlusion/motion/face + Overall 0-100)
- ``ranking``            top-K frame selection + dedup + reject reasons
- ``quality``            legacy extended gates (kept for the manual flow)
- ``transcript``         SRT/VTT + optional Whisper word timeline, label lookup
- ``ingest_report``      per-run final report (metrics, top-10, diagram,
                        architecture notes; console + HTML)
- ``review``             stage / approve / reject / commit review queue
- ``dataset_versioning`` dataset version snapshots + ledger
- ``split``              reproducible session-aware train/val/test split
- ``stats``              dataset statistics (dup %, avg mouth size, ...)
- ``train``              incremental training orchestrator
- ``train_report``       self-contained HTML training report
- ``cli``                ``python -m pipeline <subcommand> ...`` entry point

The ``app/`` and ``training/`` helpers are imported from their original
locations so the rest of the project (Streamlit, inference, trainer) is
unchanged and shares the same module instances.
"""

import os
import sys
from pathlib import Path

# Reduce TensorFlow import noise before anything imports it.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Project layout: pipeline/ sits next to app/ and training/.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = PROJECT_ROOT / "app"

# ``app/`` is imported flat (module-level ``logging_setup``, ``dataset_validator``,
# ``mouth_detection``, ...) and ``training/`` as a package.  Both roots must be on
# sys.path for the existing modules' own imports to resolve.  Importing them flat
# (``from mouth_detection import ...``) keeps the same module instances the Streamlit
# app uses, so state like the landmarker cache is shared rather than duplicated.
for _p in (str(PROJECT_ROOT), str(APP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

__version__ = "1.0.0"
