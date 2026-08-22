"""Review queue: stage -> approve/reject -> commit.

Candidate mouth crops produced by ``pipeline.video_ingest`` are staged into
``dataset/_pending/<session_id>/`` (lossless PNG crops + a ``samples.json``
manifest with full quality metadata).  A human (or a headless CLI with
``--auto-approve``) then approves or rejects each crop and ``commit()`` writes
the approved crops into ``dataset/<label>/``, registers them in the quality
validator's hash indexes, appends to the per-sample manifest
(``dataset/saved_samples.json``) and creates a dataset version snapshot.

Quality-gate failures are **auto-rejected at ingestion time** and written to
``dataset/rejected/<reason>/`` during staging — they never reach the review
screen unless ``include_rejected=True`` was requested.

Near-duplicates *within one ingestion session* (e.g. the same crop appearing
in two videos) are flagged ``verdict="reject"`` at staging so the reviewer
sees them, but the verdict can still be overridden.
"""

from __future__ import annotations

import json
import threading
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from dataset_validator import (
    MAX_HAMMING_DISTANCE,
    REASON_DUPLICATE,
    DatasetValidator,
    ValidationReport,
    compute_phash,
)
from training.utils import log

from pipeline.dataset_versioning import DatasetVersioning
from pipeline.video_ingest import Candidate, ProcessResult

PENDING_DIRNAME = "_pending"
REJECTED_DIRNAME = "rejected"
USER_REJECTED_REASON = "user_rejected"
SESSION_DUP_REASON = "duplicate_in_session"
MANIFEST_FILENAME = "saved_samples.json"
CROP_EXT = ".png"


def _clean_label(label: str) -> str:
    return "".join(ch for ch in label.lower().strip() if ch.isalnum() or ch in "_-")


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class StageResult:
    """Outcome of staging a processing result for review."""

    session_id: str
    staged: int
    auto_rejected: int
    summary: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CommitResult:
    """Outcome of committing a review session to the dataset."""

    session_id: str
    approved: int
    review_rejected: int
    saved_files: List[str] = field(default_factory=list)
    version_id: str = ""
    notes: str = ""


class ReviewQueue:
    """Manage staged review sessions under ``dataset/_pending/``."""

    _lock = threading.Lock()

    def __init__(
        self,
        dataset_root: Path,
        validator: Optional[DatasetValidator] = None,
        versioning: Optional[DatasetVersioning] = None,
    ) -> None:
        self.root = Path(dataset_root)
        self.pending_root = self.root / PENDING_DIRNAME
        self.pending_root.mkdir(parents=True, exist_ok=True)
        self.validator = validator or DatasetValidator(self.root)
        self.versioning = versioning or DatasetVersioning(self.root)
        self._reject_seq = 0

    # ------------------------------------------------------------------
    # Staging
    # ------------------------------------------------------------------

    def stage(
        self,
        result: ProcessResult,
        *,
        session_id: Optional[str] = None,
        auto_approve: bool = False,
        notes: str = "",
    ) -> StageResult:
        """Write candidates to a pending session; returns the session id.

        Auto-rejected samples (quality-gate failures) are written to
        ``dataset/rejected/<reason>/`` with a metadata sidecar and appended to
        the persistent rejection log.  When ``auto_approve`` is True the
        session is committed immediately.
        """
        if not result.candidates:
            raise ValueError("No candidates to stage. Nothing to review.")

        # The streaming builder (pipeline.builder) stages crops into its own
        # session dir and records it in result.summary — reuse it so the
        # crop_file references resolve, instead of minting a new session.
        sid = session_id or result.summary.get("session_id") or f"session_{_now_ts()}"
        session_dir = self.pending_root / sid
        crops_dir = session_dir / "crops"
        crops_dir.mkdir(parents=True, exist_ok=True)

        # ── Persist auto-rejected (gate failures) to the rejected folder ──
        # The streaming builder (pipeline.builder) already writes rejected
        # crops + sidecars to dataset/rejected/ as it streams; stage() only
        # re-persists them for the non-streaming path.
        rejection_log: List[Dict[str, Any]] = []
        rejected_summary: Counter = Counter()
        rejects_persisted = bool(result.summary.get("rejects_persisted"))
        for rej in result.rejected:
            rejected_summary[rej.reason] += 1
            if rejects_persisted or rej.crop is None:
                continue
            out_path = self._write_rejected(rej.crop, rej.label, rej.reason,
                                            rej.detail, rej.metrics)
            rejection_log.append({
                "file": str(out_path.relative_to(self.root)),
                "label": rej.label,
                "reason": rej.reason,
                "detail": rej.detail[:200],
                "source_video": rej.source_video,
                "source_frame": rej.frame_index,
                "saved_at": datetime.now().isoformat(timespec="seconds"),
            })
        if rejection_log:
            self.validator.save_rejection_log(rejection_log)

        # ── Write candidate crops + session manifest ──
        samples: List[Dict[str, Any]] = []
        session_hashes: List[tuple[str, int]] = []  # (phash, sample_index)
        for i, cand in enumerate(result.candidates):
            if cand.crop is not None:
                # Non-streaming path: write the crop from memory.
                crop = cand.crop
                crop_file = f"crops/{i:06d}{CROP_EXT}"
                cv2.imwrite(str(crops_dir / f"{i:06d}{CROP_EXT}"), crop)
            else:
                # Streaming path: pipeline.builder already wrote the crop to
                # the session dir; reuse its name and read it back for hashing.
                crop_file = cand.crop_file or f"crops/{i:06d}{CROP_EXT}"
                crop = self.read_crop(sid, crop_file)
            phash = compute_phash(crop if crop.ndim == 2
                                  else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
            # Flag near-duplicates of an earlier *accepted-in-session* crop.
            dup_idx = _nearest_hash(session_hashes, phash, MAX_HAMMING_DISTANCE)
            verdict = "reject" if dup_idx is not None else "accept"
            if verdict == "accept":
                session_hashes.append((phash, i))

            metrics = dict(cand.metrics)
            metrics.pop("_sha256", None)  # keep the manifest free of internal keys
            samples.append({
                "index": i,
                "crop_file": crop_file,
                "label": cand.label,
                "quality_pass": cand.quality_pass,
                "source_video": cand.source_video,
                "frame_index": cand.frame_index,
                "mouth_size": list(cand.mouth_size),
                "used_fallback": cand.used_fallback,
                "brightness": round(float(metrics.get("brightness", 0.0)), 2),
                "blur": round(float(metrics.get("blur", 0.0)), 2),
                "metrics": metrics,
                "activity": round(float(cand.activity), 4),
                "timestamp_s": round(float(cand.timestamp_s), 4),
                "pose_yaw": round(float(cand.pose_yaw), 2),
                "pose_roll": round(float(cand.pose_roll), 2),
                "quality_score": round(float(cand.quality_score), 2),
                "quality_components": dict(cand.quality_components),
                "face_confidence": round(float(getattr(cand, "face_confidence", 0.0)), 2),
                "speech_score": round(float(getattr(cand, "speech_score", 0.0)), 2),
                "speaker_id": int(cand.speaker_id),
                "session_id": cand.session_id,
                "recording_session": cand.recording_session,
                "label_source": cand.label_source,
                "reasons": list(cand.reasons),
                "phash": phash,
                "near_duplicate_of": dup_idx,
                "verdict": verdict,
            })

        meta = {
            "session_id": sid,
            "label": result.candidates[0].label if result.candidates else "",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "notes": notes,
            "source_videos": sorted({s["source_video"] for s in samples}),
            "auto_rejected_summary": dict(rejected_summary),
            "total_staged": len(samples),
        }
        (session_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        (session_dir / "samples.json").write_text(
            json.dumps(samples, indent=2), encoding="utf-8")

        log.info("Staged %d candidate(s) for review in session %s "
                 "(auto-rejected %d).", len(samples), sid, len(result.rejected))

        stage_result = StageResult(
            session_id=sid,
            staged=len(samples),
            auto_rejected=len(result.rejected),
            summary=meta,
        )
        if auto_approve:
            self.commit(sid)
        return stage_result

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def list_sessions(self) -> List[Dict[str, Any]]:
        """Return metadata for every pending session, newest first."""
        sessions: List[Dict[str, Any]] = []
        if not self.pending_root.exists():
            return sessions
        for d in sorted(self.pending_root.iterdir()):
            if not d.is_dir():
                continue
            meta_path = d / "meta.json"
            if not meta_path.exists():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            meta.setdefault("session_id", d.name)
            sessions.append(meta)
        return sorted(sessions, key=lambda m: m.get("created_at", ""), reverse=True)

    def load(self, session_id: str) -> Dict[str, Any]:
        """Return the full session dict (meta + samples)."""
        session_dir = self._session_dir(session_id)
        meta = json.loads((session_dir / "meta.json").read_text(encoding="utf-8"))
        samples = json.loads((session_dir / "samples.json").read_text(encoding="utf-8"))
        meta["samples"] = samples
        return meta

    def read_crop(self, session_id: str, crop_file: str) -> np.ndarray:
        """Read a staged crop image back from disk."""
        path = self._session_dir(session_id) / crop_file
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise OSError(f"Could not read staged crop: {path}")
        return img

    def update_verdicts(self, session_id: str, verdicts: Dict[int, str]) -> None:
        """Set per-sample verdicts (``accept`` / ``reject``) and persist."""
        session_dir = self._session_dir(session_id)
        samples_path = session_dir / "samples.json"
        samples = json.loads(samples_path.read_text(encoding="utf-8"))
        by_index = {int(s["index"]): s for s in samples}
        for idx, verdict in verdicts.items():
            verdict = (verdict or "").strip().lower()
            if verdict not in ("accept", "reject"):
                continue
            if int(idx) in by_index:
                by_index[int(idx)]["verdict"] = verdict
        samples.sort(key=lambda s: int(s["index"]))
        samples_path.write_text(json.dumps(samples, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Commit / discard
    # ------------------------------------------------------------------

    def commit(self, session_id: str) -> CommitResult:
        """Write approved samples to the dataset and clean up the session.

        - Approved crops -> ``dataset/<label>/word_<ts>_frame_NN.jpg`` (naming
          preserves the split's session grouping so all frames from one commit
          stay in the same train/val/test partition).
        - Review-rejected crops -> ``dataset/rejected/user_rejected/``.
        - A dataset version snapshot is created for the change.
        """
        with self._lock:
            session = self.load(session_id)
            session_dir = self._session_dir(session_id)
            session_label = _clean_label(session.get("label") or "")
            if not session_label:
                raise ValueError("Session has no label; cannot commit.")

            recording_id = f"word_{_now_ts()}"
            saved_files: List[str] = []
            approved = 0
            review_rejected = 0
            label_counts: Counter = Counter()

            for sample in session["samples"]:
                idx = int(sample["index"])
                crop = self.read_crop(session_id, sample["crop_file"])
                if sample.get("verdict", "accept") == "reject":
                    reason = SESSION_DUP_REASON if sample.get("near_duplicate_of") is not None \
                        else USER_REJECTED_REASON
                    self._write_rejected(
                        crop, sample.get("label", session_label), reason,
                        f"Reviewer rejected sample {idx}",
                        sample.get("metrics", {}),
                    )
                    review_rejected += 1
                    continue

                # Transcript-driven sessions can mix labels; each sample is
                # written to its own dataset/<label>/ folder.
                sample_label = _clean_label(sample.get("label") or session_label) or "unknown"
                target = self.root / sample_label
                target.mkdir(parents=True, exist_ok=True)
                seq = label_counts[sample_label] + 1
                label_counts[sample_label] = seq
                filename = target / f"{recording_id}_frame_{seq:02d}.jpg"
                if not cv2.imwrite(str(filename), crop):
                    raise OSError(f"Could not write approved crop: {filename}")
                rel = str(filename.relative_to(self.root))

                # Register in the quality validator's hash indexes with the
                # real path so future duplicate detection works.
                report = ValidationReport(accepted=True,
                                          metrics=dict(sample.get("metrics", {})))
                self.validator.register_accepted(crop, rel, report)

                saved_files.append(rel)
                approved += 1

            if approved:
                self._append_manifest(session_label, saved_files, recording_id, session)
                self.validator.save_index()

            # Remove the pending session directory.
            import shutil
            shutil.rmtree(session_dir, ignore_errors=True)

            # Snapshot the new dataset state.
            version = self.versioning.create_version(
                reason="review_commit",
                notes=f"{sorted(label_counts)}: approved {approved}, rejected {review_rejected}",
            )

            log.info("Committed session %s: %d approved, %d rejected (version %s).",
                     session_id, approved, review_rejected, version["version_id"])
            return CommitResult(
                session_id=session_id,
                approved=approved,
                review_rejected=review_rejected,
                saved_files=saved_files,
                version_id=version["version_id"],
                notes=version["notes"],
            )

    def discard(self, session_id: str) -> None:
        """Delete a pending session without committing anything."""
        session_dir = self._session_dir(session_id)
        import shutil
        shutil.rmtree(session_dir, ignore_errors=True)
        log.info("Discarded review session %s.", session_id)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _session_dir(self, session_id: str) -> Path:
        d = self.pending_root / session_id
        if not d.is_dir():
            raise FileNotFoundError(f"No pending review session: {session_id}")
        return d

    def _write_rejected(
        self,
        crop: np.ndarray,
        label: str,
        reason: str,
        detail: str,
        metrics: Dict[str, Any],
    ) -> Path:
        """Write a rejected crop + sidecar; returns the written path."""
        reason_dir = self.root / REJECTED_DIRNAME / reason
        reason_dir.mkdir(parents=True, exist_ok=True)
        self._reject_seq += 1
        out_name = f"{_clean_label(label) or 'unknown'}_{_now_ts()}_{self._reject_seq:04d}.jpg"
        out_path = reason_dir / out_name
        cv2.imwrite(str(out_path), crop)
        sidecar = out_path.with_suffix(".json")
        sidecar.write_text(json.dumps({
            "label": label,
            "reason": reason,
            "detail": detail,
            "metrics": {k: (round(float(v), 4) if isinstance(v, (int, float)) else v)
                        for k, v in metrics.items()},
            "saved_at": datetime.now().isoformat(timespec="seconds"),
        }, indent=2), encoding="utf-8")
        return out_path

    def _append_manifest(
        self,
        label: str,
        saved_files: List[str],
        recording_id: str,
        session: Dict[str, Any],
    ) -> None:
        """Append committed samples to ``dataset/saved_samples.json``."""
        manifest_path = self.root / MANIFEST_FILENAME
        records: List[Dict[str, Any]] = []
        if manifest_path.exists():
            try:
                records = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                records = []

        # Map staged sample index -> source metadata, in frame order.
        samples = sorted(session.get("samples", []), key=lambda s: int(s["index"]))
        approved = [s for s in samples if s.get("verdict", "accept") != "reject"]
        saved_at = datetime.now().isoformat(timespec="seconds")
        for i, sample in enumerate(approved, start=1):
            records.append({
                "label": _clean_label(sample.get("label") or label) or "unknown",
                "file": saved_files[i - 1],
                "recording_id": recording_id,
                "frame": str(i),
                "saved_at": saved_at,
                "source_video": sample.get("source_video", ""),
                "source_frame": int(sample.get("frame_index", -1)),
                "mouth_size": sample.get("mouth_size", []),
                "brightness": sample.get("brightness", 0.0),
                "blur": sample.get("blur", 0.0),
                "quality_score": round(float(_quality_score(sample)), 2),
                "timestamp_s": round(float(sample.get("timestamp_s", 0.0)), 4),
                "pose_yaw": round(float(sample.get("pose_yaw", 0.0)), 2),
                "pose_roll": round(float(sample.get("pose_roll", 0.0)), 2),
                "speaker_id": int(sample.get("speaker_id", -1)),
                "session_id": sample.get("session_id", ""),
                "recording_session": sample.get("recording_session", ""),
                "label_source": sample.get("label_source", "manual"),
            })
        manifest_path.write_text(json.dumps(records, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _nearest_hash(
    hashes: List[tuple[str, int]],
    phash: str,
    max_distance: int,
) -> Optional[int]:
    """Return the index of the nearest stored hash within ``max_distance``."""
    from dataset_validator import _hamming_distance_hex
    best_idx: Optional[int] = None
    best_dist = max_distance + 1
    for stored_hash, sample_idx in hashes:
        d = _hamming_distance_hex(phash, stored_hash)
        if d < best_dist:
            best_dist = d
            best_idx = sample_idx
    return best_idx if best_dist <= max_distance else None


def _quality_score(sample: Dict[str, Any]) -> float:
    """Simple 0-100 composite from stored brightness/blur for display."""
    brightness = float(sample.get("brightness", 0.0))
    blur = float(sample.get("blur", 0.0))
    b_score = min(100.0, brightness)
    bl_score = min(100.0, blur * 0.6)
    return 0.5 * b_score + 0.5 * bl_score


__all__ = [
    "CommitResult",
    "ReviewQueue",
    "StageResult",
    "PENDING_DIRNAME",
    "USER_REJECTED_REASON",
]
