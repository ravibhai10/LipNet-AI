"""Streaming, threaded automatic dataset builder (v2).

This is the redesigned ingestion pipeline.  It replaces the v1 flow whose
**hard reject gates** dropped almost every frame of real-world videos
("build finished but produced no candidates"), whose speech gate silently
discarded videos it failed to understand, and whose UI busy-loop froze the
page.

The v2 pipeline:

::

    Verify video  (readable / fps / resolution / frames / codec / duration /
                   face present) — hard stop with a human-readable error
        |
    Read metadata  (PyAV probe -> VideoInfo)
        |
    Reader thread
        decode frame-by-frame (never buffers the video), face detect + track,
        mouth crop -> bounded frame queue
        |  queue (bounded)
    Processor
        causal speech gate (audio OR visual) + speech-score
        score every frame 0-100 (blur/brightness/pose/speech/mouth_size/
        occlusion/motion/face confidence + Overall)
        rank top-K per speaking segment (bounded heaps) + pHash dedup
        |  accepted crops handed to
    Writer thread
        async disk write of crops + rejected samples + sidecars

Key design decisions
--------------------
- **Score-only selection.**  No single check can reject a frame.  Every frame
  with a face gets an Overall score; the top-K by score are kept and the rest
  are *rejected* with a human-readable reason (their weakest component) plus
  the full score breakdown.  A video therefore always produces its best
  frames instead of being zeroed by one weak signal.
- **Verification stops on structure, not on taste.**  Unreadable files, no
  FPS, tiny resolution, zero frames, no codec, no face at all → stop
  immediately with a clear message.  "No speech detected" is only a *warning*
  (``VideoInfo.warnings``) and triggers a fallback that scores every frame, so
  a speech-detection miss can never nuke a video.
- **Speech-gate fallback.**  If no speaking segment has been found after 60%
  of the video, the builder auto-switches to scoring every frame.  Combined
  with score-only selection this makes zero-candidate builds impossible as
  long as at least one face frame exists.
- **Bounded memory throughout.**  Only the current segment's top-K crops and
  a small rolling activity window are held; frames are released right after
  cropping; the frame queue and writer queue are bounded.
- **Progress stages** map to the UI checklist: verifying → reading frames →
  tracking face → finding speaking segments → scoring frames → selecting best
  frames → saving dataset → complete.
"""

from __future__ import annotations

import gc
import json
import queue as _queue
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from dataset_validator import DatasetValidator, compute_phash, _hamming_distance_hex
from training.utils import log

from pipeline import cache as _cache
from pipeline.audio_vad import AudioVAD
from pipeline.face_tracking import (
    FaceFrameResult,
    SpeakerTracker,
    crop_mouth_from_box,
    extract_face_frame,
)
from pipeline.ranking import ScoreRanker, weakest_component
from pipeline.samples import Candidate, RejectedSample
from pipeline.scoring import score_frame
from pipeline.sources import resolve_inputs
from pipeline.transcript import (
    Transcriber,
    label_for_time,
    load_transcript,
    word_timeline,
)
from pipeline.video_ingest import ProcessResult
from pipeline.video_verify import VideoInfo, VideoVerificationError, verify_video

_LABEL_UNKNOWN = "unknown"
_FRAME_QUEUE_MAX = 32          # items are tiny crops, not full frames
_WRITER_QUEUE_MAX = 32
_FALLBACK_AFTER_FRACTION = 0.6  # score every frame if no speech found by here


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class AutoBuildConfig:
    """Settings for one automatic-build run."""

    dataset_root: Path
    label: Optional[str] = None            # single-label fallback (no transcript)
    transcript: Optional[Path] = None      # SRT/VTT subtitle file
    transcribe: bool = False               # use Whisper if faster-whisper installed
    transcribe_language: Optional[str] = None
    stride: int = 1                        # keep every Nth frame (1 = all frames; temporal continuity is never broken)
    top_per_segment: int = 10              # keep best-N per (label, segment)
    max_per_video: Optional[int] = 120     # global cap of accepted per video
    quality_floor: float = 0.0             # safety floor (default off -> rank-only)
    speech_gate: bool = True               # use speaking segments to bound selection
    audio_vad: bool = True                 # use audio speech detection when available
    num_faces: int = 5                     # detect this many faces, keep the largest
    face_detect_every: int = 1             # run the landmarker every Nth frame (1=all)
    max_frames: int = 6000                 # safety cap per video
    include_rejected: bool = True          # carry gate failures out for staging
    dedup_distance: int = 3                # pHash Hamming distance for in-segment dedup
    verify: bool = True                    # structural verification before processing
    download_dir: Optional[Path] = None    # where YouTube clips are cached
    cache: bool = True                     # reuse previously processed videos
    max_queue_size: int = _FRAME_QUEUE_MAX  # bounded queue depth


# ---------------------------------------------------------------------------
# Progress + timing (thread-safe, UI-facing)
# ---------------------------------------------------------------------------

@dataclass
class BuildProgress:
    """Thread-safe snapshot of a running build, polled by the UI."""

    phase: str = "idle"                    # verifying/reading/speech/scoring/
                                           # ranking/writing/done/error/cancelled
    video_idx: int = 0
    total_videos: int = 0
    video_name: str = ""
    frame: int = 0
    total_frames: int = 0
    download_percent: float = 0.0
    verify_info: str = ""                  # verified metadata line for the current video
    candidates: int = 0
    rejected: int = 0
    segments: int = 0
    written: int = 0
    speakers: int = 0
    fallback: bool = False                 # True once speech-fallback kicked in
    timings: Dict[str, float] = field(default_factory=dict)
    fps: float = 0.0
    elapsed_s: float = 0.0
    error: Optional[str] = None
    done: bool = False
    cancelled: bool = False
    # Latest accepted crop, downscaled for a cheap live preview (may be None).
    preview: Optional[np.ndarray] = None
    _lock: Any = field(default_factory=threading.Lock, repr=False, compare=False)

    def update(self, **kw: Any) -> None:
        with self._lock:
            preview = kw.pop("preview", None)
            if preview is not None and preview.shape[0] > 46:
                preview = preview[::2, ::2]
            for k, v in kw.items():
                setattr(self, k, v)
            if preview is not None:
                self.preview = preview

    def snapshot(self) -> "BuildProgress":
        with self._lock:
            clone = BuildProgress(
                phase=self.phase, video_idx=self.video_idx,
                total_videos=self.total_videos, video_name=self.video_name,
                frame=self.frame, total_frames=self.total_frames,
                download_percent=self.download_percent,
                verify_info=self.verify_info,
                candidates=self.candidates, rejected=self.rejected,
                segments=self.segments, written=self.written,
                speakers=self.speakers, fallback=self.fallback,
                timings=dict(self.timings),
                fps=self.fps, elapsed_s=self.elapsed_s, error=self.error,
                done=self.done, cancelled=self.cancelled,
                preview=None if self.preview is None else self.preview.copy(),
            )
            return clone

    @property
    def fraction(self) -> float:
        with self._lock:
            if self.total_videos <= 0:
                return 0.0
            if self.phase in ("done", "error", "cancelled"):
                return 1.0
            per_video = 1.0 / self.total_videos
            if self.total_frames > 0:
                return (self.video_idx * per_video
                        + min(1.0, self.frame / max(self.total_frames, 1)) * per_video)
            return self.video_idx * per_video


class StageTimer:
    """Thread-safe per-stage wall-time accumulation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._acc: Dict[str, float] = {}
        self._t0 = time.perf_counter()

    def begin(self, name: str) -> float:
        return time.perf_counter()

    def end(self, name: str, t0: float) -> None:
        with self._lock:
            self._acc[name] = self._acc.get(name, 0.0) + (time.perf_counter() - t0)

    def report(self) -> Dict[str, float]:
        with self._lock:
            return {k: round(v, 3) for k, v in self._acc.items()}


# ---------------------------------------------------------------------------
# Async writer thread
# ---------------------------------------------------------------------------

class AsyncWriter(threading.Thread):
    """Background thread that writes crops / rejected crops to disk."""

    def __init__(self, maxsize: int = _WRITER_QUEUE_MAX) -> None:
        super().__init__(daemon=True)
        self._q: "_queue.Queue" = _queue.Queue(maxsize=maxsize)
        self.written = 0
        self._lock = threading.Lock()

    def write_crop(self, path: Path, crop: np.ndarray) -> None:
        self._q.put(("crop", path, crop))

    def write_reject(self, path: Path, crop: np.ndarray,
                     sidecar: Dict[str, Any]) -> None:
        self._q.put(("reject", path, crop, sidecar))

    def flush(self) -> None:
        """Block until every queued item is on disk."""
        self._q.join()

    def stop(self) -> None:
        self._q.put(("stop", None, None))
        self.join()

    def run(self) -> None:
        while True:
            item = self._q.get()
            try:
                kind = item[0]
                if kind == "stop":
                    break
                if kind == "crop":
                    _, path, crop = item
                    if crop is not None:
                        cv2.imwrite(str(path), crop)
                elif kind == "reject":
                    _, path, crop, sidecar = item
                    if crop is not None:
                        cv2.imwrite(str(path), crop)
                    try:
                        path.with_suffix(".json").write_text(
                            json.dumps(sidecar, indent=2), encoding="utf-8")
                    except OSError as exc:  # noqa: BLE001
                        log.warning("reject sidecar write failed: %s", exc)
                with self._lock:
                    self.written += 1
            except Exception as exc:  # noqa: BLE001
                log.warning("Async write failed for %s: %s", item[0], exc)
            finally:
                self._q.task_done()


# ---------------------------------------------------------------------------
# Causal speech gate (streaming visual VAD)
# ---------------------------------------------------------------------------

class _CausalSpeechGate:
    """Causal approximation of ``SpeechSegmentDetector`` using a trailing window.

    Activity = mean abs diff between consecutive mouth crops; smoothed with an
    EMA over a ~0.5 s window; thresholded against a trailing median + k*std
    baseline.  The decision for frame ``i`` only depends on frames ``<= i``, so
    the whole video never has to be buffered.  The current EMA and threshold
    are exposed so the scorer can turn them into a 0-100 *speech* component.
    """

    def __init__(self, fps: float) -> None:
        self.fps = max(1.0, float(fps))
        self.smooth_win = max(2, round(self.fps * 0.5))
        self.gap_frames = max(2, round(self.fps * 0.4))
        self.threshold_k = 1.5
        self.baseline_win = max(self.smooth_win, round(self.fps * 2.0))
        self.min_activity = 1.0
        self._ema: Optional[float] = None
        self._buf: deque = deque(maxlen=self.baseline_win)
        self.last_crop: Optional[np.ndarray] = None

    def feed(self, crop: Optional[np.ndarray]) -> float:
        """Return the smoothed activity after adding ``crop``."""
        if crop is None or crop.size == 0:
            self.last_crop = None
            self._ema = 0.0 if self._ema is None else self._ema * 0.5
            self._buf.append(self._ema)
            return float(self._ema)
        gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if gray.shape[1] != 140 or gray.shape[0] != 46:
            gray = cv2.resize(gray, (140, 46), interpolation=cv2.INTER_AREA)
        if self.last_crop is None or self.last_crop.shape != gray.shape:
            activity = 0.0
        else:
            activity = float(np.mean(np.abs(gray.astype(np.int16)
                                            - self.last_crop.astype(np.int16))))
        self.last_crop = gray
        alpha = 2.0 / (self.smooth_win + 1)
        self._ema = activity if self._ema is None else alpha * activity + (1 - alpha) * self._ema
        self._buf.append(self._ema)
        return float(self._ema)

    def _threshold(self) -> Optional[float]:
        if self._ema is None or len(self._buf) < self.smooth_win:
            return None
        arr = np.fromiter(self._buf, dtype=np.float32, count=len(self._buf))
        med = float(np.median(arr))
        std = float(np.std(arr))
        return max(self.min_activity, med + self.threshold_k * std)

    @property
    def ema(self) -> float:
        return 0.0 if self._ema is None else float(self._ema)

    @property
    def threshold(self) -> float:
        t = self._threshold()
        return t if t is not None else self.min_activity

    def decide(self) -> bool:
        t = self._threshold()
        return t is not None and self._ema is not None and self._ema > t


# ---------------------------------------------------------------------------
# Streaming engine
# ---------------------------------------------------------------------------

@dataclass
class _FrameItem:
    idx: int
    crop: Optional[np.ndarray]
    face: Optional[FaceFrameResult]
    cheap_reason: Optional[str]      # unused in v2 (score-only); kept for shape
    timestamp_s: float
    speaker_id: int
    frame_shape: Optional[Tuple[int, int]] = None


@dataclass
class _VideoContext:
    """Per-video mutable state shared between the processor and the runner."""

    video_name: str
    fps: float
    n_frames: int
    audio_mask: Optional[np.ndarray]
    label_fn: Callable[[float], Optional[str]]
    gate: "_CausalSpeechGate"
    ranker: ScoreRanker
    seg_id: int = 0
    in_run: bool = False
    silence_since: int = 0
    fallback: bool = False
    frames_processed: int = 0
    no_face_count: int = 0
    out_of_scope_count: int = 0
    prev_gray: Optional[np.ndarray] = None
    video_candidates: List[Candidate] = field(default_factory=list)


class StreamingAutoBuilder:
    """Per-process builder that streams videos through reader/proc/writer."""

    def __init__(
        self,
        config: AutoBuildConfig,
        *,
        progress: Optional[BuildProgress] = None,
        timer: Optional[StageTimer] = None,
        session_id: Optional[str] = None,
    ) -> None:
        self.config = config
        self.progress = progress or BuildProgress()
        self.timer = timer or StageTimer()
        self.session_id = session_id or f"auto_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        self.dataset_root = Path(config.dataset_root)
        self.validator = DatasetValidator(self.dataset_root)
        self.vad = AudioVAD()
        self.landmarker = _cache.get_landmarker(config.num_faces)
        self.writer: Optional[AsyncWriter] = None
        self._seq = 0
        self._candidates_so_far = 0
        self._total_no_face = 0
        self._total_out_of_scope = 0
        self._transcriber: Optional[Transcriber] = None
        self._shared_timeline: Optional[List[object]] = None
        self._label_mode = "manual"
        self._result = ProcessResult()
        self._current_video_name = ""
        self._total_frames = 0
        self._video_infos: List[VideoInfo] = []
        self._current_ctx: Optional[_VideoContext] = None

        self._session_dir = self.dataset_root / "_pending" / self.session_id
        self._crops_dir = self._session_dir / "crops"

    # ------------------------------------------------------------------
    # Setup / helpers
    # ------------------------------------------------------------------

    def _setup_labels(self, config: AutoBuildConfig) -> None:
        if config.transcript:
            self._shared_timeline = word_timeline(load_transcript(config.transcript))
            log.info("Loaded %d word(s) from transcript %s.",
                     len(self._shared_timeline), config.transcript)
        elif config.transcribe:
            self._transcriber = _cache.get_transcriber()
            if not self._transcriber.available:
                if config.label:
                    log.warning("faster-whisper not installed; falling back to --label=%s.",
                                config.label)
                else:
                    raise ValueError(
                        "faster-whisper is not installed and no --label was given. "
                        "Install it with `pip install faster-whisper` or pass --label."
                    )

    def _label_fn(self, video_timeline: Optional[List[object]]) -> Callable[[float], Optional[str]]:
        if video_timeline:
            self._label_mode = "transcript"
            return lambda t: label_for_time(video_timeline, t)
        self._label_mode = "manual"
        label = (self.config.label or _LABEL_UNKNOWN).strip()
        return lambda t: label

    @staticmethod
    def _run_mask(audio_mask: Optional[np.ndarray], fps: float,
                  n_frames: int) -> Optional[np.ndarray]:
        """Frames where fresh face detection must run (``face_detect_every>1``).

        Audio speech runs, each expanded by a ~0.5 s margin on both sides —
        or ``None`` (every frame) when there is no audio signal.  Frames
        outside the expanded runs reuse the last detected face box.
        """
        if audio_mask is None:
            return None
        margin = max(1, round(fps * 0.5))
        mask = np.zeros(n_frames, dtype=bool)
        i = 0
        while i < n_frames:
            if audio_mask[i]:
                j = i
                while j + 1 < n_frames and audio_mask[j + 1]:
                    j += 1
                s = max(0, i - margin)
                e = min(n_frames - 1, j + margin)
                mask[s:e + 1] = True
                i = j + 1
            else:
                i += 1
        return mask

    # ------------------------------------------------------------------
    # Reader thread
    # ------------------------------------------------------------------

    def _read_video(self, video: Path, config: AutoBuildConfig,
                    run_mask: Optional[np.ndarray], n_frames: int, fps: float,
                    q: "_queue.Queue", tracker: SpeakerTracker) -> None:
        landmarker = self.landmarker.landmarker
        cap = cv2.VideoCapture(str(video))
        last_face: Optional[FaceFrameResult] = None
        try:
            idx = 0
            while idx < min(n_frames, config.max_frames):
                t_dec = self.timer.begin("decode")
                ok, frame = cap.read()
                if not ok:
                    break
                self.timer.end("decode", t_dec)

                detect = (run_mask is None or run_mask[idx]) \
                    and (idx % config.face_detect_every == 0)
                face: Optional[FaceFrameResult] = None
                if detect:
                    t0 = self.timer.begin("face")
                    face = extract_face_frame(frame, landmarker=landmarker,
                                              frame_index=idx)
                    self.timer.end("face", t0)
                    if face is not None:
                        last_face = face
                elif last_face is not None:
                    # Tracking: reuse the last detected face's box for the crop.
                    face = FaceFrameResult(
                        frame_index=idx, mouth_box=last_face.mouth_box,
                        face_box=last_face.face_box,
                        pose_yaw=last_face.pose_yaw, pose_roll=last_face.pose_roll,
                        pose_pitch=last_face.pose_pitch,
                        occluded=last_face.occluded,
                        occlusion_score=last_face.occlusion_score,
                        descriptor=None, num_faces=last_face.num_faces,
                    )

                tracklet = tracker.update(idx, face)
                if face is None:
                    q.put(_FrameItem(idx, None, None, None, idx / fps, -1,
                                     frame.shape[:2]))
                else:
                    t1 = self.timer.begin("crop")
                    crop = crop_mouth_from_box(frame, face.mouth_box)
                    self.timer.end("crop", t1)
                    face.descriptor = None  # free memory
                    q.put(_FrameItem(idx, crop, face, None, idx / fps, tracklet,
                                     frame.shape[:2]))
                self.progress.update(frame=idx + 1)
                idx += 1
        except Exception as exc:  # noqa: BLE001
            self.progress.update(error=f"decode error: {exc}")
        finally:
            cap.release()
            tracker.finalize()
            self.progress.update(speakers=tracker.n_speakers)
            q.put(None)  # sentinel

    # ------------------------------------------------------------------
    # Processor (main thread): speech gate + scoring + ranking
    # ------------------------------------------------------------------

    def _process_queue(self, q: "_queue.Queue", config: AutoBuildConfig,
                       ctx: _VideoContext, video_timeline: Optional[List[object]]) -> None:
        ctx.gate = _CausalSpeechGate(ctx.fps)
        ctx.label_fn = self._label_fn(video_timeline)
        ranker = ctx.ranker

        while True:
            item = q.get()
            if item is None:
                break
            ctx.frames_processed += 1

            # --- causal speech signal ---
            ema = ctx.gate.feed(item.crop)
            visual = ctx.gate.decide()
            audio = bool(ctx.audio_mask[item.idx]) if ctx.audio_mask is not None else False
            is_speech = (visual or audio) if config.speech_gate else True

            # --- segment state machine ---
            if is_speech:
                if not ctx.in_run:
                    ctx.in_run = True
                    ctx.silence_since = 0
                    ctx.seg_id += 1
                    self.progress.update(segments=ctx.seg_id)
            elif ctx.in_run:
                ctx.silence_since += 1
                if ctx.silence_since >= ctx.gate.gap_frames:
                    self._flush_segment(ctx)
                    ctx.in_run = False
                    ctx.silence_since = 0

            # --- speech fallback: never return zero candidates ---
            if not ctx.in_run and not ctx.fallback \
                    and ctx.seg_id == 0 \
                    and ctx.frames_processed >= _FALLBACK_AFTER_FRACTION * max(ctx.n_frames, 1):
                ctx.fallback = True
                ctx.in_run = True
                ctx.seg_id += 1
                self.progress.update(segments=ctx.seg_id, fallback=True)

            if not (ctx.in_run or ctx.fallback):
                ctx.out_of_scope_count += 1
                continue

            if item.crop is None or item.face is None:
                ctx.no_face_count += 1
                continue

            if item.idx % config.stride != 0:
                continue

            label = ctx.label_fn(item.timestamp_s)
            if self._label_mode == "transcript" and not label:
                ctx.out_of_scope_count += 1  # timestamp outside any transcript word
                continue

            # --- score every eligible frame (never reject by a single gate) ---
            score = score_frame(
                item.crop, face=item.face, frame_shape=item.frame_shape,
                activity=ema, speech_threshold=ctx.gate.threshold,
                prev_gray=ctx.prev_gray,
            )
            ctx.prev_gray = (item.crop if item.crop.ndim == 2
                             else cv2.cvtColor(item.crop, cv2.COLOR_BGR2GRAY))

            box = item.face.mouth_box
            cand = Candidate(
                crop=item.crop, label=label or self.config.label or _LABEL_UNKNOWN,
                source_video=ctx.video_name, frame_index=item.idx,
                mouth_size=(int(box[2] - box[0]), int(box[3] - box[1])),
                used_fallback=False,
                quality_pass=True, reasons=[],
                metrics=dict(score.metrics), activity=ema,
                timestamp_s=round(item.timestamp_s, 4),
                pose_yaw=float(item.face.pose_yaw), pose_roll=float(item.face.pose_roll),
                quality_score=score.overall,
                quality_components=dict(score.components),
                face_confidence=score.components["face"],
                speech_score=score.components["speech"],
                speaker_id=int(item.speaker_id), session_id=self.session_id,
                recording_session=f"seg{ctx.seg_id}", label_source=self._label_mode,
            )

            rejected = ranker.collect(cand, (ctx.seg_id, cand.label))
            if rejected is not None:
                cand_rej, reason = rejected
                detail = (
                    "Near-duplicate of an earlier accepted crop."
                    if reason == "duplicate" else
                    f"Ranked out of the segment's top-{config.top_per_segment} "
                    f"(weakest component: {weakest_component(cand_rej.quality_components)}, "
                    f"Overall {cand_rej.quality_score:.0f}).")
                self._reject_candidate(cand_rej, reason, detail)

    def _flush_segment(self, ctx: _VideoContext) -> None:
        """Emit the current segment's top-K winners to disk."""
        accepted = ctx.ranker.flush_segment(ctx.seg_id)
        for cand in accepted:
            self._emit_candidate(ctx, cand)

    # ------------------------------------------------------------------
    # Emitters
    # ------------------------------------------------------------------

    def _emit_candidate(self, ctx: _VideoContext, cand: Candidate) -> None:
        crop = cand.crop
        self._seq += 1
        name = f"{self._seq:06d}.png"
        self.writer.write_crop(self._crops_dir / name, crop)
        cand.crop = None
        cand.crop_file = f"crops/{name}"
        ctx.video_candidates.append(cand)
        self._candidates_so_far += 1
        self.progress.update(candidates=self._candidates_so_far, preview=crop)

    def _reject_candidate(self, cand: Candidate, reason: str, detail: str,
                          *, crop: Optional[np.ndarray] = None) -> None:
        if not self.config.include_rejected:
            return
        rej = RejectedSample(
            crop=crop if crop is not None else cand.crop,
            label=cand.label, source_video=cand.source_video,
            frame_index=cand.frame_index, reason=reason, detail=detail,
            metrics=dict(cand.metrics), mouth_size=cand.mouth_size,
            used_fallback=cand.used_fallback, activity=cand.activity,
            timestamp_s=cand.timestamp_s, pose_yaw=cand.pose_yaw,
            pose_roll=cand.pose_roll, quality_score=cand.quality_score,
            quality_components=dict(cand.quality_components),
            face_confidence=cand.face_confidence, speech_score=cand.speech_score,
            speaker_id=cand.speaker_id, session_id=self.session_id,
            recording_session=cand.recording_session,
            label_source=cand.label_source, quality_pass=False,
        )
        self._emit_reject(rej)

    def _emit_reject(self, rej: RejectedSample) -> None:
        crop = rej.crop
        self._result.rejected.append(rej)
        self.progress.update(rejected=len(self._result.rejected))
        rej.crop = None  # release the array once the writer owns it
        if crop is None:
            return
        reason_dir = self.dataset_root / "rejected" / rej.reason
        try:
            reason_dir.mkdir(parents=True, exist_ok=True)
            name = f"auto_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{len(self._result.rejected):05d}.jpg"
            rej.crop_file = f"rejected/{rej.reason}/{name}"
            self.writer.write_reject(reason_dir / name, crop,
                                     self._reject_sidecar(rej))
        except OSError as exc:  # noqa: BLE001
            log.warning("Could not create rejected dir: %s", exc)

    @staticmethod
    def _reject_sidecar(rej: RejectedSample) -> Dict[str, Any]:
        return {
            "label": rej.label, "reason": rej.reason, "detail": rej.detail,
            "metrics": {k: (round(float(v), 4) if isinstance(v, (int, float)) else v)
                        for k, v in rej.metrics.items()},
            "overall_score": round(float(rej.quality_score), 1),
            "components": dict(rej.quality_components),
            "saved_at": datetime.now().isoformat(timespec="seconds"),
        }

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------

    def run(self, inputs: Sequence[str]) -> ProcessResult:
        self.progress.update(total_videos=0, phase="resolving")
        t0 = self.timer.begin("resolve")

        def _on_download(url: str, frac: float) -> None:
            self.progress.update(phase="downloading",
                                 download_percent=round(frac * 100, 1))

        video_paths = resolve_inputs(
            inputs, download_dir=self.config.download_dir,
            on_download=_on_download)
        self.timer.end("resolve", t0)
        if not video_paths:
            self.progress.update(phase="error",
                                 error="No videos resolved from the provided inputs.")
            return self._result

        # Whole-build cache: identical inputs + config -> reuse the previous
        # pending session instead of re-decoding anything.
        if self.config.cache:
            reused = self._reuse_cached_build(video_paths)
            if reused:
                return self._result

        self._setup_labels(self.config)
        self._crops_dir.mkdir(parents=True, exist_ok=True)
        self.writer = AsyncWriter(maxsize=_WRITER_QUEUE_MAX)
        self.writer.start()
        self.progress.update(total_videos=len(video_paths), phase="verifying")

        try:
            for vi, video in enumerate(video_paths):
                self._current_video_name = video.name
                self.progress.update(video_idx=vi, video_name=video.name,
                                     frame=0, phase="verifying",
                                     verify_info="")
                if self.progress.cancelled:
                    break
                info = self._verify_one(video)
                self.progress.update(phase="reading",
                                     verify_info=info.summary_line())
                self._process_video(video, info)
                self._finalize_video()
                self.writer.flush()
                gc.collect()  # only after each complete video
        finally:
            self.writer.flush()
            self.writer.stop()
            self.validator.save_rejection_log(self._rejection_log)

        self._finalize_summary(video_paths)
        elapsed = max(time.perf_counter() - self.timer._t0, 1e-6)
        self.progress.update(
            phase="done", done=True, elapsed_s=round(elapsed, 2),
            fps=round(self._total_frames / elapsed, 2),
            timings=self.timer.report(),
        )
        return self._result

    def _verify_one(self, video: Path) -> VideoInfo:
        """Structural verification; hard stop with a human-readable error."""
        if not self.config.verify:
            info = VideoInfo(
                path=video, fps=15.0, width=0, height=0, frame_count=0,
                codec="", duration_s=0.0, has_audio=False)
            return info
        try:
            return verify_video(
                video, num_faces=self.config.num_faces,
                landmarker=self.landmarker.landmarker)
        except VideoVerificationError as exc:
            self.progress.update(phase="error", error=exc.human_readable, done=True)
            log.error(exc.human_readable)
            raise

    def _process_video(self, video: Path, info: VideoInfo) -> None:
        config = self.config
        fps = info.fps or 15.0
        n_frames = int(info.frame_count or config.max_frames)
        n_frames = min(n_frames, config.max_frames)
        self._total_frames += n_frames
        self._video_infos.append(info)

        # --- audio speech mask (fast pre-pass) ---
        audio_mask = None
        if config.audio_vad:
            t0 = self.timer.begin("audio")
            audio_mask = self.vad.extract_mask(video, fps, n_frames)
            self.timer.end("audio", t0)
        if audio_mask is not None and not audio_mask.any():
            audio_mask = None  # no speech in audio -> score every frame visually
        self.progress.update(total_frames=n_frames)

        # --- per-video transcript ---
        video_timeline = None
        if config.transcribe and self._transcriber is not None \
                and self._transcriber.available:
            video_timeline = self._transcriber.transcribe(
                video, language=self.config.transcribe_language)
        elif self._shared_timeline is not None:
            video_timeline = self._shared_timeline

        run_mask = None
        if config.face_detect_every > 1:
            run_mask = self._run_mask(audio_mask, fps, n_frames)

        tracker = SpeakerTracker()
        q: "_queue.Queue" = _queue.Queue(maxsize=config.max_queue_size)
        ctx = _VideoContext(
            video_name=video.name, fps=fps, n_frames=n_frames,
            audio_mask=audio_mask, label_fn=self._label_fn(video_timeline),
            gate=_CausalSpeechGate(fps),
            ranker=ScoreRanker(
                top_per_segment=config.top_per_segment,
                dedup_distance=config.dedup_distance,
                max_per_video=None,          # per-video cap applied in _finalize_video
                quality_floor=config.quality_floor,
            ),
        )
        reader = threading.Thread(
            target=self._read_video,
            args=(video, config, run_mask, n_frames, fps, q, tracker),
            daemon=True,
        )
        self._current_ctx = ctx
        t0 = self.timer.begin("total")
        reader.start()
        self._process_queue(q, config, ctx, video_timeline)
        reader.join()
        self.timer.end("total", t0)

        # Final segment (and fallback segment) flush.
        if ctx.in_run or ctx.fallback:
            self._flush_segment(ctx)
        ctx.ranker.flush_all()

        self._total_no_face += ctx.no_face_count
        self._total_out_of_scope += ctx.out_of_scope_count

    def _finalize_video(self) -> None:
        """Apply the per-video cap by Overall score across segment winners."""
        config = self.config
        ctx = self._current_ctx
        if ctx is None:
            return
        cands = ctx.video_candidates
        cap = config.max_per_video
        if cap and len(cands) > cap:
            cands.sort(key=lambda c: c.quality_score, reverse=True)
            keep, overflow = cands[:cap], cands[cap:]
            for cand in overflow:
                crop = None
                if cand.crop_file:
                    try:
                        crop = cv2.imread(str(self._session_dir / cand.crop_file))
                    except Exception:  # noqa: BLE001
                        crop = None
                self._reject_candidate(
                    cand, "ranked_out",
                    f"Outside the per-video cap of {cap} accepted crops "
                    f"(Overall {cand.quality_score:.0f}).",
                    crop=crop)
            ctx.video_candidates = keep
        self._result.candidates.extend(ctx.video_candidates)

    def _finalize_summary(self, video_paths: List[Path]) -> None:
        summary = self._result.summary
        summary["session_id"] = self.session_id
        summary["total_candidates"] = len(self._result.candidates)
        summary["total_rejected"] = len(self._result.rejected)
        summary["labels"] = dict(Counter(c.label for c in self._result.candidates))
        summary["rejects_persisted"] = True
        summary["timings"] = self.timer.report()
        summary["elapsed_s"] = round(max(time.perf_counter() - self.timer._t0, 1e-6), 2)
        summary["fps"] = round(self._total_frames / max(summary["elapsed_s"], 1e-6), 2)
        summary["session_dir"] = str(self._session_dir)
        summary["dataset_root"] = str(self.dataset_root)
        summary["videos"] = [p.name for p in video_paths]
        summary["_report"] = self._build_report()
        # Record the cache entry now that the build succeeded.
        if self.config.cache:
            index = self._load_index()
            index[self._build_key(video_paths)] = self.session_id
            self._save_index(index)

    # ------------------------------------------------------------------
    # Per-run report data
    # ------------------------------------------------------------------

    @staticmethod
    def _mean(values: Sequence[float]) -> float:
        values = [v for v in values if v is not None]
        return round(float(np.mean(values)), 1) if values else 0.0

    def _build_report(self) -> Dict[str, Any]:
        acc = self._result.candidates
        rej = self._result.rejected
        components = [c.quality_components for c in acc]
        scores = [c.quality_score for c in acc]
        blurs = [c.get("blur", 0.0) for c in components]
        brights = [c.get("brightness", 0.0) for c in components]
        mouths = [c.mouth_size for c in acc]
        poses = [(abs(c.pose_yaw), abs(c.pose_roll)) for c in acc]

        def _best(list_, n=10):
            return sorted(
                list_, key=lambda x: -x.quality_score if x.quality_score is not None else -1e9
            )[:n]

        top_best = [
            {
                "crop_file": c.crop_file, "label": c.label, "score": round(float(c.quality_score), 1),
                "components": dict(c.quality_components),
                "timestamp_s": round(float(c.timestamp_s), 2),
                "speaker_id": int(c.speaker_id), "recording_session": c.recording_session,
            }
            for c in _best(acc)
        ]
        top_rejected = [
            {
                "crop_file": r.crop_file or "", "label": r.label, "reason": r.reason,
                "score": round(float(r.quality_score), 1),
                "components": dict(r.quality_components),
                "timestamp_s": round(float(r.timestamp_s), 2),
            }
            for r in _best(rej)
        ]
        files_modified = [
            str(self._session_dir / "crops"),
            *sorted({r.crop_file for r in rej if r.crop_file}),
        ]

        return {
            "accepted": len(acc),
            "rejected": len(rej),
            "no_face_frames": self._total_no_face,
            "out_of_scope_frames": self._total_out_of_scope,
            "avg_quality": self._mean(scores),
            "avg_blur": self._mean(blurs),
            "avg_brightness": self._mean(brights),
            "avg_mouth_size": [
                self._mean([m[0] for m in mouths]),
                self._mean([m[1] for m in mouths]),
            ],
            "avg_pose": [self._mean([p[0] for p in poses]), self._mean([p[1] for p in poses])],
            "processing_time_s": float(self._result.summary.get("elapsed_s", 0.0)),
            "avg_fps": float(self._result.summary.get("fps", 0.0)),
            "top_best": top_best,
            "top_rejected": top_rejected,
            "files_modified": files_modified,
            "videos": [i.summary_line() for i in self._video_infos],
        }

    # ------------------------------------------------------------------
    # Build-level cache (previously processed videos)
    # ------------------------------------------------------------------

    def _build_key(self, video_paths: List[Path]) -> str:
        import hashlib
        keys = "|".join(_cache.video_cache_key(p, self.config) for p in video_paths)
        return hashlib.sha1(keys.encode("utf-8")).hexdigest()[:24]

    def _cache_index_path(self) -> Path:
        return _cache.cache_root(self.dataset_root) / "_index.json"

    def _load_index(self) -> Dict[str, str]:
        try:
            data = json.loads(self._cache_index_path().read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_index(self, index: Dict[str, str]) -> None:
        try:
            self._cache_index_path().parent.mkdir(parents=True, exist_ok=True)
            self._cache_index_path().write_text(json.dumps(index, indent=2),
                                                encoding="utf-8")
        except OSError as exc:  # noqa: BLE001
            log.warning("Could not write build cache index: %s", exc)

    def _reuse_cached_build(self, video_paths: List[Path]) -> bool:
        try:
            key = self._build_key(video_paths)
            index = self._load_index()
            sid = index.get(key)
            if not sid:
                return False
            session_dir = self.dataset_root / "_pending" / sid
            samples_path = session_dir / "samples.json"
            if not samples_path.exists():
                return False
            records = json.loads(samples_path.read_text(encoding="utf-8"))
            self.session_id = sid
            self._session_dir = session_dir
            self._crops_dir = session_dir / "crops"
            for rec in records:
                self._result.candidates.append(self._candidate_from_record(rec))
            self._result.summary["_reused_session"] = sid
            self._result.summary["_cached"] = True
            self._result.summary["elapsed_s"] = 0.0
            self._result.summary["fps"] = 0.0
            self._result.summary["labels"] = dict(
                Counter(rec.get("label", "") for rec in records))
            self._result.summary["session_dir"] = str(session_dir)
            self._result.summary["dataset_root"] = str(self.dataset_root)
            self._result.summary["_report"] = self._build_report()
            self.progress.update(phase="cached", candidates=len(records),
                                 total_videos=len(video_paths), done=False)
            log.info("Build cache hit: reusing session %s (%d crops).", sid, len(records))
            return True
        except (OSError, json.JSONDecodeError) as exc:  # noqa: BLE001
            log.warning("Build cache read failed: %s", exc)
            return False

    def _candidate_from_record(self, rec: Dict[str, Any]) -> Candidate:
        return Candidate(
            crop=None, label=rec.get("label", ""),
            source_video=rec.get("source_video", ""),
            frame_index=int(rec.get("frame_index", -1)),
            mouth_size=tuple(rec.get("mouth_size", (0, 0))),
            used_fallback=bool(rec.get("used_fallback", False)),
            quality_pass=True, metrics=dict(rec.get("metrics", {})),
            reasons=list(rec.get("reasons", [])),
            activity=float(rec.get("activity", 0.0)),
            timestamp_s=float(rec.get("timestamp_s", 0.0)),
            pose_yaw=float(rec.get("pose_yaw", 0.0)),
            pose_roll=float(rec.get("pose_roll", 0.0)),
            quality_score=float(rec.get("quality_score", 0.0)),
            quality_components=dict(rec.get("quality_components", {})),
            face_confidence=float(rec.get("face_confidence", 0.0)),
            speech_score=float(rec.get("speech_score", 0.0)),
            speaker_id=int(rec.get("speaker_id", -1)),
            session_id=self.session_id,
            recording_session=rec.get("recording_session", ""),
            label_source=rec.get("label_source", "manual"),
            crop_file=rec.get("crop_file", ""),
        )

    @property
    def _rejection_log(self) -> List[Dict[str, Any]]:
        return [
            {
                "file": f"rejected/{r.reason}/",
                "label": r.label, "reason": r.reason, "detail": r.detail[:200],
                "source_video": r.source_video, "source_frame": r.frame_index,
                "saved_at": datetime.now().isoformat(timespec="seconds"),
            }
            for r in self._result.rejected
        ]


def build(
    inputs: Sequence[str],
    config: AutoBuildConfig,
    *,
    session_id: Optional[str] = None,
    progress: Optional[BuildProgress] = None,
) -> ProcessResult:
    """Run the streaming automatic builder over ``inputs``.

    Returns a ``ProcessResult`` whose candidates reference crops already
    written to ``dataset/_pending/<session>/crops/`` (``crop=None`` +
    ``crop_file``) — the caller finalizes via ``ReviewQueue.stage``, which
    reads them from disk instead of re-writing them.
    """
    if not config.label and not config.transcript and not config.transcribe:
        raise ValueError("Provide a --label or a --transcript/--transcribe source.")
    builder = StreamingAutoBuilder(config, progress=progress, session_id=session_id)
    return builder.run(inputs)


__all__ = ["AutoBuildConfig", "BuildProgress", "StageTimer", "build"]
