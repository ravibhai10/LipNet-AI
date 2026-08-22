"""Command-line interface for the production dataset & training pipeline.

Subcommands
-----------
    python -m pipeline build   --videos v1.mp4 v2.mp4 --label hello [--auto-approve]
    python -m pipeline autobuild --inputs v1.mp4 "https://youtube.com/watch?v=..." \
        [--label hello | --transcript sub.srt | --transcribe] [--auto-approve]
    python -m pipeline review  --list
    python -m pipeline review  --session SID --approve-all --commit
    python -m pipeline stats
    python -m pipeline split
    python -m pipeline version --note "added hello samples"
    python -m pipeline train   --epochs 50 [--no-resume]

``build`` stages quality-passing crops into ``dataset/_pending/`` for human
review; pass ``--auto-approve`` to skip the review step and save directly.
``autobuild`` is the automatic dataset builder: it accepts MP4 files or YouTube
URLs, downloads URLs with yt-dlp, detects speaking segments (audio VAD + mouth
motion), tracks the largest face, runs the full quality gate set, scores every
crop, and labels frames from a transcript (SRT/VTT or Whisper) or a single
``--label``.  ``train`` runs the incremental trainer (resumes when a model
exists).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from training.utils import log

# The pipeline package bootstrap (imported above) puts the project root and
# app/ on sys.path so the flat app modules resolve.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Subcommand implementations
# ---------------------------------------------------------------------------

def _build(args: argparse.Namespace) -> int:
    from pipeline.video_ingest import process_videos
    from pipeline.review import ReviewQueue

    video_paths: List[Path] = []
    for pat in args.videos:
        p = Path(pat)
        if any(ch in pat for ch in "*?["):
            video_paths.extend(sorted(_PROJECT_ROOT.glob(pat)))
        else:
            video_paths.append(p if p.is_absolute() else _PROJECT_ROOT / p)

    if not video_paths:
        print("No videos matched. Pass --videos file1.mp4 file2.mp4 or a glob.")
        return 2

    dataset_root = Path(args.dataset)
    result = process_videos(
        video_paths,
        args.label,
        dataset_root=dataset_root,
        stride=args.stride,
        speech_gate=not args.no_speech_gate,
        include_rejected=args.include_rejected,
        max_samples_per_video=args.max_samples,
    )

    # Print per-video summary.
    for name, info in result.summary.items():
        if name == "_meta":
            continue
        print(f"  {name}: {info}")

    if not result.candidates:
        print("No candidates survived the quality gates. "
              "Check dataset/rejected/ for the auto-rejected samples.")
        return 0

    queue = ReviewQueue(dataset_root)
    staged = queue.stage(result, auto_approve=args.auto_approve, notes=args.label)
    if args.auto_approve:
        print(f"Auto-approved and committed {staged.staged} sample(s).")
    else:
        print(f"\nStaged {staged.staged} candidate(s) for review.")
        print(f"  session: {staged.session_id}")
        print("  Review next with:")
        print(f"    python -m pipeline review --session {staged.session_id}")
        print(f"    python -m pipeline review --session {staged.session_id} --approve-all --commit")
    return 0


def _run_autobuild_worker(holder: dict, progress, args, config):
    """Return a callable that runs the build and records result/error."""
    from pipeline.autobuild import autobuild

    def _target() -> None:
        try:
            holder["result"] = autobuild(args.inputs, config, progress=progress)
        except Exception as exc:  # noqa: BLE001
            holder["error"] = str(exc)
            progress.update(phase="error", error=str(exc), done=True)

    return _target


def _autobuild(args: argparse.Namespace) -> int:
    from pipeline.autobuild import AutoBuildConfig, autobuild
    from pipeline.ingest_report import render_run_summary
    from pipeline.review import ReviewQueue

    dataset_root = Path(args.dataset)
    if not args.label and not args.transcript and not args.transcribe:
        print("Provide --label, --transcript or --transcribe for the autobuild command.")
        return 2

    config = AutoBuildConfig(
        dataset_root=dataset_root,
        label=args.label,
        transcript=Path(args.transcript) if args.transcript else None,
        transcribe=args.transcribe,
        transcribe_language=args.language,
        stride=args.stride,
        top_per_segment=args.top_per_segment,
        max_per_video=args.max_per_video,
        quality_floor=args.quality_floor,
        speech_gate=not args.no_speech_gate,
        audio_vad=not args.no_audio_vad,
        num_faces=args.num_faces,
        max_frames=args.max_frames,
        include_rejected=not args.no_rejected,
        dedup_distance=args.dedup_distance,
        verify=not args.no_verify,
        download_dir=Path(args.download_dir) if args.download_dir else None,
    )
    import threading as _threading
    import time as _time
    from pipeline.builder import BuildProgress

    # Run the streaming build in a worker thread and poll its progress so the
    # terminal shows a live status line (phase / video / frames / counts).
    # YouTube URLs (Option B) are downloaded first by resolve_inputs and then
    # verified by the builder before any processing.
    progress = BuildProgress()
    holder: dict = {}
    worker = _threading.Thread(
        target=_run_autobuild_worker(holder, progress, args, config),
        daemon=True,
    )
    worker.start()
    last = ""
    try:
        while worker.is_alive():
            snap = progress.snapshot()
            line = (f"\r[{snap.phase:<10}] video {snap.video_idx + 1}/"
                    f"{max(snap.total_videos, 1)} {snap.video_name:<24} "
                    f"frames {snap.frame}/{snap.total_frames} | "
                    f"cand {snap.candidates} rej {snap.rejected} | "
                    f"{snap.fraction * 100:.0f}%")
            if line != last:
                print(line, end="", flush=True)
                last = line
            _time.sleep(0.25)
        worker.join()
    except KeyboardInterrupt:
        progress.update(cancelled=True)
        print("\nCancelled by user.")
        return 130

    # A verification / decoding failure stops the build with a clear message.
    error = holder.get("error")
    if error:
        snap = progress.snapshot()
        print(f"\n{snap.error or error}")
        print("\nBuild stopped before staging.")
        return 1

    result = holder.get("result")
    if result is None:
        print("\nBuild failed without a result (see error above).")
        return 1
    timings = result.summary.get("timings", {})
    if timings:
        print("\nStage timings (s): " + ", ".join(f"{k}={v}" for k, v in timings.items()))
    print(f"Total run: {result.summary.get('elapsed_s', '?')}s | "
          f"candidates={len(result.candidates)} rejected={len(result.rejected)}")

    report_html = Path(args.report) if args.report else None
    render_run_summary(result, out_html=report_html)

    if not result.candidates:
        print("\nNo candidates were selected; nothing staged. "
              "Inspect the report and dataset/rejected/ for why every frame "
              "lost out (each reject carries its component scores).")
        return 1

    queue = ReviewQueue(dataset_root)
    staged = queue.stage(result, auto_approve=False, notes=args.label or "autobuild")
    if args.auto_approve:
        committed = queue.commit(staged.session_id)
        print(f"\nAuto-approved and committed {committed.approved} sample(s) "
              f"(version {committed.version_id}).")
    else:
        print(f"\nStaged {staged.staged} candidate(s) for review.")
        print(f"  session: {staged.session_id}")
        print("  Review next with:")
        print(f"    python -m pipeline review --session {staged.session_id}")
        print(f"    python -m pipeline review --session {staged.session_id} --approve-all --commit")
    return 0


def _review(args: argparse.Namespace) -> int:
    from pipeline.review import ReviewQueue

    dataset_root = Path(args.dataset)
    queue = ReviewQueue(dataset_root)

    if args.list:
        sessions = queue.list_sessions()
        if not sessions:
            print("No pending review sessions.")
            return 0
        for s in sessions:
            print(f"  {s['session_id']:>32}  staged={s.get('total_staged', 0):>3}  "
                  f"label={s.get('label', ''):<12}  created={s.get('created_at', '')[:19]}")
        return 0

    if not args.session:
        print("Use --list to see sessions, or pass --session SID.")
        return 2

    try:
        session = queue.load(args.session)
    except FileNotFoundError as exc:
        print(exc)
        return 2

    if args.discard:
        queue.discard(args.session)
        print(f"Discarded session {args.session}.")
        return 0

    # Apply verdicts.
    if args.approve_all:
        queue.update_verdicts(args.session, {s["index"]: "accept" for s in session["samples"]})
        print(f"Marked all {len(session['samples'])} sample(s) accepted.")
    if args.reject:
        indices = [int(i) for i in args.reject.split(",") if i.strip()]
        queue.update_verdicts(args.session, {i: "reject" for i in indices})
        print(f"Marked {len(indices)} sample(s) rejected.")

    # Print the current table.
    session = queue.load(args.session)
    print(f"\nSession {args.session}  (label={session.get('label', '')})")
    print(f"{'idx':>4} {'verdict':<7} {'pass':<5} {'bright':>7} {'blur':>6} {'act':>6} {'dup_of':>6}  source:frame")
    for s in session["samples"]:
        print(f"{s['index']:>4} {s['verdict']:<7} "
              f"{('yes' if s.get('quality_pass', True) else 'no'):<5} "
              f"{s.get('brightness', 0):>7.1f} {s.get('blur', 0):>6.1f} "
              f"{s.get('activity', 0):>6.2f} "
              f"{str(s.get('near_duplicate_of', '')):>6}  "
              f"{s.get('source_video', '')}:{s.get('frame_index', '')}")

    if args.commit:
        result = queue.commit(args.session)
        print(f"\nCommitted: {result.approved} approved, "
              f"{result.review_rejected} rejected (version {result.version_id}).")
    else:
        print("\nPass --commit to write approved samples to the dataset.")
    return 0


def _stats(args: argparse.Namespace) -> int:
    from pipeline.stats import build_enhanced_stats

    stats = build_enhanced_stats(Path(args.dataset))
    print(f"Samples: {stats['total_samples']}   Classes: {stats['total_classes']}   "
          f"Balance: {stats['balance_ratio']:.3f}")
    print(f"Duplicate %: {stats['duplicate_percent']:.2f}   "
          f"Avg mouth size: {stats['avg_mouth_size_px']['width']:.0f}x"
          f"{stats['avg_mouth_size_px']['height']:.0f}px")
    print(f"Mean brightness: {stats['overall_mean_brightness']}   "
          f"Mean blur (Laplacian var): {stats['overall_mean_blur']}")
    print(f"\n{'label':<20} {'count':>6} {'bright':>8} {'blur':>7}")
    for row in stats["per_class"]:
        print(f"{row['label']:<20} {row['count']:>6} {row['mean_brightness']:>8} "
              f"{row['mean_blur']:>7}")
    if stats.get("rejected_counts"):
        print(f"\nRejected on disk: {json.dumps(stats['rejected_counts'])}")
    return 0


def _inspect(args: argparse.Namespace) -> int:
    from datetime import datetime

    from pipeline.dataset_inspector import inspect_dataset
    from pipeline.dataset_report import render_dataset_report

    dataset_root = Path(args.dataset)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    reports_root = _PROJECT_ROOT / "reports"
    charts_dir = reports_root / "dataset_inspector" / run_id
    out_html = reports_root / f"dataset_quality_report_{run_id}.html"

    insp = inspect_dataset(dataset_root, charts_dir=charts_dir)
    render_dataset_report(insp, charts_dir, out_html)

    # Keep a stable "latest" report for convenience.
    latest = reports_root / "latest_dataset_quality_report.html"
    try:
        latest.write_text(out_html.read_text(encoding="utf-8"), encoding="utf-8")
    except OSError as exc:  # noqa: BLE001
        log.warning("Could not copy latest report: %s", exc)

    print(f"Overall quality score: {insp.overall_score:.1f} (grade {insp.grade})")
    print(f"Samples: {insp.total_samples}   Classes: {insp.total_classes}   "
          f"Balance: {insp.balance_ratio:.3f}")
    print(f"\n{'label':<14} {'n':>4} {'dup%':>6} {'blur%':>6} {'bright':>7} "
          f"{'sess':>5} {'spkrs':>5} {'score':>6}")
    for lr in insp.labels:
        print(f"{lr.label:<14} {lr.samples:>4} {lr.duplicate_pct:>6.1f} "
              f"{lr.blur_pct:>6.1f} {lr.brightness_mean:>7.0f} "
              f"{lr.recording_sessions:>5} {lr.unique_speakers:>5} "
              f"{lr.quality_score:>6.1f}")
    if insp.recommendations:
        print("\nRecommendations:")
        for rec in insp.recommendations:
            print(f"  - {rec}")
    print(f"\nReport: {out_html}")
    if args.open:
        import webbrowser
        webbrowser.open(str(out_html.resolve()))
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    import webbrowser
    from datetime import datetime as _dt

    from pipeline.evaluation import evaluate
    from pipeline.evaluation_report import render_evaluation_report

    dataset_root = Path(args.dataset)
    run_id = _dt.now().strftime("%Y%m%d_%H%M%S")
    reports_root = _PROJECT_ROOT / "reports"
    charts_dir = reports_root / "evaluation" / run_id
    out_html = reports_root / f"evaluation_report_{run_id}.html"

    model_path = Path(args.model) if args.model else None
    labels_path = Path(args.labels) if args.labels else None

    result = evaluate(
        dataset_root,
        model_path=model_path,
        labels_path=labels_path,
        cv_folds=args.cv_folds,
        cv_epochs=args.cv_epochs,
        speaker_eval=not args.no_speaker,
        seed=args.seed,
        charts_dir=charts_dir,
    )
    render_evaluation_report(result, charts_dir, out_html, dataset_root=str(dataset_root))

    latest = reports_root / "latest_evaluation_report.html"
    try:
        latest.write_text(out_html.read_text(encoding="utf-8"), encoding="utf-8")
    except OSError as exc:  # noqa: BLE001
        log.warning("Could not copy latest report: %s", exc)

    print(f"\nTop-1: {result.top1_accuracy:.3f}   Top-3: {result.top3_accuracy:.3f}   "
          f"Macro F1: {result.macro_f1:.3f}   Weighted F1: {result.weighted_f1:.3f}")
    print(f"ROC AUC: {result.roc_macro_auc:.4f}   PR AUC: {result.pr_macro_auc:.4f}   "
          f"ECE: {result.calibration_ece:.4f}")
    if result.cv_folds:
        print(f"CV Top-1: {result.cv_mean_top1:.3f}±{result.cv_std_top1:.3f}   "
              f"Macro F1: {result.cv_mean_f1:.3f}±{result.cv_std_f1:.3f}")
    if result.speaker_top1:
        print(f"Speaker held-out: {result.speaker_mean_top1:.3f}   "
              f"LOSO: {result.speaker_mean_loso:.3f}")
    print(f"\nReport: {out_html}")
    if args.open:
        webbrowser.open(str(out_html.resolve()))
    return 0


def _split(args: argparse.Namespace) -> int:
    from pipeline.split import build_split

    manifest = build_split(Path(args.dataset), seed=args.seed,
                           train_ratio=args.train, val_ratio=args.val,
                           test_ratio=args.test)
    counts = manifest["counts"]
    print(f"Split written to {Path(args.dataset) / 'splits' / 'latest.json'}")
    print(f"  train={counts['train']}  val={counts['val']}  test={counts['test']}  "
          f"total={manifest['total_samples']}")
    return 0


def _version(args: argparse.Namespace) -> int:
    from pipeline.dataset_versioning import DatasetVersioning

    version = DatasetVersioning(Path(args.dataset)).create_version(
        reason="manual", notes=args.note or "")
    print(f"Created dataset version {version['version_id']} "
          f"({version['total_samples']} samples, {version['total_classes']} classes).")
    return 0


def _train(args: argparse.Namespace) -> int:
    from pipeline.train import run_incremental_training
    from pipeline.training_quality import TrainingConfig

    config = TrainingConfig(
        augment=args.augment,
        class_balance=not args.no_class_balance,
        class_weights=not args.no_class_weights,
        hard_mining=args.hard_mining,
        focal_gamma=args.focal_gamma,
        focal_alpha=args.focal_alpha,
        label_smoothing=args.label_smoothing,
        mixup_alpha=args.mixup_alpha,
        cutmix_alpha=args.cutmix_alpha,
        cosine=not args.no_cosine,
        ema=args.ema,
        swa=args.swa,
        use_macro_f1=not args.no_macro_f1,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        min_learning_rate=args.min_learning_rate,
        warmup_epochs=args.warmup_epochs,
        seed=args.seed,
        experiment=args.experiment,
        compare=args.compare,
        augment_preview=not args.no_augment_preview,
    )
    summary = run_incremental_training(
        Path(args.dataset),
        config=config,
        resume=not args.no_resume,
        freeze_new_epochs=args.freeze_epochs,
        generate_report=not args.no_report,
    )
    print(f"\nTraining complete -> run {summary['run_id']} (dataset version "
          f"{summary['dataset_version_id']})")
    print(f"  Test accuracy: {summary['test_accuracy']:.4f}   "
          f"Macro F1: {summary['macro_f1']:.4f}   "
          f"Val Macro F1: {summary['val_macro_f1']:.4f}")
    if summary.get("comparison_html"):
        print(f"  Augmentation comparison: {summary['comparison_html']}")
    if summary.get("training_report_html"):
        print(f"  Report: {summary['training_report_html']}")
    return 0


def _ingest(args: argparse.Namespace) -> int:
    """Temporal (whole-video) dataset extraction — the v3 ingestion algorithm."""
    from pipeline.temporal_ingest import (
        format_debug_report,
        ingest_video,
        simulate_legacy_gates,
    )

    video_paths: List[Path] = []
    for pat in args.videos:
        p = Path(pat)
        if any(ch in pat for ch in "*?["):
            video_paths.extend(sorted(_PROJECT_ROOT.glob(pat)))
        else:
            video_paths.append(p if p.is_absolute() else _PROJECT_ROOT / p)

    if not video_paths:
        print("No videos matched. Pass --videos file1.mp4 file2.mp4 or a glob.")
        return 2

    out_dir = Path(args.out) if args.out else None
    for video in video_paths:
        if not video.exists():
            print(f"error: video not found: {video}")
            return 2
        legacy = None
        if args.diagnose:
            legacy = simulate_legacy_gates(video, num_faces=args.num_faces,
                                           max_frames=args.max_frames)
        stats = ingest_video(
            video,
            label=args.label,
            out_dir=out_dir,
            max_frames=args.max_frames,
            max_per_video=args.max_per_video,
            num_faces=args.num_faces,
            speech_gate=not args.no_speech_gate,
            write_images=True,
        )
        print(format_debug_report(stats, video.name, legacy=legacy))
        if out_dir is not None:
            print(f"\nImages written to: {out_dir.resolve()}")
    return 0


def _sequence(args: argparse.Namespace) -> int:
    """v4 sequence ingestion — keep complete temporal sequences (no dedup)."""
    from pipeline.sequence_ingest import process_videos

    dataset_root = Path(args.dataset)
    video_paths: List[Path] = []
    for pat in args.videos:
        p = Path(pat)
        if any(ch in pat for ch in "*?["):
            video_paths.extend(sorted(_PROJECT_ROOT.glob(pat)))
        else:
            video_paths.append(p if p.is_absolute() else _PROJECT_ROOT / p)

    if not video_paths:
        print("No videos matched. Pass --videos file1.mp4 file2.mp4 or a glob.")
        return 2

    reports = process_videos(
        video_paths, args.label, dataset_root,
        sequence_len=args.sequence_len,
        min_sequence_len=args.min_sequence_len,
        speech_gate=args.speech_gate,
    )
    if not reports:
        print("No videos processed.")
        return 1

    total_accepted = sum(r.frames_accepted for r in reports)
    total_sequences = sum(r.sequence_count for r in reports)
    total_rejected = sum(r.frames_rejected for r in reports)
    print(f"\nSequence ingestion complete: {len(reports)} video(s), "
          f"{total_accepted} accepted frames, {total_sequences} sequences, "
          f"{total_rejected} rejected frames.")
    print(f"Sequences written to: {(dataset_root / args.label).resolve()}")
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    """Phase 4 benchmark — CNN vs CNN+BiLSTM vs Conv3D+BiLSTM (6 numbers only)."""
    from training.benchmark import benchmark_architectures

    benchmark_architectures(
        Path(args.dataset),
        architectures=args.architectures,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_len=args.max_len,
        hidden=args.hidden,
        num_layers=args.layers,
        learning_rate=args.lr,
        seed=args.seed,
        resume=not args.no_resume,
    )
    return 0


def _augment_preview(args: argparse.Namespace) -> int:
    from pipeline.augmentation import build_augmentation_preview
    from training.custom_trainer import scan_image_dataset

    root = Path(args.dataset)
    paths, _labels, _names = scan_image_dataset(root)
    if not paths:
        print("No images found in the dataset.", file=sys.stderr)
        return 2
    out = build_augmentation_preview(
        paths, args.augment, Path(args.out),
        n_samples=args.samples, n_aug=args.variants,
    )
    print(f"Augmentation preview ({args.augment}) written: {out}")
    return 0


def _experiments(args: argparse.Namespace) -> int:
    from pipeline.experiments import ExperimentManager

    mgr = ExperimentManager()
    runs = mgr.list_runs()
    if not runs:
        print("No experiments recorded yet. Run `python -m pipeline train` first.")
        return 0
    limit = args.limit or len(runs)
    print(f"{'experiment':<26} {'run_id':<22} {'test_acc':>8} {'macro_f1':>8} "
          f"{'val_f1':>8}  version")
    for r in runs[-limit:]:
        m = r.get("metrics", {})
        print(f"{r.get('name', '?'):<26} {r.get('run_id', '?'):<22} "
              f"{m.get('test_accuracy', 0):>8.4f} {m.get('macro_f1', 0):>8.4f} "
              f"{m.get('val_macro_f1', 0):>8.4f}  {r.get('dataset_version', '—')}")
    print(f"\nIndex: {mgr.root / 'index.json'}")
    return 0


# ---------------------------------------------------------------------------
# Arg parsing
# ---------------------------------------------------------------------------

def _add_dataset_arg(sp: argparse.ArgumentParser, default: Optional[str] = None) -> None:
    sp.add_argument("--dataset", default=default or str(_PROJECT_ROOT / "dataset"),
                    help="Dataset root (default: <project>/dataset).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pipeline",
        description="Production dataset generation & training pipeline for LipNet.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("build", help="Ingest videos into review-ready candidates.",
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sp.add_argument("--videos", nargs="+", required=True,
                    help="Video files or glob patterns (e.g. 'videos/*.mp4').")
    sp.add_argument("--label", required=True, help="Dataset label / folder name.")
    _add_dataset_arg(sp)
    sp.add_argument("--stride", type=int, default=1,
                    help="Keep every Nth frame (default 1 = all frames; temporal "
                         "continuity is never broken).")
    sp.add_argument("--max-samples", type=int, default=None,
                    help="Cap candidates per video (0 = unlimited).")
    sp.add_argument("--no-speech-gate", action="store_true",
                    help="Disable speaking-segment detection (keep all frames).")
    sp.add_argument("--include-rejected", action="store_true",
                    help="Also stage quality-failing crops for manual review.")
    sp.add_argument("--auto-approve", action="store_true",
                    help="Skip the review step and commit accepted samples immediately.")
    sp.set_defaults(func=_build)

    sp = sub.add_parser("autobuild", help="Automatic dataset builder (videos + YouTube URLs).",
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sp.add_argument("--inputs", nargs="+", required=True,
                    help="MP4 files, globs or YouTube URLs.")
    _add_dataset_arg(sp)
    grp = sp.add_mutually_exclusive_group()
    grp.add_argument("--label", default=None, help="Single label for the whole clip(s).")
    grp.add_argument("--transcript", default=None,
                     help="SRT/VTT subtitle file -> per-frame word labels.")
    grp.add_argument("--transcribe", action="store_true",
                     help="Transcribe with faster-whisper if installed.")
    sp.add_argument("--language", default=None, help="Whisper language (e.g. 'en').")
    sp.add_argument("--stride", type=int, default=2,
                    help="Sample every Nth frame inside speaking segments.")
    sp.add_argument("--top-per-segment", type=int, default=10,
                    help="Keep best-N crops per (label, recording session).")
    sp.add_argument("--max-per-video", type=int, default=120,
                    help="Global cap of accepted crops per video (by Overall score).")
    sp.add_argument("--quality-floor", type=float, default=0.0,
                    help="Absolute Overall floor below which a frame is rejected "
                         "(default 0 = selection is rank-only).")
    sp.add_argument("--num-faces", type=int, default=5,
                    help="Detect up to N faces, keep the largest.")
    sp.add_argument("--max-frames", type=int, default=6000,
                    help="Safety cap on frames scanned per video.")
    sp.add_argument("--dedup-distance", type=int, default=3,
                    help="pHash Hamming distance for in-segment dedup.")
    sp.add_argument("--download-dir", default=None,
                    help="Directory to cache YouTube downloads (default: ./videos).")
    sp.add_argument("--no-speech-gate", action="store_true",
                    help="Disable speaking-segment detection (keep all frames).")
    sp.add_argument("--no-audio-vad", action="store_true",
                    help="Disable audio-based speech detection.")
    sp.add_argument("--no-verify", action="store_true",
                    help="Skip structural video verification.")
    sp.add_argument("--no-rejected", action="store_true",
                    help="Do not persist auto-rejected crops to dataset/rejected/.")
    sp.add_argument("--report", default=None,
                    help="Write an HTML run report to this path.")
    sp.add_argument("--auto-approve", action="store_true",
                    help="Skip the review step and commit accepted samples immediately.")
    sp.set_defaults(func=_autobuild)

    sp = sub.add_parser("ingest", help="Temporal (whole-video) dataset extraction.",
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sp.add_argument("--videos", nargs="+", required=True,
                    help="Video files or glob patterns (e.g. 'videos/*.mp4').")
    sp.add_argument("--label", required=True, help="Dataset label / folder name.")
    sp.add_argument("--out", default=None,
                    help="Output dir for dataset images (default: dataset/<label>).")
    sp.add_argument("--max-frames", type=int, default=6000,
                    help="Safety cap on decoded frames per video.")
    sp.add_argument("--max-per-video", type=int, default=60,
                    help="Cap on images kept per video (temporal-diversity subset).")
    sp.add_argument("--num-faces", type=int, default=1,
                    help="Detect up to N faces, keep the largest.")
    sp.add_argument("--no-speech-gate", action="store_true",
                    help="Skip speaking-segment detection (cluster all face frames).")
    sp.add_argument("--diagnose", action="store_true",
                    help="Also re-run the OLD per-frame gates to explain past rejections.")
    sp.set_defaults(func=_ingest)

    sp = sub.add_parser("sequence", help="v4: keep complete temporal sequences (no dedup).",
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sp.add_argument("--videos", nargs="+", required=True,
                    help="Video files or glob patterns (e.g. 'videos/*.mp4').")
    sp.add_argument("--label", required=True, help="Dataset label / folder name.")
    _add_dataset_arg(sp)
    sp.add_argument("--sequence-len", type=int, default=75,
                    help="Max frames per sample; longer speaking runs are split.")
    sp.add_argument("--min-sequence-len", type=int, default=3,
                    help="Tails shorter than this are dropped (logged).")
    sp.add_argument("--speech-gate", action="store_true",
                    help="Only keep frames inside mouth-motion speaking segments "
                         "(for segmenting multi-word videos). Default keeps every "
                         "face frame in order — continuity is never broken.")
    sp.set_defaults(func=_sequence)

    sp = sub.add_parser("benchmark", help="Phase 4: CNN vs CNN+BiLSTM vs Conv3D+BiLSTM.",
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    _add_dataset_arg(sp)
    sp.add_argument("--architectures", nargs="+",
                    default=["cnn_frame", "cnn_bilstm", "conv3d_bilstm"],
                    help="Architectures to compare.")
    sp.add_argument("--epochs", type=int, default=30)
    sp.add_argument("--batch-size", type=int, default=8)
    sp.add_argument("--max-len", type=int, default=75)
    sp.add_argument("--hidden", type=int, default=64)
    sp.add_argument("--layers", type=int, default=2)
    sp.add_argument("--lr", type=float, default=1e-3)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--no-resume", action="store_true",
                    help="Start fresh (ignore latest checkpoint).")
    sp.set_defaults(func=_benchmark)

    sp = sub.add_parser("review", help="Inspect and commit pending review sessions.",
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    _add_dataset_arg(sp)
    sp.add_argument("--list", action="store_true", help="List pending sessions.")
    sp.add_argument("--session", default=None, help="Session id to operate on.")
    sp.add_argument("--approve-all", action="store_true", help="Mark every sample accepted.")
    sp.add_argument("--reject", default=None, help="Comma-separated sample indices to reject.")
    sp.add_argument("--commit", action="store_true", help="Write accepted samples to the dataset.")
    sp.add_argument("--discard", action="store_true", help="Delete the session without saving.")
    sp.set_defaults(func=_review)

    sp = sub.add_parser("stats", help="Compute and persist dataset statistics.",
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    _add_dataset_arg(sp)
    sp.set_defaults(func=_stats)

    sp = sub.add_parser("inspect", help="AI dataset quality inspection + HTML report.",
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    _add_dataset_arg(sp)
    sp.add_argument("--open", action="store_true",
                    help="Open the generated report in a browser.")
    sp.set_defaults(func=_inspect)

    sp = sub.add_parser("evaluate", help="Full model evaluation + publication-quality report.",
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    _add_dataset_arg(sp)
    sp.add_argument("--model", default=None,
                    help="Path to trained .keras model (default: models/mouth_label_classifier.keras).")
    sp.add_argument("--labels", default=None,
                    help="Path to JSON label list (default: models/mouth_label_labels.json).")
    sp.add_argument("--cv-folds", type=int, default=5,
                    help="Number of cross-validation folds (0 to skip).")
    sp.add_argument("--cv-epochs", type=int, default=30,
                    help="Training epochs per CV fold.")
    sp.add_argument("--no-speaker", action="store_true",
                    help="Skip speaker analysis (LOSO + per-speaker accuracy).")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--open", action="store_true",
                    help="Open the generated report in a browser.")
    sp.set_defaults(func=_evaluate)

    sp = sub.add_parser("split", help="Compute and persist the train/val/test split.",
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    _add_dataset_arg(sp)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--train", type=float, default=0.70)
    sp.add_argument("--val", type=float, default=0.15)
    sp.add_argument("--test", type=float, default=0.15)
    sp.set_defaults(func=_split)

    sp = sub.add_parser("version", help="Create a dataset version snapshot.",
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    _add_dataset_arg(sp)
    sp.add_argument("--note", default="", help="Human-readable note.")
    sp.set_defaults(func=_version)

    sp = sub.add_parser("train", help="Run incremental training on dataset/<label>/.",
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    _add_dataset_arg(sp)
    sp.add_argument("--epochs", type=int, default=50, help="New epochs to run.")
    sp.add_argument("--batch-size", type=int, default=32)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--learning-rate", type=float, default=1e-3)
    sp.add_argument("--min-learning-rate", type=float, default=1e-6)
    sp.add_argument("--warmup-epochs", type=int, default=3)
    sp.add_argument("--freeze-epochs", type=int, default=2,
                    help="Freeze backbone for N epochs when classes changed.")
    sp.add_argument("--no-resume", action="store_true",
                    help="Ignore any existing model and train from scratch.")
    sp.add_argument("--no-report", action="store_true",
                    help="Skip the HTML training report.")

    # ── Training-quality options ───────────────────────────────────────────
    sp.add_argument("--augment", choices=["none", "light", "strong"], default="strong",
                    help="Data-augmentation preset for the training pipeline.")
    sp.add_argument("--no-class-balance", action="store_true",
                    help="Disable balanced per-class sampling.")
    sp.add_argument("--no-class-weights", action="store_true",
                    help="Disable automatic class weights in the loss.")
    sp.add_argument("--hard-mining", action="store_true",
                    help="Online hard example mining (resample by loss).")
    sp.add_argument("--focal-gamma", type=float, default=0.0,
                    help="Focal-loss gamma; 0 disables focal loss.")
    sp.add_argument("--focal-alpha", type=float, default=None,
                    help="Optional focal-loss alpha (uniform when unset).")
    sp.add_argument("--label-smoothing", type=float, default=0.1,
                    help="Label smoothing for the cross-entropy loss.")
    sp.add_argument("--mixup-alpha", type=float, default=0.0,
                    help="MixUp alpha (requires one-hot labels); 0 disables.")
    sp.add_argument("--cutmix-alpha", type=float, default=0.0,
                    help="CutMix alpha (requires one-hot labels); 0 disables.")
    sp.add_argument("--no-cosine", action="store_true",
                    help="Use ReduceLROnPlateau instead of a cosine LR schedule.")
    sp.add_argument("--ema", action="store_true",
                    help="Exponential moving average of model weights.")
    sp.add_argument("--swa", action="store_true",
                    help="Stochastic weight averaging over the tail epochs.")
    sp.add_argument("--no-macro-f1", action="store_true",
                    help="Save the best checkpoint by accuracy instead of macro F1.")
    sp.add_argument("--experiment", default="default",
                    help="Experiment name for reports/experiments/<name>__<run>/.")
    sp.add_argument("--compare", action="store_true",
                    help="Also run the identical config with augment=none and compare.")
    sp.add_argument("--no-augment-preview", action="store_true",
                    help="Skip the augmentation preview image.")
    sp.set_defaults(func=_train)

    sp = sub.add_parser("augment-preview",
                        help="Render an augmentation preview grid before training.",
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    _add_dataset_arg(sp)
    sp.add_argument("--augment", choices=["none", "light", "strong"], default="strong")
    sp.add_argument("--out", default=str(_PROJECT_ROOT / "reports" / "augmentation_preview.png"))
    sp.add_argument("--samples", type=int, default=6)
    sp.add_argument("--variants", type=int, default=8)
    sp.set_defaults(func=_augment_preview)

    sp = sub.add_parser("experiments", help="List saved training experiments.",
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sp.add_argument("--limit", type=int, default=10, help="Show the last N runs.")
    sp.set_defaults(func=_experiments)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
