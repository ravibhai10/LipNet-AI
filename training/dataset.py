"""Dataset scanning, analysis, and tf.data pipeline construction for LipNet.

Supports two data layouts:

1. **Video files** (recommended):
   data/<speaker>/<video>.mpg  +  data/alignments/<speaker>/<video>.align

2. **Pre-extracted frames**:
   data/<speaker>/<sample_id>/  (directory of frame JPGs)
   +  data/alignments/<speaker>/<sample_id>.align

Provides:
- Automatic dataset scanner that detects samples, counts them, and
  reports class distribution.
- DatasetReport with comprehensive statistics.
- Stratified train / validation / test split (speaker-aware).
- High-performance ``tf.data`` pipeline with caching, parallel loading,
  batching, and prefetching.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf

from training.config import Config, SplitConfig
from training.preprocess import create_video_preprocess_fn
from training.utils import TensorShapeVerifier, log


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_VIDEO_EXTENSIONS = frozenset({".mpg", ".avi", ".mp4", ".mov", ".mkv"})
_FRAME_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp"})


# ---------------------------------------------------------------------------
# Dataset scanning
# ---------------------------------------------------------------------------

@dataclass
class SampleInfo:
    """Information about a single training sample."""

    sample_id: str
    speaker: str
    video_path: Optional[Path]    # path to video file or frame directory
    alignment_path: Optional[Path]
    label_text: str               # decoded transcript (for display)


@dataclass
class DatasetReport:
    """Comprehensive report of the scanned dataset."""

    total_samples: int = 0
    total_speakers: int = 0
    avg_samples_per_speaker: float = 0.0
    speaker_distribution: Dict[str, int] = field(default_factory=dict)
    sample_list: List[SampleInfo] = field(default_factory=list)

    def print(self) -> None:
        """Display the dataset report."""
        sep = "=" * 72
        log.info("")
        log.info(sep)
        log.info("  DATASET ANALYSIS REPORT — LipNet Video Data")
        log.info(sep)
        log.info("  %-40s %s", "Total Samples:", self.total_samples)
        log.info("  %-40s %s", "Total Speakers:", self.total_speakers)
        log.info("  %-40s %.1f", "Avg Samples / Speaker:", self.avg_samples_per_speaker)
        log.info(sep)
        log.info("  Speaker Distribution:")
        for speaker, count in sorted(self.speaker_distribution.items()):
            bar = "█" * max(1, int(count / max(self.avg_samples_per_speaker, 1) * 20))
            log.info("    %-20s %5d %s", speaker, count, bar)
        log.info(sep)
        log.info("  Dataset ready for training.")
        log.info(sep)
        log.info("")


def scan_dataset(data_path: Path, alignment_path: Optional[Path] = None) -> DatasetReport:
    """Scan the data directory and produce a DatasetReport.

    Parameters
    ----------
    data_path : Path
        Root data directory (e.g. ``data/``).
    alignment_path : Path, optional
        Root alignment directory.  Defaults to ``data_path/../alignments``
        or ``data_path``.

    Returns
    -------
    DatasetReport
        Complete scanning report.
    """
    if not data_path.exists() or not data_path.is_dir():
        raise FileNotFoundError(f"Data path does not exist: {data_path}")

    if alignment_path is None:
        # Default alignment location
        candidate = data_path.parent / "alignments"
        alignment_path = candidate if candidate.exists() else data_path

    speakers = sorted(
        d.name for d in data_path.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    )

    if not speakers:
        raise ValueError(
            f"No speaker directories found in {data_path}. "
            "Expected data/<speaker>/<video_or_frames>."
        )

    samples: List[SampleInfo] = []
    speaker_counts: Dict[str, int] = {}

    for speaker in speakers:
        speaker_dir = data_path / speaker
        count = 0

        # Check for video files
        for fpath in sorted(speaker_dir.iterdir()):
            if fpath.is_file() and fpath.suffix.lower() in _VIDEO_EXTENSIONS:
                sample_id = fpath.stem
                align = alignment_path / speaker / f"{sample_id}.align"
                label_text = _read_align_text(align) if align.exists() else ""
                samples.append(SampleInfo(
                    sample_id=sample_id,
                    speaker=speaker,
                    video_path=fpath,
                    alignment_path=align if align.exists() else None,
                    label_text=label_text,
                ))
                count += 1

        # Check for frame directories
        for subdir in sorted(speaker_dir.iterdir()):
            if subdir.is_dir() and not subdir.name.startswith("."):
                frame_files = [f for f in subdir.iterdir()
                               if f.is_file() and f.suffix.lower() in _FRAME_EXTENSIONS]
                if len(frame_files) >= 2:
                    sample_id = subdir.name
                    align = alignment_path / speaker / f"{sample_id}.align"
                    label_text = _read_align_text(align) if align.exists() else ""
                    samples.append(SampleInfo(
                        sample_id=sample_id,
                        speaker=speaker,
                        video_path=subdir,
                        alignment_path=align if align.exists() else None,
                        label_text=label_text,
                    ))
                    count += 1

        if count > 0:
            speaker_counts[speaker] = count

    total = len(samples)
    avg = total / max(len(speaker_counts), 1)

    report = DatasetReport(
        total_samples=total,
        total_speakers=len(speaker_counts),
        avg_samples_per_speaker=avg,
        speaker_distribution=speaker_counts,
        sample_list=samples,
    )

    return report


def _read_align_text(align_path: Path) -> str:
    """Extract the text transcript from an alignment file."""
    try:
        lines = align_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return ""
    words = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 3 and parts[2] not in ("sil", "sp", ""):
            words.append(parts[2])
    return " ".join(words)


# ---------------------------------------------------------------------------
# Stratified split
# ---------------------------------------------------------------------------

def _stratified_split_indices(
    samples: List[SampleInfo],
    split: SplitConfig,
    seed: int = 42,
) -> Tuple[List[int], List[int], List[int]]:
    """Produce train / val / test index splits while preserving speaker balance.

    Uses speaker-aware stratification: each speaker's samples are split
    independently, ensuring every speaker appears in all three splits.
    """
    rng = np.random.default_rng(seed)

    # Group by speaker
    speaker_to_indices: Dict[str, List[int]] = {}
    for i, sample in enumerate(samples):
        speaker_to_indices.setdefault(sample.speaker, []).append(i)

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    for speaker, indices in speaker_to_indices.items():
        perm = rng.permutation(indices).tolist()
        n = len(perm)

        n_val = max(1, round(n * split.val))
        n_test = max(1, round(n * split.test))
        n_train = max(1, n - n_val - n_test)

        while n_train + n_val + n_test > n:
            if n_test > 1:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1
            else:
                break

        val_idx.extend(perm[:n_val])
        test_idx.extend(perm[n_val:n_val + n_test])
        train_idx.extend(perm[n_val + n_test:n_val + n_test + n_train])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    return train_idx, val_idx, test_idx


# ---------------------------------------------------------------------------
# tf.data pipeline builder
# ---------------------------------------------------------------------------

def build_tf_dataset(
    samples: List[SampleInfo],
    config: Config,
    is_training: bool,
    verifier: Optional[TensorShapeVerifier] = None,
) -> tf.data.Dataset:
    """Build a high-performance ``tf.data.Dataset`` from video samples.

    Parameters
    ----------
    samples : List[SampleInfo]
        Samples for this split.
    config : Config
        Training configuration.
    is_training : bool
        If ``True``, enables shuffling and augmentation.
    verifier : TensorShapeVerifier, optional

    Returns
    -------
    tf.data.Dataset
        Yields ``(video, label, input_length, label_length)`` tuples.
    """
    video_paths = [str(s.video_path) for s in samples]
    alignment_paths = [str(s.alignment_path) if s.alignment_path else "" for s in samples]

    video_tensor = tf.constant(video_paths, dtype=tf.string)
    align_tensor = tf.constant(alignment_paths, dtype=tf.string)

    dataset = tf.data.Dataset.from_tensor_slices((video_tensor, align_tensor))

    if is_training:
        buffer_size = min(len(samples), 4096)
        dataset = dataset.shuffle(buffer_size=buffer_size, seed=config.training.random_seed,
                                  reshuffle_each_iteration=True)

    preprocess_fn = create_video_preprocess_fn(
        target_frames=config.video.num_frames,
        target_size=(config.video.target_height, config.video.target_width),
        augment=is_training,
        augment_config=config.augment if is_training else None,
        verifier=verifier,
    )

    dataset = dataset.map(preprocess_fn, num_parallel_calls=tf.data.AUTOTUNE)

    # Filter out samples that loaded as zeros (corrupted)
    def _filter_fn(elements: tuple) -> tf.Tensor:
        video = elements[0]
        return tf.reduce_sum(tf.abs(video)) > 0.0

    dataset = dataset.filter(_filter_fn)

    # Dynamic padding: pad labels to max in batch
    video_shape = tf.TensorShape([config.video.num_frames, config.video.target_height, config.video.target_width, 1])
    label_shape = tf.TensorShape([None])
    scalar_shape = tf.TensorShape([])

    dataset = dataset.padded_batch(
        config.training.batch_size,
        padded_shapes=(video_shape, label_shape, scalar_shape, scalar_shape),
        padding_values=(tf.constant(0.0), tf.constant(0, dtype=tf.int64), tf.constant(0, dtype=tf.int64), tf.constant(0, dtype=tf.int64)),
        drop_remainder=False,
    )

    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


# ---------------------------------------------------------------------------
# High-level dataset creation
# ---------------------------------------------------------------------------

def create_datasets(
    config: Config,
    verifier: Optional[TensorShapeVerifier] = None,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, DatasetReport]:
    """End-to-end dataset creation: scan -> split -> tf.data pipelines.

    Parameters
    ----------
    config : Config
        Training configuration.
    verifier : TensorShapeVerifier, optional

    Returns
    -------
    Tuple of (train_ds, val_ds, test_ds, report)
    """
    data_path = config.paths.data
    log.info("Scanning data at %s ...", data_path)
    report = scan_dataset(data_path)

    if report.total_samples < 4:
        raise ValueError(
            f"Need at least 4 video samples, found {report.total_samples}. "
            "Add more video data before training."
        )

    log.info("Found %d samples from %d speakers.",
             report.total_samples, report.total_speakers)

    # Stratified split
    train_idx, val_idx, test_idx = _stratified_split_indices(
        report.sample_list, config.split, config.training.random_seed
    )

    log.info("Split sizes: Train=%d  Val=%d  Test=%d",
             len(train_idx), len(val_idx), len(test_idx))

    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        raise ValueError("Stratified split produced an empty partition.")

    train_samples = [report.sample_list[i] for i in train_idx]
    val_samples = [report.sample_list[i] for i in val_idx]
    test_samples = [report.sample_list[i] for i in test_idx]

    train_ds = build_tf_dataset(train_samples, config, is_training=True, verifier=verifier)
    val_ds = build_tf_dataset(val_samples, config, is_training=False, verifier=verifier)
    test_ds = build_tf_dataset(test_samples, config, is_training=False, verifier=verifier)

    return train_ds, val_ds, test_ds, report
