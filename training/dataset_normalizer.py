"""Dataset normalization — merge recording folders into canonical classes.

This module provides a unified scanner that:
1. Parses folder names and extracts the base class name by removing
   only the LAST numeric suffix (e.g., "you_1" → "you", "thank_you_12" → "thank_you")
2. Merges all recording folders belonging to the same class internally
3. Preserves recording metadata (recording_id, session, frame_index) for sequence training
4. Never destroys words containing underscores like "thank_you", "good_morning"
5. Works automatically — no manual folder rename/move required
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Set

from training.utils import log

# Regex to match trailing numeric suffix (with optional underscore or dash)
# Matches: _1, _12, -3, _48, etc. at the END of the string
TRAILING_NUMERIC_SUFFIX = re.compile(r"[_-](\d+)$")


def normalize_class_name(folder_name: str) -> str:
    """Extract the base class name by removing only the last numeric suffix.

    Examples:
        "you" → "you"
        "you_1" → "you"
        "you_2" → "you"
        "you-3" → "you"
        "you_48" → "you"
        "hello" → "hello"
        "hello_1" → "hello"
        "hello-2" → "hello"
        "hello_99" → "hello"
        "data_12" → "data"
        "data-3" → "data"
        "thank_you" → "thank_you"  (NO change - not a numeric suffix)
        "thank_you_12" → "thank_you"
        "good_morning" → "good_morning"  (NO change)
        "good_morning_4" → "good_morning"
        "please_stop" → "please_stop"  (NO change)
        "please_stop_99" → "please_stop"

    The function ONLY removes a trailing _N or -N where N is digits.
    It does NOT remove internal numbers (e.g., "data2" stays "data2").
    """
    if not folder_name:
        return folder_name

    # Check if the folder name ends with _N or -N where N is digits
    match = TRAILING_NUMERIC_SUFFIX.search(folder_name)
    if match:
        # Remove only the trailing _N or -N
        return folder_name[: match.start()]

    return folder_name


@dataclass
class RecordingInfo:
    """Information about a single recording session (one folder)."""
    recording_id: str          # Original folder name (e.g., "you_1", "hello_5")
    class_name: str            # Normalized class name (e.g., "you", "hello")
    frame_paths: List[Path]    # All frame image paths in this recording
    frame_count: int
    # Optional: source video info if available
    source_video: Optional[str] = None


@dataclass
class NormalizedClassInfo:
    """Aggregated info for a normalized class."""
    class_name: str
    recordings: List[RecordingInfo] = field(default_factory=list)
    total_frames: int = 0
    total_sequences: int = 0  # Number of recordings (each recording = one sequence)

    def add_recording(self, recording: RecordingInfo) -> None:
        self.recordings.append(recording)
        self.total_frames += recording.frame_count
        self.total_sequences += 1

    @property
    def recording_count(self) -> int:
        return len(self.recordings)


def scan_and_normalize_dataset(
    dataset_path: Path,
    *,
    image_extensions: Optional[Set[str]] = None,
    frame_sort_key: Optional[callable] = None,
) -> Tuple[Dict[str, NormalizedClassInfo], List[str]]:
    """Scan dataset folders and normalize them into canonical classes.

    Args:
        dataset_path: Root dataset directory (e.g., "dataset/")
        image_extensions: Valid image extensions (default: {".jpg", ".jpeg", ".png", ".bmp"})
        frame_sort_key: Optional function to sort frames within a recording

    Returns:
        Tuple of (class_map, class_names_sorted)
        - class_map: Dict mapping normalized class_name → NormalizedClassInfo
        - class_names_sorted: List of class names in sorted order
    """
    if image_extensions is None:
        image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {dataset_path}")

    class_map: Dict[str, NormalizedClassInfo] = {}

    # First pass: collect all recording folders and group by normalized class
    recording_folders: List[Path] = [
        p for p in dataset_path.iterdir()
        if p.is_dir() and not p.name.startswith("_") and p.name != "rejected"
    ]

    log.info("Found %d recording folders in dataset", len(recording_folders))

    for rec_folder in sorted(recording_folders, key=lambda p: p.name):
        # Find all image files in this recording folder
        frame_files = [
            p for p in rec_folder.iterdir()
            if p.is_file() and p.suffix.lower() in image_extensions
        ]

        if not frame_files:
            log.debug("Skipping empty recording folder: %s", rec_folder.name)
            continue

        # Sort frames if sort key provided
        if frame_sort_key:
            frame_files.sort(key=frame_sort_key)
        else:
            frame_files.sort(key=lambda p: p.name)

        # Normalize the class name
        class_name = normalize_class_name(rec_folder.name)

        # Create recording info
        recording = RecordingInfo(
            recording_id=rec_folder.name,
            class_name=class_name,
            frame_paths=frame_files,
            frame_count=len(frame_files),
        )

        # Add to class map
        if class_name not in class_map:
            class_map[class_name] = NormalizedClassInfo(class_name=class_name)
        class_map[class_name].add_recording(recording)

    # Sort class names for consistent ordering
    class_names_sorted = sorted(class_map.keys())

    # Log statistics
    log.info("=== Dataset Normalization Summary ===")
    log.info("Original folders: %d", len(recording_folders))
    log.info("Normalized classes: %d", len(class_map))
    for class_name in class_names_sorted:
        info = class_map[class_name]
        log.info(
            "  Class: %-20s | Recordings: %3d | Frames: %5d | Sequences: %3d",
            class_name, info.recording_count, info.total_frames, info.total_sequences
        )

    return class_map, class_names_sorted


def build_clips_from_normalized(
    class_map: Dict[str, NormalizedClassInfo],
    class_names: List[str],
) -> Tuple[List[List[Path]], List[int], List[str], List[str]]:
    """Build clips, labels, and sources from normalized class map.

    This is the sequence-training entry point. Each recording becomes one clip.
    Recordings from the same class are NEVER mixed — each stays as a separate
    sequence (clip) because they are different speaking sessions.

    Returns:
        Tuple of (clips, labels, label_names, sources)
        - clips: List of frame-path lists (one per recording)
        - labels: Numeric label per clip
        - label_names: List of class names (index = label)
        - sources: Recording ID per clip (for recording-aware splitting)
    """
    clips: List[List[Path]] = []
    labels: List[int] = []
    sources: List[str] = []

    for label_idx, class_name in enumerate(class_names):
        class_info = class_map[class_name]
        for recording in class_info.recordings:
            clips.append(recording.frame_paths)
            labels.append(label_idx)
            sources.append(recording.recording_id)

    if not clips:
        raise ValueError("No clips found after normalization")

    return clips, labels, class_names, sources


def build_flat_dataset_from_normalized(
    class_map: Dict[str, NormalizedClassInfo],
    class_names: List[str],
) -> Tuple[List[Path], List[int], List[str]]:
    """Build flat (per-frame) dataset from normalized class map.

    Used by 2D CNN training where each frame is an independent sample.
    All frames from all recordings of a class get the same label.

    Returns:
        Tuple of (file_paths, numeric_labels, label_names)
    """
    file_paths: List[Path] = []
    numeric_labels: List[int] = []

    for label_idx, class_name in enumerate(class_names):
        class_info = class_map[class_name]
        for recording in class_info.recordings:
            for frame_path in recording.frame_paths:
                file_paths.append(frame_path)
                numeric_labels.append(label_idx)

    return file_paths, numeric_labels, class_names


def verify_normalization(dataset_path: Path) -> None:
    """Print verification report showing original → normalized mapping."""
    class_map, class_names = scan_and_normalize_dataset(dataset_path)

    print("\n=== Normalization Verification ===")
    print(f"{'Original Folder':<30} {'Normalized Class':<20} {'Recordings':>10} {'Frames':>8} {'Sequences':>10}")
    print("-" * 80)

    # Collect all original folders for each class
    for class_name in class_names:
        info = class_map[class_name]
        original_folders = [r.recording_id for r in info.recordings]

        # Print first folder on the class line, rest indented
        if original_folders:
            print(f"{original_folders[0]:<30} {class_name:<20} {info.recording_count:>10} {info.total_frames:>8} {info.total_sequences:>10}")
            for folder in original_folders[1:]:
                print(f"{folder:<30} {'':<20} {'':>10} {'':>8} {'':>10}")
        else:
            print(f"{'':<30} {class_name:<20} {info.recording_count:>10} {info.total_frames:>8} {info.total_sequences:>10}")

    total_recordings = sum(info.recording_count for info in class_map.values())
    total_frames = sum(info.total_frames for info in class_map.values())
    total_sequences = sum(info.total_sequences for info in class_map.values())

    print("-" * 80)
    print(f"{'TOTAL':<30} {len(class_names):<20} {total_recordings:>10} {total_frames:>8} {total_sequences:>10}")