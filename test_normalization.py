#!/usr/bin/env python3
"""Test script for dataset normalization."""

from training.dataset_normalizer import (
    normalize_class_name,
    scan_and_normalize_dataset,
    verify_normalization,
)
from pathlib import Path


def test_normalize_class_name():
    """Test the normalize_class_name function."""
    print("=== Testing normalize_class_name ===")

    test_cases = [
        # Basic cases - should strip trailing _N or -N
        ("you", "you"),
        ("you_1", "you"),
        ("you_2", "you"),
        ("you-3", "you"),
        ("you_48", "you"),

        ("hello", "hello"),
        ("hello_1", "hello"),
        ("hello-2", "hello"),
        ("hello_99", "hello"),

        ("data_12", "data"),
        ("data-3", "data"),

        # Compound words - should NOT be destroyed
        ("thank_you", "thank_you"),
        ("thank_you_12", "thank_you"),

        ("good_morning", "good_morning"),
        ("good_morning_4", "good_morning"),

        ("please_stop", "please_stop"),
        ("please_stop_99", "please_stop"),

        # Edge cases - internal numbers should stay
        ("data2", "data2"),
        ("data2_1", "data2"),
        ("hello2world_5", "hello2world"),
    ]

    all_passed = True
    for input_name, expected in test_cases:
        result = normalize_class_name(input_name)
        status = "✓" if result == expected else "✗"
        if result != expected:
            all_passed = False
        print(f"  {status} {input_name!r:20} -> {result!r:20} (expected: {expected!r})")

    return all_passed


def test_scan_dataset():
    """Test scanning the actual dataset."""
    print("\n=== Scanning actual dataset ===")
    dataset_path = Path("dataset")
    if not dataset_path.exists():
        print(f"  Dataset path {dataset_path} does not exist!")
        return False

    class_map, class_names = scan_and_normalize_dataset(dataset_path)
    print(f"Found {len(class_names)} normalized classes")

    # Show first 15 classes
    for name in class_names[:15]:
        info = class_map[name]
        print(f"  {name:20} | Recordings: {info.recording_count:3d} | Frames: {info.total_frames:5d} | Sequences: {info.total_sequences:3d}")

    if len(class_names) > 15:
        print(f"  ... and {len(class_names) - 15} more classes")

    return True


if __name__ == "__main__":
    ok1 = test_normalize_class_name()
    ok2 = test_scan_dataset()

    print("\n=== Full Verification ===")
    verify_normalization(Path("dataset"))

    if ok1 and ok2:
        print("\n✓ All tests passed!")
    else:
        print("\n✗ Some tests failed!")
        exit(1)