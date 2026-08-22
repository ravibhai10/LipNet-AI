#!/usr/bin/env python3
"""Generate publication-quality XAI visualisations for the LipNet model.

Outputs (saved to ``reports/``):
  xai_gradcam.png          — GradCAM Original | Heatmap | Overlay
  xai_scorecam.png         — ScoreCAM Original | Heatmap | Overlay
  xai_feature_maps_b1.png  — Block 1 feature maps
  xai_feature_maps_b2.png  — Block 2 feature maps
  xai_feature_maps_b3.png  — Block 3 feature maps
  xai_comparison.png       — GradCAM vs ScoreCAM side-by-side

Usage:
    python test_xai.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))

from modelutil import load_model
from xai_visualization import (
    XAIVisualizer,
    BLOCK_NAMES,
    render_gradcam,
    render_scorecam,
    render_feature_maps,
    render_xai_comparison,
)


REPORTS_DIR = Path(__file__).resolve().parent / "reports"
REPORTS_DIR.mkdir(exist_ok=True)


def _load_sample_frames() -> np.ndarray:
    """Load real GRID frames or generate synthetic ones."""
    data_dir = Path("data/s1")
    if data_dir.exists():
        samples = sorted(data_dir.glob("*.mpg"))[:1]
        if samples:
            import cv2
            cap = cv2.VideoCapture(str(samples[0]))
            frames = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                resized = cv2.resize(gray, (140, 46))
                frames.append(resized)
            cap.release()
            if len(frames) >= 75:
                indices = np.linspace(0, len(frames) - 1, 75, dtype=int)
                frames = [frames[i] for i in indices]
                return np.array(frames, dtype=np.float32) / 255.0

    # Synthetic: smooth gradient pattern that resembles mouth movement
    print("  (Using synthetic frames — no GRID data found)")
    frames = np.zeros((75, 46, 140), dtype=np.float32)
    for t in range(75):
        # Simulate mouth opening/closing
        phase = t / 75.0 * 2 * np.pi
        y_center = 23 + int(4 * np.sin(phase))
        x_center = 70 + int(10 * np.cos(phase * 0.7))
        for y in range(46):
            for x in range(140):
                dy = (y - y_center) / 12.0
                dx = (x - x_center) / 30.0
                r = np.sqrt(dx * dx + dy * dy)
                frames[t, y, x] = np.exp(-r * r * 0.5) * (0.5 + 0.5 * np.sin(phase))
    return frames


def main() -> None:
    print("Loading LipNet model...")
    model = load_model()
    viz = XAIVisualizer(model)

    print("Loading sample frames...")
    frames_np = _load_sample_frames()
    frames_tf = tf.constant(frames_np[..., np.newaxis], dtype=tf.float32)
    print(f"  Frames: {frames_np.shape}")

    # ── GradCAM ──
    print("Computing GradCAM...")
    gradcam_hm, gradcam_scores = viz.gradcam(frames_tf, target_size=(46, 140))
    fig = render_gradcam(frames_np, gradcam_hm, gradcam_scores,
                         title="LipNet GradCAM — Character Class Attribution",
                         save_path=str(REPORTS_DIR / "xai_gradcam.png"),
                         max_frames=8)
    print(f"  Saved: reports/xai_gradcam.png")
    import matplotlib.pyplot as plt
    plt.close(fig)

    # ── ScoreCAM ──
    print("Computing ScoreCAM (this may take a minute)...")
    scorecam_hm, scorecam_scores = viz.scorecam(frames_tf, top_k=12,
                                                 target_size=(46, 140))
    fig = render_scorecam(frames_np, scorecam_hm, scorecam_scores,
                          title="LipNet ScoreCAM — Channel-Weighted Attribution",
                          save_path=str(REPORTS_DIR / "xai_scorecam.png"),
                          max_frames=8)
    print(f"  Saved: reports/xai_scorecam.png")
    plt.close(fig)

    # ── Feature maps ──
    for block_idx in range(3):
        print(f"Extracting feature maps — {BLOCK_NAMES[block_idx]}...")
        maps, ch_scores = viz.feature_maps(frames_tf, block=block_idx, top_k=16)
        fig = render_feature_maps(
            frames_np, maps, ch_scores,
            block_name=BLOCK_NAMES[block_idx],
            save_path=str(REPORTS_DIR / f"xai_feature_maps_b{block_idx + 1}.png"),
            max_channels=16, max_frames=6,
        )
        print(f"  Saved: reports/xai_feature_maps_b{block_idx + 1}.png")
        plt.close(fig)

    # ── Combined comparison ──
    print("Rendering GradCAM vs ScoreCAM comparison...")
    fig = render_xai_comparison(
        frames_np, gradcam_hm, gradcam_scores,
        scorecam_hm, scorecam_scores,
        save_path=str(REPORTS_DIR / "xai_comparison.png"),
        max_frames=6,
    )
    print(f"  Saved: reports/xai_comparison.png")
    plt.close(fig)

    print()
    print("=" * 60)
    print("  XAI VISUALISATION COMPLETE")
    print("=" * 60)
    print(f"  Output directory: {REPORTS_DIR}")
    print("  Files generated:")
    for p in sorted(REPORTS_DIR.glob("xai_*.png")):
        size_kb = p.stat().st_size / 1024
        print(f"    {p.name:35s} {size_kb:6.0f} KB")
    print("=" * 60)


if __name__ == "__main__":
    main()
