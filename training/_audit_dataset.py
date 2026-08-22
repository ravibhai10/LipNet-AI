"""Quick dataset audit: samples + frame counts per class (no reports)."""
from pathlib import Path

d = Path("dataset")
for p in sorted(x for x in d.iterdir() if x.is_dir()):
    if p.name.startswith("_") or p.name == "rejected":
        continue
    samples = sorted(p.glob("sample_*"))
    legacy = sorted(p.glob("*_frame_*.jpg"))
    n_samples = len(samples)
    n_legacy = len(legacy)
    # frame counts for a few samples
    counts = []
    for sd in samples[:5]:
        counts.append(len(list(sd.glob("*.jpg"))))
    print(f"{p.name}: {n_samples} samples (frames {counts}) | {n_legacy} legacy frames")