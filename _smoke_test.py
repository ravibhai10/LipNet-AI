"""Temporary smoke test for the Phase1/2/3 edits (deleted after verification)."""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

failures = []


def check(name, cond, detail=""):
    status = "ok" if cond else "FAIL"
    print(f"[{status}] {name} {detail}")
    if not cond:
        failures.append(name)


# ---- 1. _merge_runs correctness (vectorized) vs brute force ----
from pipeline.speech_segments import _merge_runs as merge_speech
from pipeline.temporal_ingest import _merge_runs as merge_temporal

def brute(active, gap, n):
    if n == 0 or not any(active):
        return []
    expanded = list(active)
    idx = [i for i, v in enumerate(active) if v]
    for i in range(n):
        if not active[i]:
            left = [j for j in idx if j <= i]
            right = [j for j in idx if j >= i]
            d_left = i - left[-1] if left else n + 1
            d_right = right[0] - i if right else n + 1
            if min(d_left, d_right) <= gap:
                expanded[i] = True
    runs, start = [], None
    for i in range(n):
        if expanded[i]:
            if start is None:
                start = i
        elif start is not None:
            runs.append((start, i - 1)); start = None
    if start is not None:
        runs.append((start, n - 1))
    return runs

rng = random.Random(0)
ok = True
for trial in range(300):
    n = rng.randint(1, 40)
    gap = rng.randint(0, 5)
    active = [rng.random() < 0.4 for _ in range(n)]
    import numpy as np
    active_np = np.array(active, dtype=bool)
    ref = brute(active, gap, n)
    got = merge_speech(active_np, gap, n)
    got_t = merge_temporal(active_np, gap, n)
    if got != ref or got_t != ref:
        ok = False
        print("   mismatch trial", trial, "active=", active, "gap=", gap,
              "ref=", ref, "got=", got, "got_t=", got_t)
        break
check("merge_runs vectorized == brute force", ok)

# ---- 2. _stratify_by_source correctness ----
from training.sequence_pipeline import _stratify_by_source

def split_ok(labels, sources, n_val, n_test, seed):
    train, val, test = _stratify_by_source(labels, sources, n_val, n_test, seed)
    all_idx = train + val + test
    # no duplicates / no missing
    if sorted(all_idx) != sorted(range(len(labels))):
        return "overlap/missing"
    # whole source groups stay together
    src_of = {i: sources[i] for i in range(len(labels))}
    for bucket in (train, val, test):
        by_src = {}
        for i in bucket:
            by_src.setdefault(src_of[i], set()).add(labels[i])
        for s, labs in by_src.items():
            if len(labs) > 1:
                return f"recording {s} split across label groups"
    # non-empty splits
    if n_val and not val:
        return "val empty"
    if n_test and not test:
        return "test empty"
    if not train:
        return "train empty"
    return None

for seed in range(20):
    for n in range(3, 8):
        labels = [random.Random(seed * 100 + n).randint(0, 2) for _ in range(n)]
        sources = [f"s{i // 2}" for i in range(n)]  # some recordings span 2 clips
        for nv, nt in [(1, 1), (2, 1), (2, 2)]:
            err = split_ok(labels, sources, nv, nt, seed)
            if err:
                check(f"stratify n={n} nv={nv} nt={nt} seed={seed}", False, err)
                ok = False
                break
check("stratify_by_source small-dataset invariants", ok)

# ---- 3. _dataset_fingerprint changes when files change ----
import tempfile
import numpy as np
import cv2
from training.sequence_pipeline import _dataset_fingerprint

with tempfile.TemporaryDirectory() as td:
    d = Path(td)
    a, b = d / "a.jpg", d / "b.jpg"
    cv2.imwrite(str(a), np.zeros((46, 140), np.uint8))
    cv2.imwrite(str(b), np.full((46, 140), 255, np.uint8))
    f1 = _dataset_fingerprint([[a], [b]])
    cv2.imwrite(str(b), np.zeros((46, 140), np.uint8))  # modify b
    f2 = _dataset_fingerprint([[a], [b]])
    c = d / "c.jpg"
    cv2.imwrite(str(c), np.zeros((46, 140), np.uint8))
    f3 = _dataset_fingerprint([[a], [b], [c]])
    check("fingerprint changes on file replace", f1 != f2)
    check("fingerprint changes on new file", f2 != f3)

# ---- 4. sequence_input_from_frames pad semantics ----
from app.sequence_prediction import sequence_input_from_frames
import numpy as np
frame = np.full((46, 140), 128, dtype=np.uint8)
x = sequence_input_from_frames([frame] * 3, max_len=5)
check("input shape (1,5,46,140,1)", x.shape == (1, 5, 46, 140, 1))
check("real frames normalized ~0.502", abs(float(x[0, 0, 0, 0, 0]) - 128 / 255.0) < 1e-3)
check("pad sentinel -1.0 at tail", float(x[0, 4, 10, 10, 0]) == -1.0)
check("real frames not padded", float(x[0, 2, 10, 10, 0]) == 128 / 255.0)

# ---- 5. _next_epoch parsing ----
from training.sequence_pipeline import _next_epoch
with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "training_log.csv"
    p.write_text("epoch,loss,val_loss,val_sparse_categorical_accuracy\n0,1.2,1.3,0.4\n1,1.0,1.1,0.5\n", encoding="utf-8")
    check("next_epoch = last+1", _next_epoch(p) == 2)
    check("next_epoch empty file = 0", _next_epoch(Path(td) / "missing.csv") == 0)

print()
if failures:
    print("FAILURES:", failures)
    sys.exit(1)
print("ALL CHECKS PASSED")
