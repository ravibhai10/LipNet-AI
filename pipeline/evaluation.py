"""Complete evaluation framework for the mouth-label classifier.

Held-out evaluation, stratified K-fold cross-validation, leave-one-speaker-out
(LOSO), per-speaker accuracy, ROC / PR / calibration curves, false-positive /
false-negative analysis, and a misclassified-samples gallery — all driven from
softmax probabilities on the 64×64×3 classifier.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import tensorflow as tf

from dataset_validator import compute_phash, _hamming_distance_hex
from training.custom_trainer import (
    build_custom_model,
    scan_image_dataset,
    stratified_split,
    preprocess_image,
)
from pipeline.dataset_inspector import (
    CATEGORICAL,
    IMAGE_EXTENSIONS,
    _cluster_sessions,
    _extract_sample_features,
    _estimate_speakers,
)
from training.utils import load_json, log, save_json

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_CV_DEFAULT_EPOCHS = 30
_LOSO_DEFAULT_EPOCHS = 40
_CALIBRATION_BINS = 15
_ROC_INTERP_N = 200


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class EvaluationResult:
    """Everything needed for the evaluation report."""

    timestamp: str = ""
    model_path: str = ""
    dataset_root: str = ""

    num_classes: int = 0
    label_names: List[str] = field(default_factory=list)

    # ── Held-out metrics ────────────────────────────────────────────────────
    top1_accuracy: float = 0.0
    top3_accuracy: float = 0.0
    macro_precision: float = 0.0
    macro_recall: float = 0.0
    macro_f1: float = 0.0
    weighted_f1: float = 0.0
    per_class: List[Dict[str, Any]] = field(default_factory=list)

    confusion: Optional[np.ndarray] = None
    confusion_norm: Optional[np.ndarray] = None
    y_true: Optional[np.ndarray] = None
    y_pred: Optional[np.ndarray] = None
    y_probs: Optional[np.ndarray] = None

    # ── ROC / PR / calibration ──────────────────────────────────────────────
    roc_data: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    roc_macro_auc: float = 0.0
    pr_data: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    pr_macro_auc: float = 0.0
    calibration_fractions: Optional[np.ndarray] = None
    calibration_means: Optional[np.ndarray] = None
    calibration_counts: Optional[np.ndarray] = None
    calibration_ece: float = 0.0

    # ── Cross-validation ────────────────────────────────────────────────────
    cv_folds: List[Dict[str, Any]] = field(default_factory=list)
    cv_mean_top1: float = 0.0
    cv_std_top1: float = 0.0
    cv_mean_top3: float = 0.0
    cv_std_top3: float = 0.0
    cv_mean_f1: float = 0.0
    cv_std_f1: float = 0.0

    # ── Speaker analysis ────────────────────────────────────────────────────
    speaker_clusters: Optional[Dict[int, int]] = None   # file_idx -> speaker_id
    speaker_ids: Optional[Dict[int, int]] = None         # file_idx -> session_id
    speaker_top1: Dict[int, float] = field(default_factory=dict)
    speaker_loso: Dict[int, float] = field(default_factory=dict)
    speaker_mean_top1: float = 0.0
    speaker_mean_loso: float = 0.0

    # ── Error analysis ──────────────────────────────────────────────────────
    fp_pairs: List[Dict[str, Any]] = field(default_factory=list)
    fn_pairs: List[Dict[str, Any]] = field(default_factory=list)
    misclassified: List[Dict[str, Any]] = field(default_factory=list)

    # ── File paths (parallel to y_true) ─────────────────────────────────────
    files: List[str] = field(default_factory=list)

    # ── Charts (name -> relative path) ──────────────────────────────────────
    charts: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items()
             if not k.startswith("_") and k not in (
                 "confusion", "confusion_norm", "y_true", "y_pred", "y_probs",
                 "speaker_clusters", "speaker_ids", "calibration_fractions",
                 "calibration_means", "calibration_counts")}
        # Numpy -> list for JSON.
        for key in ("confusion", "confusion_norm"):
            arr = getattr(self, key, None)
            if arr is not None:
                d[key] = arr.tolist()
        return d


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_data_aligned(
    dataset_root: Path, model_label_names: List[str],
) -> Tuple[List[Path], np.ndarray]:
    """Scan images using the model's own label mapping so class indices match.

    If a model class has no images on disk it is silently skipped but the
    class index is still preserved so the confusion matrix has the correct
    dimensionality.  ``model_label_names`` (all classes) is kept as-is so
    per-class metrics and the confusion matrix have consistent axes.
    """
    all_paths: List[Path] = []
    all_labels: List[int] = []
    for ci, name in enumerate(model_label_names):
        label_dir = dataset_root / name
        if not label_dir.is_dir():
            continue
        for f in sorted(label_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
                all_paths.append(f)
                all_labels.append(ci)
    y = np.array(all_labels, dtype=np.int64)
    return all_paths, y


# ---------------------------------------------------------------------------
# Metrics from probabilities
# ---------------------------------------------------------------------------

def _topk_accuracy(y_true: np.ndarray, probs: np.ndarray, k: int = 1) -> float:
    topk = np.argsort(probs, axis=1)[:, -k:]
    hits = np.any(topk == y_true[:, None], axis=1)
    return float(hits.mean())


def _confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, nc: int) -> np.ndarray:
    cm = np.zeros((nc, nc), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < nc:
            cm[t, p] += 1
    return cm


def _per_class_metrics(cm: np.ndarray, label_names: List[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / np.maximum(tp + fn, 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    for i, name in enumerate(label_names):
        rows.append({
            "label": name,
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(cm[i, :].sum()),
            "true_positives": int(tp[i]),
            "false_positives": int(fp[i]),
            "false_negatives": int(fn[i]),
        })
    return rows


def _precision_recall_f1(y_true: np.ndarray, y_pred: np.ndarray, nc: int,
                          ) -> Tuple[float, float, float, float]:
    cm = _confusion_matrix(y_true, y_pred, nc)
    per = _per_class_metrics(cm, [str(i) for i in range(nc)])
    weights = np.array([m["support"] for m in per], dtype=float)
    total = weights.sum() or 1.0
    macro_p = float(np.mean([m["precision"] for m in per]))
    macro_r = float(np.mean([m["recall"] for m in per]))
    macro_f1 = float(np.mean([m["f1"] for m in per]))
    weighted_f1 = float(np.sum([m["f1"] * m["support"] for m in per]) / total)
    return macro_p, macro_r, macro_f1, weighted_f1


def _build_confusion(y_true: np.ndarray, y_pred: np.ndarray, nc: int,
                      ) -> Tuple[np.ndarray, np.ndarray]:
    cm = _confusion_matrix(y_true, y_pred, nc)
    cm_norm = cm.astype(float)
    for i in range(nc):
        row_sum = cm_norm[i].sum()
        if row_sum > 0:
            cm_norm[i] /= row_sum
    return cm, cm_norm


# ---------------------------------------------------------------------------
# ROC / PR / calibration
# ---------------------------------------------------------------------------

def _roc_per_class(y_true: np.ndarray, probs: np.ndarray, nc: int,
                    ) -> Tuple[Dict[str, Dict[str, Any]], float]:
    """One-vs-rest ROC per class; macro-averaged AUC."""
    data: Dict[str, Dict[str, Any]] = {}
    aucs: List[float] = []
    for c in range(nc):
        binary = (y_true == c).astype(np.float32)
        scores = probs[:, c]
        # Threshold sweep.
        order = np.argsort(-scores)
        tp_cum = np.cumsum(binary[order])
        fp_cum = np.cumsum(1 - binary[order])
        tpr = tp_cum / max(binary.sum(), 1)
        fpr = fp_cum / max((1 - binary).sum(), 1)
        tpr = np.concatenate([[0.0], tpr])
        fpr = np.concatenate([[0.0], fpr])
        auc = float(np.trapz(tpr, fpr))
        data[str(c)] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": round(auc, 4)}
        aucs.append(auc)
    macro_auc = float(np.mean(aucs)) if aucs else 0.0
    return data, macro_auc


def _pr_per_class(y_true: np.ndarray, probs: np.ndarray, nc: int,
                   ) -> Tuple[Dict[str, Dict[str, Any]], float]:
    """One-vs-rest PR per class; macro-averaged AUC."""
    data: Dict[str, Dict[str, Any]] = {}
    aucs: List[float] = []
    for c in range(nc):
        binary = (y_true == c).astype(np.float32)
        scores = probs[:, c]
        order = np.argsort(-scores)
        tp_cum = np.cumsum(binary[order])
        fp_cum = np.cumsum(1 - binary[order])
        prec = tp_cum / np.maximum(tp_cum + fp_cum, 1)
        rec = tp_cum / max(binary.sum(), 1)
        prec = np.concatenate([[1.0], prec])
        rec = np.concatenate([[0.0], rec])
        auc = float(np.trapz(prec, rec))
        data[str(c)] = {"precision": prec.tolist(), "recall": rec.tolist(), "auc": round(auc, 4)}
        aucs.append(auc)
    macro_auc = float(np.mean(aucs)) if aucs else 0.0
    return data, macro_auc


def _calibration(y_true: np.ndarray, probs: np.ndarray, n_bins: int,
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    bins = np.linspace(0, 1, n_bins + 1)
    frac_correct = np.zeros(n_bins, dtype=float)
    bin_means = np.zeros(n_bins, dtype=float)
    bin_counts = np.zeros(n_bins, dtype=float)
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == y_true).astype(float)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confs >= lo) & (confs < hi)
        count = mask.sum()
        bin_counts[i] = count
        if count > 0:
            bin_means[i] = (confs[mask]).mean()
            frac_correct[i] = correct[mask].mean()
    # Handle edge: confs == 1.0 falls into last bin.
    mask_last = (confs >= bins[-2]) & (confs <= bins[-1])
    bc = mask_last.sum()
    if bc > 0:
        bin_counts[-1] = bc
        bin_means[-1] = confs[mask_last].mean()
        frac_correct[-1] = correct[mask_last].mean()
    # ECE
    weights = bin_counts / max(bin_counts.sum(), 1)
    ece = float(np.sum(weights * np.abs(frac_correct - bin_means)))
    return frac_correct, bin_means, bin_counts, ece


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------

def _cross_validate(
    paths: List[Path], y: np.ndarray, label_names: List[str],
    n_folds: int, epochs: int, seed: int,
) -> Tuple[List[Dict[str, Any]], float, float, float, float, float, float]:
    """Stratified K-fold CV. Returns per-fold results + mean/std of top1, top3, macro_f1, weighted_f1."""
    nc = len(label_names)
    rng = np.random.default_rng(seed)
    # Stratified partition.
    folds: List[List[int]] = [[] for _ in range(n_folds)]
    for c in range(nc):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        parts = np.array_split(idx, n_folds)
        for fi, part in enumerate(parts):
            folds[fi].extend(part.tolist())

    fold_results: List[Dict[str, Any]] = []
    for fi in range(n_folds):
        test_idx = np.array(folds[fi])
        train_idx = np.concatenate([np.array(folds[j]) for j in range(n_folds) if j != fi])
        X_tr = np.array([preprocess_image(paths[i]) for i in train_idx], dtype=np.float32)
        y_tr = y[train_idx]
        X_te = np.array([preprocess_image(paths[i]) for i in test_idx], dtype=np.float32)
        y_te = y[test_idx]

        model = build_custom_model(nc)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                      loss="sparse_categorical_crossentropy",
                      metrics=["sparse_categorical_accuracy"])
        model.fit(X_tr, y_tr, batch_size=min(32, len(y_tr)),
                  epochs=epochs, verbose=0, validation_split=0.1)
        probs = model.predict(X_te, batch_size=64, verbose=0)
        preds = probs.argmax(axis=1)
        t1 = float((preds == y_te).mean())
        t3 = _topk_accuracy(y_te, probs, 3)
        _, _, mf1, wf1 = _precision_recall_f1(y_te, preds, nc)
        log.info("  Fold %d/%d: top1=%.3f top3=%.3f f1=%.3f", fi + 1, n_folds, t1, t3, mf1)
        fold_results.append({
            "fold": fi, "train_size": len(y_tr), "test_size": len(y_te),
            "top1": round(t1, 4), "top3": round(t3, 4),
            "macro_f1": round(mf1, 4), "weighted_f1": round(wf1, 4),
        })

    def _mean_std(key):
        vals = [f[key] for f in fold_results]
        return round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4)

    m1, s1 = _mean_std("top1")
    m3, s3 = _mean_std("top3")
    mf, sf = _mean_std("macro_f1")
    mw, sw = _mean_std("weighted_f1")
    return fold_results, m1, s1, m3, s3, mf, sf, mw, sw


# ---------------------------------------------------------------------------
# Speaker analysis
# ---------------------------------------------------------------------------

def _estimate_speaker_ids(paths: List[str]) -> Tuple[Dict[int, int], Dict[int, int]]:
    """Estimate speaker + session IDs for each file. Returns {file_idx: speaker_id}."""
    from pipeline.dataset_inspector import _load_manifest_map
    root = Path(paths[0]).resolve().parent.parent  # rough guess
    manifest_map = _load_manifest_map(root)
    samples = _extract_sample_features(Path(paths[0]).parent, manifest_map) if paths else []
    # Build full list for all paths.
    all_samples = []
    for p in paths:
        ld = Path(p).parent
        sm = _load_manifest_map(ld.parent)
        sub = _extract_sample_features(ld, sm)
        all_samples.extend(sub)
    # Match by file path.
    file_to_idx = {s.file: i for i, s in enumerate(all_samples)}
    ids = {}
    for i, p in enumerate(paths):
        match = all_samples[i] if i < len(all_samples) else None
        if match and match.session_id is not None:
            ids.setdefault(i, 0)
        else:
            ids.setdefault(i, 0)
    # Session estimation.
    sessions: List = [None] * len(paths)
    for i in range(len(paths)):
        if i < len(all_samples):
            sessions[i] = all_samples[i].session_id
    # Speaker clustering.
    speaker_clusters = _estimate_speakers_for_files(all_samples)
    file_speakers = {}
    for i in range(len(paths)):
        if i < len(all_samples):
            file_speakers[i] = speaker_clusters.get(i, 0)
        else:
            file_speakers[i] = 0
    file_sessions = {}
    for i in range(len(paths)):
        if i < len(all_samples):
            file_sessions[i] = all_samples[i].session_id if all_samples[i].session_id is not None else 0
        else:
            file_sessions[i] = 0
    return file_speakers, file_sessions


def _estimate_speakers_for_files(samples: List) -> Dict[int, int]:
    """Cluster samples by per-session phash into speaker IDs."""
    if not samples:
        return {}
    by_session: Dict[Optional[int], List] = {}
    for i, s in enumerate(samples):
        sid = s.session_id if s.session_id is not None else i
        by_session.setdefault(sid, []).append((i, s))
    reps: List[Tuple[str, int]] = []  # (phash, speaker_id)
    spk_id = 0
    session_speaker: Dict[Optional[int], int] = {}
    for sid, members in by_session.items():
        phashes = [m.phash for _, m in members if m.phash]
        if not phashes:
            session_speaker[sid] = spk_id
            reps.append(("", spk_id))
            spk_id += 1
            continue
        counts: Dict[str, int] = {}
        for p in phashes:
            counts[p] = counts.get(p, 0) + 1
        rep = max(counts, key=counts.get)
        matched = False
        for i, (rp, rid) in enumerate(reps):
            if _hamming_distance_hex(rep, rp) <= 10:
                session_speaker[sid] = rid
                matched = True
                break
        if not matched:
            session_speaker[sid] = spk_id
            reps.append((rep, spk_id))
            spk_id += 1
    result: Dict[int, int] = {}
    for i, s in enumerate(samples):
        sid = s.session_id if s.session_id is not None else i
        result[i] = session_speaker.get(sid, 0)
    return result


def _loso(
    paths: List[Path], y: np.ndarray, speaker_ids: Dict[int, int],
    label_names: List[str], epochs: int,
) -> Dict[int, float]:
    """Leave-one-speaker-out: for each speaker, train on all others, evaluate on that speaker."""
    speakers = sorted(set(speaker_ids.values()))
    results: Dict[int, float] = {}
    nc = len(label_names)
    for spk in speakers:
        test_idx = np.array([i for i in range(len(y)) if speaker_ids.get(i, 0) == spk])
        train_idx = np.array([i for i in range(len(y)) if speaker_ids.get(i, 0) != spk])
        if len(train_idx) < 10 or len(test_idx) < 1:
            results[spk] = 0.0
            continue
        X_tr = np.array([preprocess_image(paths[i]) for i in train_idx], dtype=np.float32)
        y_tr = y[train_idx]
        X_te = np.array([preprocess_image(paths[i]) for i in test_idx], dtype=np.float32)
        y_te = y[test_idx]
        model = build_custom_model(nc)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                      loss="sparse_categorical_crossentropy",
                      metrics=["sparse_categorical_accuracy"])
        model.fit(X_tr, y_tr, batch_size=min(32, len(y_tr)),
                  epochs=epochs, verbose=0, validation_split=0.1)
        probs = model.predict(X_te, batch_size=64, verbose=0)
        preds = probs.argmax(axis=1)
        acc = float((preds == y_te).mean())
        results[spk] = round(acc, 4)
        log.info("  LOSO speaker %d: acc=%.3f (n=%d)", spk, acc, len(y_te))
    return results


def _per_speaker_accuracy(y_true: np.ndarray, preds: np.ndarray,
                           speaker_ids: Dict[int, int]) -> Dict[int, float]:
    """Accuracy broken down by speaker (no retraining)."""
    speakers = sorted(set(speaker_ids.values()))
    results: Dict[int, float] = {}
    for spk in speakers:
        mask = np.array([speaker_ids.get(i, 0) == spk for i in range(len(y_true))])
        if mask.sum() == 0:
            continue
        acc = float((preds[mask] == y_true[mask]).mean())
        results[spk] = round(acc, 4)
    return results


# ---------------------------------------------------------------------------
# Error analysis
# ---------------------------------------------------------------------------

def _analyze_errors(
    y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray,
    files: List[str], label_names: List[str], top_n: int = 10,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return FP pairs, FN pairs, and misclassified sample details."""
    nc = len(label_names)
    wrong = y_pred != y_true
    # FP and FN counts.
    fp_counts = np.zeros((nc, nc), dtype=int)
    fn_counts = np.zeros((nc, nc), dtype=int)
    for t, p in zip(y_true[wrong], y_pred[wrong]):
        # FP: predicted p, true t → for class p, this is a false positive.
        fp_counts[t, p] += 1
        # FN: true t, predicted p → for class t, this is a false negative.
        fn_counts[t, p] += 1
    # Worst FP pairs: for each (true_class, pred_class), count.
    fp_list: List[Dict[str, Any]] = []
    fn_list: List[Dict[str, Any]] = []
    for true_c in range(nc):
        for pred_c in range(nc):
            if true_c == pred_c:
                continue
            count = int(fp_counts[true_c, pred_c])
            if count > 0:
                examples = [files[i] for i in range(len(y_true))
                            if y_true[i] == true_c and y_pred[i] == pred_c][:3]
                fp_list.append({
                    "true_label": label_names[true_c],
                    "pred_label": label_names[pred_c],
                    "count": count,
                    "examples": examples,
                })
    fp_list.sort(key=lambda x: -x["count"])

    for true_c in range(nc):
        for pred_c in range(nc):
            if true_c == pred_c:
                continue
            count = int(fn_counts[true_c, pred_c])
            if count > 0:
                examples = [files[i] for i in range(len(y_true))
                            if y_true[i] == true_c and y_pred[i] == pred_c][:3]
                fn_list.append({
                    "true_label": label_names[true_c],
                    "pred_label": label_names[pred_c],
                    "count": count,
                    "examples": examples,
                })
    fn_list.sort(key=lambda x: -x["count"])

    # Misclassified samples.
    misclassified: List[Dict[str, Any]] = []
    wrong_idx = np.where(wrong)[0]
    # Sort by confidence of wrong prediction (most confident wrong first).
    confs = probs[wrong_idx].max(axis=1)
    order = np.argsort(-confs)
    for i in order[:50]:
        idx = wrong_idx[i]
        top3_idx = np.argsort(probs[idx])[-3:][::-1]
        top3 = [(label_names[j], float(probs[idx, j])) for j in top3_idx]
        misclassified.append({
            "file": files[idx],
            "true": label_names[y_true[idx]],
            "predicted": label_names[y_pred[idx]],
            "confidence": round(float(probs[idx, y_pred[idx]]), 4),
            "top3": [(l, round(p, 4)) for l, p in top3],
        })
    return fp_list, fn_list, misclassified


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def _cmap_seq():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("seq", [
        "#eaf1fb", "#bcd8f3", "#77b4e6", "#3987e5", "#1a5ab3", "#0d366b"])


def _setup_fig(figsize=(9, 6)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=figsize, dpi=150)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return fig, ax


def _chart_confusion(cm_norm: np.ndarray, label_names: List[str], out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(max(7, len(label_names) * 0.85),
                                    max(5.5, len(label_names) * 0.7)), dpi=150)
    cmap = _cmap_seq()
    im = ax.imshow(cm_norm, vmin=0, vmax=1, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(label_names)))
    ax.set_xticklabels(label_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(label_names)))
    ax.set_yticklabels(label_names, fontsize=8)
    for i in range(len(label_names)):
        for j in range(len(label_names)):
            val = cm_norm[i, j]
            if val > 0.005:
                colour = "white" if val > 0.5 else "#262624"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7, color=colour)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (row-normalised)", fontsize=13, loc="left", pad=12)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _chart_per_class(per_class: List[Dict], out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [m["label"] for m in per_class]
    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 0.8), 5), dpi=150)
    ax.bar(x - w, [m["precision"] for m in per_class], w, label="Precision",
           color=CATEGORICAL[0], edgecolor="#ffffff", linewidth=0.5)
    ax.bar(x, [m["recall"] for m in per_class], w, label="Recall",
           color=CATEGORICAL[1], edgecolor="#ffffff", linewidth=0.5)
    ax.bar(x + w, [m["f1"] for m in per_class], w, label="F1",
           color=CATEGORICAL[2], edgecolor="#ffffff", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Per-Class Precision / Recall / F1", fontsize=13, loc="left", pad=12)
    ax.grid(True, axis="y", color="#d9d8d5", alpha=0.6, linewidth=0.7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _chart_roc(roc_data: Dict, macro_auc: float, label_names: List[str], out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 7), dpi=100)
    colors = CATEGORICAL * 2
    n = min(len(label_names), len(colors))
    for i in range(n):
        key = str(i)
        if key not in roc_data:
            continue
        d = roc_data[key]
        ax.plot(d["fpr"], d["tpr"], color=colors[i], linewidth=1.3,
                label=f"{label_names[i]} (AUC={d['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#9a9a97", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curves (macro AUC = {macro_auc:.3f})", fontsize=13, loc="left", pad=12)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3, linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _chart_pr(pr_data: Dict, macro_auc: float, label_names: List[str], out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 7), dpi=100)
    colors = CATEGORICAL * 2
    n = min(len(label_names), len(colors))
    for i in range(n):
        key = str(i)
        if key not in pr_data:
            continue
        d = pr_data[key]
        ax.plot(d["recall"], d["precision"], color=colors[i], linewidth=1.3,
                label=f"{label_names[i]} (AUC={d['auc']:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"PR Curves (macro AUC = {macro_auc:.3f})", fontsize=13, loc="left", pad=12)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _chart_calibration(frac_correct, bin_means, ece: float, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=100)
    valid = bin_means > 0
    if valid.sum() == 0:
        return
    ax.plot([0, 1], [0, 1], "--", color="#9a9a97", linewidth=0.8, label="Perfectly calibrated")
    ax.plot(bin_means[valid], frac_correct[valid], "o-", color=CATEGORICAL[0],
            linewidth=1.8, markersize=5, label="Model")
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Fraction correct")
    ax.set_title(f"Calibration Curve  (ECE = {ece:.4f})", fontsize=13, loc="left", pad=12)
    ax.legend(fontsize=9, frameon=False)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.10)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3, linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _chart_cv(cv_folds: List[Dict], out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folds = list(range(len(cv_folds)))
    t1 = [f["top1"] for f in cv_folds]
    f1 = [f["macro_f1"] for f in cv_folds]
    x = np.arange(len(folds))
    w = 0.35
    fig, ax = plt.subplots(figsize=(max(5, len(folds) * 1.1), 5), dpi=100)
    ax.bar(x - w / 2, t1, w, label="Top-1 Accuracy", color=CATEGORICAL[0],
           edgecolor="#ffffff", linewidth=0.5)
    ax.bar(x + w / 2, f1, w, label="Macro F1", color=CATEGORICAL[1],
           edgecolor="#ffffff", linewidth=0.5)
    ax.axhline(y=np.mean(t1), color=CATEGORICAL[0], linestyle="--", alpha=0.7, linewidth=0.8)
    ax.axhline(y=np.mean(f1), color=CATEGORICAL[1], linestyle="--", alpha=0.7, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {i}" for i in folds], fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Cross-Validation Results", fontsize=13, loc="left", pad=12)
    ax.grid(True, axis="y", color="#d9d8d5", alpha=0.6, linewidth=0.7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _chart_speaker(speaker_top1: Dict, speaker_loso: Dict, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    spk_ids = sorted(set(list(speaker_top1.keys()) + list(speaker_loso.keys())))
    if not spk_ids:
        return
    labels = [f"S{s}" for s in spk_ids]
    t1 = [speaker_top1.get(s, 0) for s in spk_ids]
    loso = [speaker_loso.get(s, 0) for s in spk_ids]
    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(max(5, len(labels) * 0.9), 5), dpi=100)
    ax.bar(x - w / 2, t1, w, label="Held-out accuracy", color=CATEGORICAL[0],
           edgecolor="#ffffff", linewidth=0.5)
    ax.bar(x + w / 2, loso, w, label="LOSO accuracy", color=CATEGORICAL[2],
           edgecolor="#ffffff", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Accuracy")
    ax.set_title("Speaker Accuracy Analysis", fontsize=13, loc="left", pad=12)
    ax.grid(True, axis="y", color="#d9d8d5", alpha=0.6, linewidth=0.7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _chart_fp_fn(pairs: List[Dict], title: str, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not pairs:
        return
    top = pairs[:8]
    labels = [f"{p['true_label']}→{p['pred_label']}" for p in top]
    counts = [p["count"] for p in top]
    fig, ax = plt.subplots(figsize=(7, max(3, len(labels) * 0.5)), dpi=100)
    y = np.arange(len(labels))
    ax.barh(y, counts, color=CATEGORICAL[0] if "Positive" in title else CATEGORICAL[1],
            edgecolor="#ffffff", linewidth=0.5, height=0.55)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Count")
    ax.set_title(title, fontsize=13, loc="left", pad=12)
    ax.grid(True, axis="x", color="#d9d8d5", alpha=0.6, linewidth=0.7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _chart_misclassified(misclassified: List[Dict], _dataset_root: str, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    top = misclassified[:20]
    if not top:
        return
    n = len(top)
    cols = min(5, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.8), dpi=100)
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes[None, :]
    elif cols == 1:
        axes = axes[:, None]
    for idx in range(rows * cols):
        r, c = divmod(idx, cols)
        ax = axes[r, c]
        if idx < n:
            item = top[idx]
            img_path = item["file"]
            if os.path.exists(img_path):
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    ax.imshow(img, cmap="gray")
            ax.set_title(f"T:{item['true']}\nP:{item['predicted']}\n({item['confidence']:.0%})",
                         fontsize=7, color="#a11b1a" if item["true"] != item["predicted"] else "#262624")
        ax.axis("off")
    fig.suptitle("Misclassified Samples", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def evaluate(
    dataset_root: Path,
    *,
    model_path: Optional[Path] = None,
    labels_path: Optional[Path] = None,
    cv_folds: int = 5,
    cv_epochs: int = _CV_DEFAULT_EPOCHS,
    speaker_eval: bool = True,
    seed: int = 42,
    charts_dir: Optional[Path] = None,
) -> EvaluationResult:
    """Run the full evaluation and return the result."""
    dataset_root = Path(dataset_root)
    model_path = model_path or (dataset_root.parent / "models" / "mouth_label_classifier.keras")
    labels_path = labels_path or (dataset_root.parent / "models" / "mouth_label_labels.json")
    tf.random.set_seed(seed)
    np.random.seed(seed)

    started = time.monotonic()
    result = EvaluationResult(
        timestamp=datetime.now().isoformat(timespec="seconds"),
        model_path=str(model_path),
        dataset_root=str(dataset_root),
    )

    # ── Load model & data ───────────────────────────────────────────────────
    model = tf.keras.models.load_model(str(model_path))
    label_names = load_json(labels_path) or []
    # Use the model's own label mapping so class indices are aligned.
    all_paths, y_true = _load_data_aligned(dataset_root, label_names)
    result.label_names = list(label_names)
    result.num_classes = len(label_names)
    result.files = [str(p) for p in all_paths]
    n_found = len(y_true)
    log.info("Loaded model with %d classes, %d samples found on disk.",
             len(label_names), n_found)
    if n_found == 0:
        log.error("No images found for any model label in %s", dataset_root)
        return result

    # ── Default split ───────────────────────────────────────────────────────
    tr_p, tr_l, va_p, va_l, te_p, te_l = stratified_split(
        all_paths, y_true, seed=seed)
    X_te = np.array([preprocess_image(p) for p in te_p], dtype=np.float32)
    y_te = np.array(te_l, dtype=np.int64)
    te_files = [str(p) for p in te_p]
    log.info("Default split: train=%d val=%d test=%d", len(tr_p), len(va_p), len(te_p))

    # ── Held-out metrics ────────────────────────────────────────────────────
    probs = model.predict(X_te, batch_size=64, verbose=0)
    preds = probs.argmax(axis=1)

    result.top1_accuracy = float((preds == y_te).mean())
    result.top3_accuracy = _topk_accuracy(y_te, probs, 3)
    cm, cm_norm = _build_confusion(y_te, preds, result.num_classes)
    result.confusion = cm
    result.confusion_norm = cm_norm
    result.per_class = _per_class_metrics(cm, label_names)
    mp, mr, mf1, wf1 = _precision_recall_f1(y_te, preds, result.num_classes)
    result.macro_precision = round(mp, 4)
    result.macro_recall = round(mr, 4)
    result.macro_f1 = round(mf1, 4)
    result.weighted_f1 = round(wf1, 4)
    result.y_true = y_te
    result.y_pred = preds
    result.y_probs = probs
    log.info("Held-out: top1=%.3f top3=%.3f macro_f1=%.3f weighted_f1=%.3f",
             result.top1_accuracy, result.top3_accuracy, result.macro_f1, result.weighted_f1)

    # ── ROC / PR / calibration ──────────────────────────────────────────────
    result.roc_data, result.roc_macro_auc = _roc_per_class(y_te, probs, result.num_classes)
    result.pr_data, result.pr_macro_auc = _pr_per_class(y_te, probs, result.num_classes)
    result.calibration_fractions, result.calibration_means, _, result.calibration_ece = \
        _calibration(y_te, probs, _CALIBRATION_BINS)
    log.info("ROC macro AUC=%.4f  PR macro AUC=%.4f  ECE=%.4f",
             result.roc_macro_auc, result.pr_macro_auc, result.calibration_ece)

    # ── Cross-validation ────────────────────────────────────────────────────
    if cv_folds >= 2:
        log.info("Running %d-fold cross-validation...", cv_folds)
        (result.cv_folds,
         result.cv_mean_top1, result.cv_std_top1,
         result.cv_mean_top3, result.cv_std_top3,
         result.cv_mean_f1, result.cv_std_f1,
         _, _) = _cross_validate(all_paths, y_true, label_names, cv_folds, cv_epochs, seed)
        log.info("CV: top1=%.3f±%.3f  macro_f1=%.3f±%.3f",
                 result.cv_mean_top1, result.cv_std_top1, result.cv_mean_f1, result.cv_std_f1)

    # ── Speaker analysis ────────────────────────────────────────────────────
    if speaker_eval:
        log.info("Estimating speakers...")
        result.speaker_clusters, result.speaker_ids = _estimate_speaker_ids(
            [Path(p) for p in te_files])
        spk_ids = sorted(set(result.speaker_clusters.values()))
        result.speaker_top1 = _per_speaker_accuracy(y_te, preds, result.speaker_clusters)
        result.speaker_mean_top1 = float(np.mean(list(result.speaker_top1.values()))) \
            if result.speaker_top1 else 0.0
        log.info("Speakers detected: %d, mean held-out accuracy: %.3f",
                 len(spk_ids), result.speaker_mean_top1)
        if spk_ids:
            log.info("Running LOSO for %d speakers...", len(spk_ids))
            # Use ALL data for LOSO (train on rest, test on held-out speaker).
            result.speaker_loso = _loso(all_paths, y_true, result.speaker_clusters,
                                        label_names, cv_epochs)
            result.speaker_mean_loso = float(np.mean(list(result.speaker_loso.values()))) \
                if result.speaker_loso else 0.0
            log.info("LOSO mean accuracy: %.3f", result.speaker_mean_loso)
        else:
            result.speaker_mean_loso = result.speaker_mean_top1

    # ── Error analysis ──────────────────────────────────────────────────────
    result.fp_pairs, result.fn_pairs, result.misclassified = _analyze_errors(
        y_te, preds, probs, te_files, label_names)

    # ── Charts ──────────────────────────────────────────────────────────────
    if charts_dir is not None:
        _generate_charts(result, charts_dir, dataset_root)

    log.info("Evaluation complete in %.1fs.", time.monotonic() - started)
    return result


def _generate_charts(result: EvaluationResult, charts_dir: Path,
                     dataset_root: Path) -> None:
    charts_dir.mkdir(parents=True, exist_ok=True)
    charts: Dict[str, str] = {}

    def _save(name: str) -> Path:
        path = charts_dir / name
        charts[name] = path.name
        return path

    _chart_confusion(result.confusion_norm, result.label_names,
                     _save("confusion.png"))
    _chart_per_class(result.per_class, _save("per_class.png"))
    _chart_roc(result.roc_data, result.roc_macro_auc, result.label_names,
               _save("roc.png"))
    _chart_pr(result.pr_data, result.pr_macro_auc, result.label_names,
              _save("pr.png"))
    _chart_calibration(result.calibration_fractions, result.calibration_means,
                       result.calibration_ece, _save("calibration.png"))
    if result.cv_folds:
        _chart_cv(result.cv_folds, _save("cv_folds.png"))
    if result.speaker_top1:
        _chart_speaker(result.speaker_top1, result.speaker_loso,
                       _save("speaker_accuracy.png"))
    _chart_fp_fn(result.fp_pairs, "False Positives (true→predicted)",
                 _save("fp_analysis.png"))
    _chart_fp_fn(result.fn_pairs, "False Negatives (true→predicted)",
                 _save("fn_analysis.png"))
    _chart_misclassified(result.misclassified, str(dataset_root),
                         _save("misclassified.png"))
    result.charts = {k: v for k, v in charts.items() if (charts_dir / v).exists()}
