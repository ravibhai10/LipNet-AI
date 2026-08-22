"""Evaluation metrics for LipNet CTC-based sequence recognition.

Provides:
- CTC decoding (greedy and beam search).
- Character Error Rate (CER) and Word Error Rate (WER) computation.
- ConfusionMatrix for character-level analysis.
- Per-sample and aggregate metrics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf

from training.config import VOCAB, NUM_CLASSES
from training.utils import log, save_json

# ---------------------------------------------------------------------------
# Vocabulary (must match app/utils.py)
# ---------------------------------------------------------------------------
char_to_num = tf.keras.layers.StringLookup(
    vocabulary=list(VOCAB), oov_token=""
)
num_to_char = tf.keras.layers.StringLookup(
    vocabulary=char_to_num.get_vocabulary(), oov_token="", invert=True
)


# ---------------------------------------------------------------------------
# CTC decoding
# ---------------------------------------------------------------------------

def decode_ctc(
    y_pred: np.ndarray,
    beam_width: int = 25,
) -> Tuple[str, float]:
    """Decode CTC output probabilities to text.

    Parameters
    ----------
    y_pred : np.ndarray
        Shape (batch, timesteps, num_classes) — softmax probabilities.
    beam_width : int
        Beam width for CTC beam search.

    Returns
    -------
    Tuple of (decoded_text, confidence).
    """
    probs = tf.convert_to_tensor(y_pred, dtype=tf.float32)
    batch_size = tf.shape(probs)[0]
    input_length = tf.fill([batch_size], tf.shape(probs)[1])

    decoded, log_probs = tf.keras.backend.ctc_decode(
        probs, input_length=input_length,
        greedy=False, beam_width=beam_width, top_paths=1,
    )
    tokens = decoded[0][0]
    text = tf.strings.reduce_join(num_to_char(tokens)).numpy().decode("utf-8").strip()
    confidence = float(tf.clip_by_value(tf.exp(log_probs[0])[0], 0.0, 1.0).numpy())
    return text, confidence


def decode_ctc_greedy(y_pred: np.ndarray) -> Tuple[str, float]:
    """Fast greedy CTC decode."""
    probs = tf.convert_to_tensor(y_pred, dtype=tf.float32)
    batch_size = tf.shape(probs)[0]
    input_length = tf.fill([batch_size], tf.shape(probs)[1])

    decoded, log_probs = tf.keras.backend.ctc_decode(
        probs, input_length=input_length,
        greedy=True, beam_width=1, top_paths=1,
    )
    tokens = decoded[0][0]
    text = tf.strings.reduce_join(num_to_char(tokens)).numpy().decode("utf-8").strip()
    confidence = float(tf.clip_by_value(tf.exp(log_probs[0])[0], 0.0, 1.0).numpy())
    return text, confidence


# ---------------------------------------------------------------------------
# Error rate computation
# ---------------------------------------------------------------------------

def compute_cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate using edit distance."""
    if not reference:
        return 1.0 if hypothesis else 0.0
    ref = list(reference.lower().strip())
    hyp = list(hypothesis.lower().strip())
    return _edit_distance(ref, hyp) / max(len(ref), 1)


def compute_wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate using edit distance."""
    ref_words = reference.lower().strip().split()
    hyp_words = hypothesis.lower().strip().split()
    if not ref_words:
        return 1.0 if hyp_words else 0.0
    return _edit_distance(ref_words, hyp_words) / max(len(ref_words), 1)


def _edit_distance(seq1: list, seq2: list) -> int:
    """Levenshtein edit distance."""
    n, m = len(seq1), len(seq2)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if seq1[i - 1] == seq2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + 1)
    return dp[n][m]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ClassificationReport:
    """Sequence recognition metrics."""

    cer: float = 0.0
    wer: float = 0.0
    word_accuracy: float = 0.0
    sample_count: int = 0
    per_sample: List[Dict[str, Any]] = field(default_factory=list)

    def print(self) -> None:
        """Print the classification report."""
        sep = "=" * 72
        log.info(sep)
        log.info("  CLASSIFICATION REPORT — LipNet CTC Evaluation")
        log.info(sep)
        log.info("  %-40s %.4f", "Character Error Rate (CER):", self.cer)
        log.info("  %-40s %.4f", "Word Error Rate (WER):", self.wer)
        log.info("  %-40s %.4f", "Word Accuracy:", self.word_accuracy)
        log.info("  %-40s %d", "Total Samples:", self.sample_count)
        log.info(sep)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cer": round(self.cer, 4),
            "wer": round(self.wer, 4),
            "word_accuracy": round(self.word_accuracy, 4),
            "sample_count": self.sample_count,
            "per_sample": self.per_sample[:20],  # first 20 for brevity
        }


class ConfusionMatrix:
    """Character-level confusion matrix for CTC outputs."""

    def __init__(self) -> None:
        self.labels = list(VOCAB) + ["<blank>"]
        self.num_classes = len(self.labels)
        self.matrix: np.ndarray = np.zeros(
            (self.num_classes, self.num_classes), dtype=np.int64
        )

    def update(self, references: List[str], hypotheses: List[str]) -> None:
        """Update with decoded reference/hypothesis pairs."""
        for ref, hyp in zip(references, hypotheses):
            ref_chars = list(ref.lower())
            hyp_chars = list(hyp.lower())
            # Align by position (simple — not perfect edit alignment)
            max_len = max(len(ref_chars), len(hyp_chars))
            for i in range(max_len):
                ref_c = ref_chars[i] if i < len(ref_chars) else "<blank>"
                hyp_c = hyp_chars[i] if i < len(hyp_chars) else "<blank>"
                ri = self._char_to_idx(ref_c)
                hi = self._char_to_idx(hyp_c)
                self.matrix[ri, hi] += 1

    def _char_to_idx(self, c: str) -> int:
        try:
            return self.labels.index(c)
        except ValueError:
            return self.labels.index("<blank>")

    @property
    def accuracy(self) -> float:
        total = self.matrix.sum()
        if total == 0:
            return 0.0
        return float(np.trace(self.matrix)) / total

    def print(self) -> None:
        log.info("  CHARACTER-LEVEL CONFUSION MATRIX (top 10)")
        log.info("  Total chars: %d, Accuracy: %.4f", self.matrix.sum(), self.accuracy)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(path), self.matrix)


# ---------------------------------------------------------------------------
# Evaluate test set
# ---------------------------------------------------------------------------

def evaluate_test_set(
    model: tf.keras.Model,
    test_dataset: tf.data.Dataset,
    output_dir: Path,
    beam_width: int = 25,
) -> Tuple[ClassificationReport, Optional[ConfusionMatrix]]:
    """Run full CTC evaluation on a test dataset.

    Parameters
    ----------
    model : tf.keras.Model
        Trained LipNet model (outputs softmax probs).
    test_dataset : tf.data.Dataset
        Test dataset yielding (video, label, input_length, label_length).
    output_dir : Path
        Directory to save results.
    beam_width : int
        CTC beam width.

    Returns
    -------
    Tuple of (classification_report, confusion_matrix).
    """
    log.info("")
    log.info("=" * 72)
    log.info("  TEST SET EVALUATION — LipNet CTC")
    log.info("=" * 72)

    all_references: List[str] = []
    all_hypotheses: List[str] = []
    all_confidences: List[float] = []

    for batch_video, batch_labels, batch_input_len, batch_label_len in test_dataset:
        predictions = model.predict(batch_video, verbose=0)

        for i in range(predictions.shape[0]):
            ref_tokens = batch_labels[i].numpy()
            ref_len = int(batch_label_len[i].numpy())
            # Convert reference tokens to text
            ref_tokens_trimmed = ref_tokens[:ref_len]
            ref_text = tf.strings.reduce_join(
                num_to_char(tf.constant(ref_tokens_trimmed))
            ).numpy().decode("utf-8").strip()

            # Decode prediction
            hyp_text, confidence = decode_ctc(
                predictions[i:i+1], beam_width=beam_width
            )

            all_references.append(ref_text)
            all_hypotheses.append(hyp_text)
            all_confidences.append(confidence)

    # Compute metrics
    cers = [compute_cer(r, h) for r, h in zip(all_references, all_hypotheses)]
    wers = [compute_wer(r, h) for r, h in zip(all_references, all_hypotheses)]

    avg_cer = float(np.mean(cers)) if cers else 0.0
    avg_wer = float(np.mean(wers)) if wers else 0.0
    avg_conf = float(np.mean(all_confidences)) if all_confidences else 0.0
    word_accuracy = 1.0 - avg_wer

    per_sample = []
    for i in range(min(len(all_references), len(all_hypotheses))):
        per_sample.append({
            "reference": all_references[i],
            "hypothesis": all_hypotheses[i],
            "cer": round(cers[i], 4),
            "wer": round(wers[i], 4),
            "confidence": round(all_confidences[i], 4),
        })

    report = ClassificationReport(
        cer=avg_cer,
        wer=avg_wer,
        word_accuracy=word_accuracy,
        sample_count=len(all_references),
        per_sample=per_sample,
    )
    report.print()

    # Confusion matrix
    cm = ConfusionMatrix()
    cm.update(all_references, all_hypotheses)
    cm.print()

    # Save
    report_path = output_dir / "classification_report.json"
    save_json(report.to_dict(), report_path)
    log.info("  Classification report saved: %s", report_path)

    cm_path = output_dir / "confusion_matrix.npy"
    cm.save(cm_path)
    log.info("  Confusion matrix saved: %s", cm_path)

    # Save per-sample results
    samples_path = output_dir / "per_sample_results.json"
    save_json(per_sample, samples_path)

    # Save per-label metrics compatible with UI
    per_label_path = output_dir / "per_label_metrics.json"
    save_json({
        "cer": round(avg_cer, 4),
        "wer": round(avg_wer, 4),
        "word_accuracy": round(word_accuracy, 4),
        "avg_confidence": round(avg_conf, 4),
        "sample_count": len(all_references),
    }, per_label_path)

    # Also save to models/ for UI compatibility
    models_path = output_dir.parent / "models" / "per_label_metrics.json"
    save_json({
        "cer": round(avg_cer, 4),
        "wer": round(avg_wer, 4),
        "word_accuracy": round(word_accuracy, 4),
        "avg_confidence": round(avg_conf, 4),
        "sample_count": len(all_references),
    }, models_path)

    return report, cm
