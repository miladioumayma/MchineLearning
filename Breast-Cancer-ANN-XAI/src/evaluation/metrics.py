"""Classification metrics. Malignant (1) is always the positive class."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score)

DEFAULT_THRESHOLD = 0.5


def predict_labels(proba: np.ndarray, threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
    """Malignant when P(malignant) >= threshold."""
    return (np.asarray(proba) >= threshold).astype(int)


def classification_metrics(y_true, proba, threshold: float = DEFAULT_THRESHOLD) -> dict:
    """All the project's metrics for one set of predicted probabilities."""
    y_true, proba = np.asarray(y_true).astype(int), np.asarray(proba, dtype=float)
    if y_true.shape != proba.shape:
        raise ValueError(f"Shape mismatch: {y_true.shape} vs {proba.shape}")
    pred = predict_labels(proba, threshold)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, pred, pos_label=1, zero_division=0)),
        "specificity": float(tn / (tn + fp)),
        "f1": float(f1_score(y_true, pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "log_loss": float(log_loss(y_true, np.clip(proba, 1e-7, 1 - 1e-7), labels=[0, 1])),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def composite_score(metrics: dict) -> float:
    """Mean of malignant recall, F1 and ROC-AUC: the headline selection criterion."""
    return (metrics["recall"] + metrics["f1"] + metrics["roc_auc"]) / 3


def selection_score(metrics: dict) -> float:
    """Composite score minus a small log-loss penalty.

    The validation set holds only 85 samples, so many configurations reach an identical
    recall and F1. The 0.01 x log-loss term separates those ties in favour of better
    calibrated models, while staying smaller than the effect of one misclassified sample.
    """
    return composite_score(metrics) - 0.01 * min(metrics["log_loss"], 1.0)


def wilson_interval(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for a proportion."""
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError("Need 0 <= successes <= n and n > 0")
    p, z2 = successes / n, z * z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def corrected_paired_test(differences, test_train_ratio: float) -> tuple[float, float]:
    """Nadeau-Bengio corrected resampled t-test. Returns (mean difference, two-sided p-value).

    Scores from overlapping training sets are correlated, so an ordinary paired t-test finds
    differences that do not exist. The variance is inflated by n_test / n_train to compensate.
    """
    d = np.asarray(differences, dtype=float)
    mean, variance = d.mean(), d.var(ddof=1)
    if variance == 0:
        return float(mean), 1.0 if mean == 0 else 0.0
    t = mean / np.sqrt((1 / len(d) + test_train_ratio) * variance)
    return float(mean), float(2 * stats.t.sf(abs(t), df=len(d) - 1))


@dataclass(frozen=True)
class ThresholdChoice:
    """A decision threshold and the figures that justify it."""

    threshold: float
    recall: float
    specificity: float


def choose_threshold(y_true, proba, min_recall: float) -> ThresholdChoice:
    """Highest threshold on a 0.01 grid (capped at 0.50) whose recall >= min_recall.

    Must be called on out-of-fold development predictions, never on the test set.
    """
    for threshold in np.round(np.arange(0.50, 0.0, -0.01), 2):
        m = classification_metrics(y_true, proba, float(threshold))
        if m["recall"] >= min_recall:
            return ThresholdChoice(float(threshold), m["recall"], m["specificity"])
    raise ValueError(f"No threshold reaches a recall of {min_recall}")
