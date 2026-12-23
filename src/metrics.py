from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score


def false_positive_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, _, _ = cm.ravel()
    return float(fp / (fp + tn)) if (fp + tn) else 0.0


def binary_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (y_score >= threshold).astype(int)
    metrics = {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "false_positive_rate": false_positive_rate(y_true, y_pred),
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
    except ValueError:
        metrics["roc_auc"] = float("nan")
    return metrics


def threshold_sweep(y_true: np.ndarray, y_score: np.ndarray, thresholds: np.ndarray | None = None) -> list[dict[str, float]]:
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 91)
    return [binary_metrics(y_true, y_score, float(t)) for t in thresholds]


def best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, dict[str, float]]:
    rows = threshold_sweep(y_true, y_score)
    best = max(rows, key=lambda row: (row["f1"], row["recall"], -row["false_positive_rate"]))
    return best["threshold"], best
