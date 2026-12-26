"""Pure NumPy classification metrics without requiring scikit-learn."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def compute_confusion_matrix(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Compute a ``(num_classes, num_classes)`` confusion matrix (rows=true, cols=pred)."""
    if num_classes <= 0:
        raise ValueError(f"num_classes must be > 0, got {num_classes}.")

    true_arr = np.asarray(y_true, dtype=np.int64)
    pred_arr = np.asarray(y_pred, dtype=np.int64)
    if true_arr.shape != pred_arr.shape:
        raise ValueError(f"y_true shape {true_arr.shape} does not match y_pred shape {pred_arr.shape}.")
    if true_arr.size == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")
    if np.any((true_arr < 0) | (true_arr >= num_classes)):
        raise ValueError(f"y_true contains indices outside [0, {num_classes - 1}].")
    if np.any((pred_arr < 0) | (pred_arr >= num_classes)):
        raise ValueError(f"y_pred contains indices outside [0, {num_classes - 1}].")

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (true_arr, pred_arr), 1)
    return cm


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Element-wise division returning 0.0 where denominator is zero."""
    out = np.zeros_like(numerator, dtype=np.float64)
    mask = denominator > 0
    out[mask] = numerator[mask] / denominator[mask]
    return out


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    num_classes: int,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute accuracy, macro/weighted precision, recall, F1, per-class metrics, and confusion matrix.

    Args:
        y_true: Ground-truth integer class indices.
        y_pred: Predicted integer class indices.
        num_classes: Total number of classes.
        class_names: Optional ordered list of class labels matching indices ``0..num_classes-1``.

    Returns:
        JSON-serializable dictionary with scalar summary metrics, per-class breakdown,
        and confusion matrix.
    """
    if class_names is not None and len(class_names) != num_classes:
        raise ValueError(
            f"class_names length ({len(class_names)}) must match num_classes ({num_classes})."
        )

    cm = compute_confusion_matrix(y_true, y_pred, num_classes=num_classes)
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    predicted_count = cm.sum(axis=0).astype(np.float64)

    precision = _safe_divide(tp, predicted_count)
    recall = _safe_divide(tp, support)
    f1 = _safe_divide(2.0 * precision * recall, precision + recall)

    total_samples = float(support.sum())
    accuracy = float(tp.sum() / total_samples) if total_samples > 0 else 0.0

    # Macro averages computed across all classes with defined support (or all classes if all present).
    macro_precision = float(np.mean(precision))
    macro_recall = float(np.mean(recall))
    macro_f1 = float(np.mean(f1))

    weights = support / total_samples if total_samples > 0 else np.zeros_like(support)
    weighted_precision = float(np.sum(precision * weights))
    weighted_recall = float(np.sum(recall * weights))
    weighted_f1 = float(np.sum(f1 * weights))

    labels = list(class_names) if class_names is not None else [str(i) for i in range(num_classes)]
    per_class = [
        {
            "index": idx,
            "label": labels[idx],
            "support": int(support[idx]),
            "precision": round(float(precision[idx]), 6),
            "recall": round(float(recall[idx]), 6),
            "f1": round(float(f1[idx]), 6),
        }
        for idx in range(num_classes)
    ]

    return {
        "total_samples": int(total_samples),
        "accuracy": round(accuracy, 6),
        "macro_precision": round(macro_precision, 6),
        "macro_recall": round(macro_recall, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_precision": round(weighted_precision, 6),
        "weighted_recall": round(weighted_recall, 6),
        "weighted_f1": round(weighted_f1, 6),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }
