"""
Evaluation metrics helpers for regression and classification tasks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


# ── Regression ─────────────────────────────────────────────────────────────

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return MSE, RMSE, MAE, and R² for a regression fold."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MSE":  mse,
        "RMSE": float(np.sqrt(mse)),
        "MAE":  mean_absolute_error(y_true, y_pred),
        "R2":   r2_score(y_true, y_pred),
    }


def aggregate_regression(fold_metrics: list[dict]) -> dict[str, float]:
    """Average regression metrics across folds."""
    keys = fold_metrics[0].keys()
    return {k: float(np.mean([m[k] for m in fold_metrics])) for k in keys}


# ── Classification ─────────────────────────────────────────────────────────

def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    classes: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Return Accuracy, macro-F1, weighted-F1, and AUC-ROC (OvR) for one fold.
    AUC-ROC requires y_prob; if unavailable returns NaN.
    """
    metrics: dict[str, float] = {
        "Accuracy":     accuracy_score(y_true, y_pred),
        "Macro-F1":     f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Weighted-F1":  f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }
    if y_prob is not None and classes is not None:
        try:
            y_bin = label_binarize(y_true, classes=np.arange(len(classes)))
            metrics["AUC-ROC"] = roc_auc_score(y_bin, y_prob, multi_class="ovr", average="macro")
        except ValueError:
            metrics["AUC-ROC"] = float("nan")
    else:
        metrics["AUC-ROC"] = float("nan")
    return metrics


def aggregate_classification(fold_metrics: list[dict]) -> dict[str, float]:
    """Average classification metrics across folds (ignores NaN)."""
    keys = fold_metrics[0].keys()
    return {k: float(np.nanmean([m[k] for m in fold_metrics])) for k in keys}


def full_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str] | None = None,
) -> str:
    """Return sklearn's classification_report as a string."""
    return classification_report(y_true, y_pred, target_names=class_names, zero_division=0)


def get_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> np.ndarray:
    return confusion_matrix(y_true, y_pred)
