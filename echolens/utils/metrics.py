"""
EchoLens — Evaluation Metrics
===============================
Regression and classification metrics for cardiac function assessment.
"""

import numpy as np
from typing import Dict
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
)


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """
    Compute regression metrics for Ejection Fraction prediction.

    Args:
        y_true: Ground truth EF values
        y_pred: Predicted EF values

    Returns:
        Dict with MAE, RMSE, R² metrics
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    ef_threshold: float = 50.0,
) -> Dict[str, float]:
    """
    Compute classification metrics for Heart Failure detection.
    Binarizes EF: < threshold → Heart Failure (1), ≥ threshold → Normal (0).

    Args:
        y_true: Ground truth EF values (continuous)
        y_pred: Predicted EF values (continuous)
        ef_threshold: EF cutoff for heart failure classification

    Returns:
        Dict with AUROC, F1, Accuracy, Sensitivity, Specificity
    """
    # Binarize
    labels_true = (np.array(y_true) < ef_threshold).astype(int)
    labels_pred = (np.array(y_pred) < ef_threshold).astype(int)

    # Probabilities for AUROC (use distance from threshold as proxy)
    prob_pred = 1.0 - (np.array(y_pred) / 100.0)  # Higher EF → lower prob of HF

    metrics = {
        "Accuracy": round(accuracy_score(labels_true, labels_pred), 4),
        "F1": round(f1_score(labels_true, labels_pred, zero_division=0), 4),
        "Precision": round(precision_score(labels_true, labels_pred, zero_division=0), 4),
        "Recall_Sensitivity": round(recall_score(labels_true, labels_pred, zero_division=0), 4),
    }

    # AUROC (only if both classes present)
    if len(np.unique(labels_true)) > 1:
        metrics["AUROC"] = round(roc_auc_score(labels_true, prob_pred), 4)
    else:
        metrics["AUROC"] = float("nan")

    # Specificity from confusion matrix
    cm = confusion_matrix(labels_true, labels_pred, labels=[0, 1])
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        metrics["Specificity"] = round(tn / (tn + fp) if (tn + fp) > 0 else 0.0, 4)
    else:
        metrics["Specificity"] = float("nan")

    return metrics
