"""Metrics for churn models, shared by both datasets."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def churn_metrics(
    churned: np.ndarray, probability: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """Score churn probabilities against what really happened.

    PR-AUC, ROC-AUC and Brier use the probabilities directly. The other metrics
    first count customers at or above ``threshold`` as predicted churners.
    """
    predicted = np.asarray(probability) >= threshold
    return {
        "pr_auc": average_precision_score(churned, probability),
        "roc_auc": roc_auc_score(churned, probability),
        "brier": brier_score_loss(churned, probability),
        "precision": precision_score(churned, predicted, zero_division=0),
        "recall": recall_score(churned, predicted),
        "f1": f1_score(churned, predicted, zero_division=0),
        "accuracy": accuracy_score(churned, predicted),
    }
