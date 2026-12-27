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


def metric_ranges(
    churned: np.ndarray, probability: np.ndarray, seed: int, n_samples: int = 1000
) -> dict[str, tuple[float, float]]:
    """Return a 95% range for every metric in ``churn_metrics``.

    Bootstrap: repeat the scoring on customers drawn at random, with repeats, from
    the same group. The spread shows how much luck there is in the result.
    """
    churned, probability = np.asarray(churned), np.asarray(probability)
    random = np.random.default_rng(seed)
    samples = []
    for _ in range(n_samples):
        chosen = random.integers(0, len(churned), len(churned))
        samples.append(churn_metrics(churned[chosen], probability[chosen]))
    return {
        name: tuple(np.percentile([sample[name] for sample in samples], [2.5, 97.5]))
        for name in samples[0]
    }
