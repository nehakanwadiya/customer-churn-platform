"""Metrics for churn models, shared by both datasets."""

from collections.abc import Callable

import numpy as np
import pandas as pd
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
    churned: np.ndarray,
    probability: np.ndarray,
    seed: int,
    score: Callable[[np.ndarray, np.ndarray], dict[str, float]] = churn_metrics,
    n_samples: int = 1000,
) -> dict[str, tuple[float, float]]:
    """Return a 95% range for every metric that ``score`` returns.

    Bootstrap: repeat the scoring on customers drawn at random, with repeats, from
    the same group. The spread shows how much luck there is in the result.
    """
    churned, probability = np.asarray(churned), np.asarray(probability)
    random = np.random.default_rng(seed)
    samples = []
    for _ in range(n_samples):
        chosen = random.integers(0, len(churned), len(churned))
        samples.append(score(churned[chosen], probability[chosen]))
    return {
        name: tuple(np.percentile([sample[name] for sample in samples], [2.5, 97.5]))
        for name in samples[0]
    }


def brier_gain(
    churned: np.ndarray, before: np.ndarray, after: np.ndarray
) -> tuple[float, float, float]:
    """Return how much the Brier score improved, with the limits of a 95% range.

    Both models are compared customer by customer, which finds smaller differences
    than comparing two separate scores.
    """
    churned = np.asarray(churned)
    gains = (np.asarray(before) - churned) ** 2 - (np.asarray(after) - churned) ** 2
    margin = 1.96 * gains.std(ddof=1) / np.sqrt(len(gains))
    return tuple(float(gains.mean() + side * margin) for side in (0, -1, 1))


def compare_pr_auc(
    churned: np.ndarray,
    probabilities: dict[str, np.ndarray],
    reference: str,
    seed: int,
    n_samples: int = 200,
) -> pd.DataFrame:
    """Compare models on the same customers, also when there are many of them.

    Returns the PR-AUC of each model and its gain over ``reference``, both with a 95%
    range from bootstrap samples. All models get the same samples, so the range of the
    gain is much smaller than the ranges of the scores.
    """
    churned = np.asarray(churned, dtype=float)
    prepared = {}
    for name, probability in probabilities.items():
        order = np.argsort(-np.asarray(probability), kind="stable")
        ordered = np.asarray(probability)[order]
        # Customers with the same probability can only be contacted together
        last_of_group = np.append(np.flatnonzero(np.diff(ordered)), len(ordered) - 1)
        prepared[name] = order, churned[order], last_of_group

    def score(weights: np.ndarray) -> dict[str, float]:
        return {
            name: _weighted_pr_auc(weights[order], labels, last_of_group)
            for name, (order, labels, last_of_group) in prepared.items()
        }

    random = np.random.default_rng(seed)
    # Counting how often a customer is drawn is much faster than drawing rows
    samples = pd.DataFrame(
        [score(random.poisson(1, len(churned))) for _ in range(n_samples)]
    )
    result = pd.DataFrame({"pr_auc": score(np.ones(len(churned)))})
    result[["low", "high"]] = samples.quantile([0.025, 0.975]).T
    result["gain"] = result["pr_auc"] - result.loc[reference, "pr_auc"]
    gains = samples.sub(samples[reference], axis="index")
    result[["gain_low", "gain_high"]] = gains.quantile([0.025, 0.975]).T
    return result


def _weighted_pr_auc(
    weights: np.ndarray, labels: np.ndarray, last_of_group: np.ndarray
) -> float:
    found = np.cumsum(weights * labels)[last_of_group]
    contacted = np.cumsum(weights)[last_of_group]
    precision = found / np.maximum(contacted, 1)
    return float(np.sum(np.diff(found, prepend=0) * precision) / found[-1])
