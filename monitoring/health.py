"""Decide whether a model is still good enough. Shared by both datasets."""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from monitoring.drift import LARGE
from src.evaluation.metrics import churn_metrics, metric_ranges

# With fewer churners, the results are mostly luck
MIN_CHURNERS = 50
# For the range of the results. Large groups need less precision and much more time
MANY_CUSTOMERS = 50_000
SAMPLES, SAMPLES_FOR_MANY = 1000, 100
# Smaller differences than these are not worth a new model
ROC_AUC_TOLERANCE = 0.02
CHURN_RATE_TOLERANCE = 0.05


class Status(StrEnum):
    """What to do about the model."""

    OK = "OK"
    INVESTIGATE = "Investigate"
    RETRAIN = "Retrain"


@dataclass(frozen=True)
class Performance:
    """How well the predictions matched what really happened."""

    customers: int
    churners: int
    metrics: dict[str, float]
    roc_auc_range: tuple[float, float]
    expected_roc_auc: float
    predicted_rate: float
    actual_rate: float
    churn_rate_tolerance: float = CHURN_RATE_TOLERANCE

    @property
    def ranks_worse(self) -> bool:
        """Whether the model clearly separates churners less well than before.

        This uses ROC-AUC, because PR-AUC also changes when more customers churn.
        """
        return self.roc_auc_range[1] < self.expected_roc_auc - ROC_AUC_TOLERANCE

    @property
    def risks_are_off(self) -> bool:
        """Whether the predicted risks are clearly too high or too low."""
        difference = abs(self.predicted_rate - self.actual_rate)
        rate = self.actual_rate
        margin = 1.96 * np.sqrt(rate * (1 - rate) / self.customers)
        return bool(difference > max(self.churn_rate_tolerance, margin))


def measure_performance(
    results: pd.DataFrame,
    expected_roc_auc: float,
    seed: int,
    churn_rate_tolerance: float = CHURN_RATE_TOLERANCE,
) -> Performance | None:
    """Compare predictions with outcomes. Returns None if too few are known."""
    known = results.dropna(subset="churned")
    churned = known["churned"].to_numpy(dtype=int)
    if min(churned.sum(), (churned == 0).sum()) < MIN_CHURNERS:
        return None
    risks = known["churn_risk"].to_numpy()

    n_samples = SAMPLES_FOR_MANY if len(known) > MANY_CUSTOMERS else SAMPLES

    def ranking(churned: np.ndarray, risks: np.ndarray) -> dict[str, float]:
        return {"roc_auc": roc_auc_score(churned, risks)}

    return Performance(
        customers=len(known),
        churners=int(churned.sum()),
        metrics=churn_metrics(churned, risks),
        roc_auc_range=metric_ranges(
            churned, risks, seed, ranking, n_samples
        )["roc_auc"],
        expected_roc_auc=expected_roc_auc,
        predicted_rate=float(risks.mean()),
        actual_rate=float(churned.mean()),
        churn_rate_tolerance=churn_rate_tolerance,
    )


def judge(
    drift: pd.Series | None, performance: Performance | None
) -> tuple[Status, list[str]]:
    """Return what to do and why.

    Only bad results are a reason to retrain. New kinds of customers are a reason to
    look closer, because the model may still handle them well.
    """
    reasons = []
    if performance and performance.ranks_worse:
        reasons.append("The model separates churners clearly less well than expected")
    if performance and performance.risks_are_off:
        reasons.append(
            f"The predicted churn rate is {performance.predicted_rate:.1%}, but "
            f"{performance.actual_rate:.1%} really churned"
        )
    if reasons:
        return Status.RETRAIN, reasons

    if drift is not None and (drift >= LARGE).any():
        changed = ", ".join(drift.index[drift >= LARGE])
        return Status.INVESTIGATE, [f"Large change compared with training: {changed}"]
    return Status.OK, ["No large change and no clear loss of quality"]
