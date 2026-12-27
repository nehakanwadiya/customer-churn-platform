"""Look behind the overall scores of a churn model. Shared by both datasets."""

from collections.abc import Sequence

import numpy as np
import pandas as pd


def calibration_table(
    churned: np.ndarray, probability: np.ndarray, n_groups: int = 10
) -> pd.DataFrame:
    """Compare predicted and real churn in groups of similar predicted risk.

    The groups have about the same number of customers, from low to high risk.
    """
    data = pd.DataFrame(
        {"predicted": np.asarray(probability), "actual": np.asarray(churned)}
    )
    groups = pd.qcut(data["predicted"].rank(method="first"), n_groups, labels=False)
    table = data.groupby(groups).mean()
    table["customers"] = data.groupby(groups).size()
    return table.reset_index(drop=True)


def share_of_churners_found(
    churned: np.ndarray, probability: np.ndarray, contacted_share: float
) -> float:
    """Return the share of churners among the customers with the highest risk."""
    n_contacted = round(len(churned) * contacted_share)
    riskiest = np.argsort(-np.asarray(probability), kind="stable")[:n_contacted]
    churned = np.asarray(churned)
    return float(churned[riskiest].sum() / churned.sum())


def segment_table(
    data: pd.DataFrame,
    columns: Sequence[str],
    churned: np.ndarray,
    probability: np.ndarray,
    contacted: np.ndarray,
) -> pd.DataFrame:
    """Show for each customer group how good the predictions and decisions are."""
    results = pd.DataFrame(
        {
            "churned": np.asarray(churned),
            "probability": np.asarray(probability),
            "contacted": np.asarray(contacted),
        },
        index=data.index,
    )
    rows = []
    for column in columns:
        for value, group in results.groupby(data[column], observed=True):
            churners = group[group["churned"] == 1]
            rows.append(
                {
                    "segment": column,
                    "value": str(value),
                    "customers": len(group),
                    "churners": len(churners),
                    "churn_rate": group["churned"].mean(),
                    "predicted_rate": group["probability"].mean(),
                    "contacted": group["contacted"].mean(),
                    "churners_contacted": churners["contacted"].mean(),
                }
            )
    return pd.DataFrame(rows)
