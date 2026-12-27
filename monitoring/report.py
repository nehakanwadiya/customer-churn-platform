"""Write the parts of a monitoring report. Shared by both datasets."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from monitoring.drift import (
    LARGE,
    MIN_CUSTOMERS,
    NOTICEABLE,
    Reference,
    describe_drift,
    largest_shift,
)
from monitoring.health import MIN_CHURNERS, Performance
from src.utils.markdown import markdown_table
from src.utils.plotting import draw_drift, save_figure


def plot_drift(drift: pd.Series, path: Path) -> None:
    """Show which features changed the most."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    draw_drift(ax, drift.head(10), noticeable=NOTICEABLE, large=LARGE)
    ax.set_xlabel("Change since training (population stability index)")
    save_figure(fig, "How much recent customers differ from the training data", path)


def describe_drift_section(
    drift: pd.Series | None,
    reference: Reference,
    data: pd.DataFrame,
    chart: str,
    shown: int | None = None,
) -> list[str]:
    """Report how the customers changed, or only the ``shown`` largest changes."""
    if drift is None:
        return [
            f"Only {len(data):,} customers. At least {MIN_CUSTOMERS} are needed, "
            "because smaller groups differ by chance alone."
        ]
    rows = []
    for feature, index in drift.head(shown or len(drift)).items():
        value, before, now = largest_shift(reference[feature], data[feature])
        rows.append(
            [
                feature,
                f"{index:.3f}",
                describe_drift(index),
                f"{value}: {before:.0%} to {now:.0%}",
            ]
        )
    return [
        f"The index is 0 for no change. From {NOTICEABLE} a change is noticeable, and "
        f"from {LARGE} it is large.",
        "",
        f"![Drift]({chart})",
        "",
        *markdown_table(
            ["Feature", "Index", "Change", "Largest shift, from training to now"], rows
        ),
    ]


def describe_performance_section(
    performance: Performance | None, known: int
) -> list[str]:
    """Report how good the predictions were."""
    if performance is None:
        return [
            f"The outcome is known for {known:,} customers. At least {MIN_CHURNERS} "
            "churners and as many others are needed to judge the model."
        ]
    metrics = performance.metrics
    low, high = performance.roc_auc_range
    return [
        f"The outcome is known for {performance.customers:,} customers, and "
        f"{performance.churners:,} of them churned.",
        "",
        *markdown_table(
            ["Measure", "Expected", "Now"],
            [
                [
                    "ROC-AUC (95% range)",
                    f"{performance.expected_roc_auc:.3f}",
                    f"{metrics['roc_auc']:.3f} ({low:.3f} to {high:.3f})",
                ],
                [
                    "Churn rate, predicted and real",
                    f"{performance.predicted_rate:.1%}",
                    f"{performance.actual_rate:.1%}",
                ],
                ["PR-AUC", "-", f"{metrics['pr_auc']:.3f}"],
                ["Brier", "-", f"{metrics['brier']:.3f}"],
                ["Precision at 50% risk", "-", f"{metrics['precision']:.3f}"],
                ["Recall at 50% risk", "-", f"{metrics['recall']:.3f}"],
            ],
        ),
        "",
        "PR-AUC, precision and recall also change with the churn rate, so they do not "
        "decide about retraining. Successful offers keep customers who would have "
        "churned, which makes a good model look worse. To measure this fairly, leave "
        "a random group of customers without offers.",
    ]
