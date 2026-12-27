"""Show how well a model did in its final test. Shared by both datasets."""

from typing import Any

import pandas as pd
import streamlit as st

from dashboard import markup
from dashboard.charts import risk_bars
from dashboard.components import show_chart, show_intro

METRICS = {
    "roc_auc": (
        "ROC-AUC",
        "How often a customer who left has a higher risk than one who stayed. "
        "Guessing gives 0.5",
    ),
    "pr_auc": (
        "PR-AUC",
        "How well the customers who left are at the top of the list. Guessing gives "
        "the churn rate",
    ),
    "precision": ("Precision", "Share of the high-risk customers who really left"),
    "recall": ("Recall", "Share of the customers who left that had a high risk"),
    "accuracy": (
        "Accuracy",
        "Share of correct predictions. Misleading alone, because most customers stay",
    ),
    "brier": ("Brier score", "How far off the risks are. Lower is better"),
}


def show_quality(
    metadata: dict[str, Any], people: str, tested_on: str, note: str
) -> None:
    """Show the test results of a model.

    ``people`` is "customers" or "users", and ``tested_on`` says where the results come
    from.
    """
    results = metadata["test_metrics"]
    show_intro(
        "Can you trust it?",
        f"The model learned from {metadata['training_rows']:,} examples. All results "
        f"here come from {tested_on}.",
        f"{metadata['model']}, trained on "
        f"{pd.Timestamp(metadata['trained_at']):%d %B %Y}",
    )
    st.html(
        markup.shares(
            [
                (results["precision"], f"of {people} with a high risk really left."),
                (results["recall"], f"of the {people} who left had a high risk."),
                (
                    results["roc_auc"],
                    "of the time, someone who left had a higher risk than someone who "
                    "stayed. Guessing gives 50%.",
                ),
            ]
        )
    )

    levels = metadata.get("test_risk_levels")
    if levels:
        st.subheader(f"How many {people} really left?")
        rates = pd.DataFrame(levels).set_index("level")
        show_chart(risk_bars(rates["churn_rate"], rates["customers"]), key="levels")
        st.caption(
            f"Share of test {people} in each risk level who left. A useful model shows "
            "clear steps from high to low."
        )

    st.subheader("All test results, for technical readers")
    ranges = metadata.get("test_ranges", {})
    # A static table, because it wraps long texts instead of cutting them off
    st.table(
        pd.DataFrame(
            [
                {
                    "Measure": label,
                    "Result": f"{results[name]:.3f}",
                    "95% range": "{:.3f} to {:.3f}".format(*ranges[name])
                    if name in ranges
                    else "",
                    "Meaning": meaning,
                }
                for name, (label, meaning) in METRICS.items()
            ]
        ),
        hide_index=True,
    )
    st.markdown(note)
