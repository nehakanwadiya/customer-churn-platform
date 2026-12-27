"""Model quality: how far the predictions can be trusted."""

import pandas as pd
import streamlit as st

from dashboard.charts import risk_bars
from dashboard.components import current_selection, show_chart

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

metadata = current_selection().predictor.metadata

st.title("Model quality")
st.markdown(
    f"**{metadata['model']}**, trained on {metadata['training_rows']:,} customers on "
    f"{pd.Timestamp(metadata['trained_at']):%d %B %Y}. All results come from customers "
    "who were kept out of the training."
)

levels = metadata.get("test_risk_levels")
if levels:
    st.subheader("How many customers really left?")
    results = pd.DataFrame(levels).set_index("level")
    show_chart(risk_bars(results["churn_rate"], results["customers"]), key="levels")
    st.caption(
        "Share of test customers in each risk level who left. A useful model shows "
        "clear steps from high to low."
    )

st.subheader("Test results")
ranges = metadata.get("test_ranges", {})
st.dataframe(
    pd.DataFrame(
        [
            {
                "Measure": label,
                "Result": f"{metadata['test_metrics'][name]:.3f}",
                "95% range": "{:.3f} to {:.3f}".format(*ranges[name])
                if name in ranges
                else "-",
                "Meaning": meaning,
            }
            for name, (label, meaning) in METRICS.items()
        ]
    ),
    hide_index=True,
)
st.markdown(
    "The dataset has no dates, so these results do not show how well the model works "
    "for later customers. Check it regularly with `python -m scripts.monitor_telco`."
)
