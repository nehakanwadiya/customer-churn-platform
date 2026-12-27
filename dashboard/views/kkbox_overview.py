"""KKBox: how large the churn risk is, where it is and what an offer is worth."""

import pandas as pd
import streamlit as st

from dashboard.charts import benefit_curve, importance_bars, risk_bars
from dashboard.components import (
    money,
    show_chart,
    show_intro,
    show_numbers,
    show_offer_settings,
    show_risk_levels,
)
from dashboard.kkbox import (
    GROUPS,
    LABELS,
    add_decisions,
    benefit_points,
    find_insights,
    group_results,
)

selection = st.session_state["kkbox"]
table = add_decisions(selection.users, selection.offer)
contacts = table[table["contact"]]

show_intro(
    "KKBox users",
    f"All users whose membership ends in {selection.month:%B %Y}. The rules of the "
    "competition do not allow showing single users, so there are only totals here."
)

show_numbers(
    {
        "Users": f"{len(table):,}",
        "Average risk of leaving": f"{table['churn_risk'].mean():.1%}",
        "Worth an offer": f"{len(contacts):,}",
        "Expected gain": money(contacts["expected_benefit"].sum(), "NT$"),
    },
    {
        "Expected gain": "Revenue kept by these offers, minus their cost, in New "
        "Taiwan dollars"
    },
)
show_offer_settings("kkbox", selection.offer, "NT$")

st.subheader("What stands out")
# A dollar sign would start a formula
st.markdown("\n".join(f"- {text}" for text in find_insights(table)).replace("$", r"\$"))

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Risk levels")
    show_risk_levels(table, "Users")
    st.subheader("Average risk by group")
    column = st.selectbox(
        "Group users by", list(GROUPS), format_func=lambda name: GROUPS[name][0]
    )
    groups = group_results(table, column)
    show_chart(risk_bars(groups["risk"], groups["customers"]), key="groups")

with right:
    importance = selection.predictor.metadata.get("importance")
    if importance:
        st.subheader("What drives the risk")
        strongest = pd.Series(importance).head(10).rename(index=LABELS)
        show_chart(importance_bars(strongest), key="importance")
        st.caption(
            "How much each feature moves the predicted risks on average, compared with "
            "the strongest one. These are patterns, not proven causes."
        )

st.subheader("When does another offer stop paying off?")
if contacts.empty:
    st.info("An offer does not pay off for any of these users.")
else:
    total, best, step = benefit_points(table)
    show_chart(benefit_curve(total, best, step, "NT$"), "curve")
