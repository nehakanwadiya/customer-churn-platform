"""KKBox: how large the churn risk is, where it is and what an offer is worth."""

import pandas as pd
import streamlit as st

from dashboard.charts import benefit_curve, importance_bars, risk_bars
from dashboard.components import money, show_chart, show_risk_levels
from dashboard.kkbox import (
    GROUPS,
    add_decisions,
    benefit_points,
    find_insights,
    group_results,
)

selection = st.session_state["kkbox"]
table = add_decisions(selection.users, selection.offer)
contacts = table[table["contact"]]

st.title("KKBox users")
st.markdown(
    f"All users whose membership ends in {selection.month:%B %Y}. The rules of the "
    "competition do not allow showing single users, so there are only totals here."
)

numbers = st.columns(4)
numbers[0].metric("Users", f"{len(table):,}", border=True)
average = table["churn_risk"].mean()
numbers[1].metric("Average churn risk", f"{average:.1%}", border=True)
numbers[2].metric("Worth an offer", f"{len(contacts):,}", border=True)
numbers[3].metric(
    "Expected benefit",
    money(contacts["expected_benefit"].sum(), "NT$"),
    help="Revenue kept by these offers, minus their cost, in New Taiwan dollars",
    border=True,
)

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
        show_chart(importance_bars(pd.Series(importance).head(10)), key="importance")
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
