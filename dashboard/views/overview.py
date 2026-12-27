"""Overview: how large the churn risk is, where it is and what drives it."""

import streamlit as st

from dashboard.charts import importance_bars, risk_bars
from dashboard.components import (
    current_selection,
    money,
    show_chart,
    show_risk_levels,
)
from dashboard.customers import GROUPS, LABELS, find_insights, group_risks

scored, table, _ = current_selection()
contacts = table[table["contact"]]

st.title("Customer overview")

numbers = st.columns(4)
numbers[0].metric("Customers", f"{len(table):,}", border=True)
average = table["churn_risk"].mean()
numbers[1].metric("Average churn risk", f"{average:.1%}", border=True)
numbers[2].metric("Worth an offer", f"{len(contacts):,}", border=True)
numbers[3].metric(
    "Expected benefit",
    money(contacts["expected_benefit"].sum()),
    help="Revenue kept by these offers, minus their cost",
    border=True,
)

st.subheader("What stands out")
st.markdown("\n".join(f"- {text}" for text in find_insights(table)))

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Risk levels")
    show_risk_levels(table, "Customers")
    st.subheader("Average risk by group")
    column = st.selectbox("Group customers by", GROUPS, format_func=LABELS.get)
    groups = group_risks(table, column)
    show_chart(risk_bars(groups["risk"], groups["customers"]), key="groups")

with right:
    st.subheader("What drives the risk")
    importance = scored.effects.abs().mean().nlargest(10).rename(index=LABELS)
    show_chart(importance_bars(importance), key="importance")
    st.caption(
        "How much each feature moves the predicted risks on average, compared with the "
        "strongest one. These are patterns, not proven causes."
    )
