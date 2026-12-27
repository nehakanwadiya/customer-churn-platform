"""All customers: how many may leave, who they are and what drives the risk."""

import streamlit as st

from dashboard.charts import importance_bars, risk_bars
from dashboard.components import (
    current_selection,
    money,
    show_chart,
    show_intro,
    show_numbers,
    show_offer_settings,
    show_risk_levels,
)
from dashboard.customers import GROUPS, LABELS, find_insights, group_risks

selection = current_selection()
scored, table = selection.scored, selection.table
contacts = table[table["contact"]]

show_intro(
    "All customers",
    "How many customers may leave, which groups they belong to, and what drives the "
    "risk.",
    selection.source,
)

show_numbers(
    {
        "Customers": f"{len(table):,}",
        "Average risk of leaving": f"{table['churn_risk'].mean():.1%}",
        "Worth an offer": f"{len(contacts):,}",
        "Expected gain": money(contacts["expected_benefit"].sum()),
    },
    {"Expected gain": "Revenue kept by these offers, minus their cost"},
)
show_offer_settings("telco", selection.offer)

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
