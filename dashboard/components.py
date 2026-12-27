"""Parts that several pages of the dashboard share."""

from typing import NamedTuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.charts import effect_bars
from dashboard.customers import (
    LABELS,
    ScoredCustomers,
    describe_effect,
    group_risks,
)
from src.models.risk_levels import RISK_LEVELS
from src.models.telco_predictor import TelcoPredictor

SHOWN_EFFECTS = 8


class Selection(NamedTuple):
    """What the pages show: set in the sidebar, the same on every page."""

    scored: ScoredCustomers
    table: pd.DataFrame  # With decisions, the best customers for an offer first
    predictor: TelcoPredictor


def current_selection() -> Selection:
    """Return the customers and settings from the sidebar."""
    return st.session_state["selection"]


def show_chart(figure: go.Figure, key: str) -> None:
    st.plotly_chart(figure, key=key, config={"displayModeBar": False})


def money(amount: float, currency: str = "$") -> str:
    """Write an amount of money, with the minus sign in front."""
    return f"{'-' if amount < 0 else ''}{currency}{abs(amount):,.0f}"


def show_numbers(
    numbers: dict[str, str], help_texts: dict[str, str] | None = None
) -> None:
    """Show key figures side by side. A narrow screen wraps them, so none is cut off."""
    help_texts = help_texts or {}
    row = st.container(horizontal=True)
    for label, value in numbers.items():
        row.metric(
            label, value, help=help_texts.get(label), border=True, width="content"
        )


def show_risk_levels(table: pd.DataFrame, people: str) -> None:
    """Show how many customers are in each risk level and how many may leave."""
    minimums = dict(RISK_LEVELS)
    levels = group_risks(table, "risk_level").reindex(minimums).dropna()
    names = [
        f"{name} ({minimums[name]:.0%} or more)" if minimums[name] else name
        for name in levels.index
    ]
    leaving = levels["customers"] * levels["risk"]
    st.table(
        pd.DataFrame(
            {
                people: [f"{count:,.0f}" for count in levels["customers"]],
                "Share": [f"{n / len(table):.0%}" for n in levels["customers"]],
                "Expected to leave": [f"{count:,.0f}" for count in leaving],
            },
            index=pd.Index(names, name="Churn risk"),
        )
    )


def show_customer(selection: Selection, index: int) -> None:
    """Show the risk of one customer, what to do and why."""
    customer = selection.table.loc[index]
    effects = selection.scored.effects.loc[index]

    risk, benefit, decision = st.columns(3)
    risk.metric("Churn risk", f"{customer['churn_risk']:.0%}", border=True)
    risk.caption(f"{customer['risk_level']} risk level")
    benefit.metric(
        "Expected benefit of an offer", money(customer["expected_benefit"]), border=True
    )
    benefit.caption(f"Monthly bill: ${customer['MonthlyCharges']:,.2f}")
    answer = "Yes" if customer["contact"] else "No"
    decision.metric("Make an offer?", answer, border=True)
    decision.caption(
        "The offer pays off on average"
        if customer["contact"]
        else "The offer costs more than it brings in on average"
    )

    st.markdown("**What moves this customer's risk away from the average**")
    strongest = effects.abs().nlargest(SHOWN_EFFECTS).index
    show_chart(
        effect_bars(
            [describe_effect(customer, feature) for feature in strongest],
            effects[strongest].to_list(),
        ),
        key=f"effects-{index}",
    )
    st.caption(
        "The longer the bar, the stronger the effect in the model. The model finds "
        "patterns, not causes: changing one of these may not keep the customer."
    )
    with st.expander("All data about this customer"):
        details = customer[[name for name in LABELS if name != "TenureGroup"]]
        st.dataframe(
            details.astype(str).rename(index=LABELS).rename("Value"),
            width="stretch",
        )
