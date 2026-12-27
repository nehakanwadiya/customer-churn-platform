"""Parts that several pages of the dashboard share."""

from typing import Any, NamedTuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import markup
from dashboard.charts import effect_bars
from dashboard.customers import (
    LABELS,
    ScoredCustomers,
    describe_effect,
    group_risks,
)
from src.models.retention import RetentionOffer
from src.models.risk_levels import RISK_LEVELS
from src.models.telco_predictor import TelcoPredictor

MAIN_REASONS = 4
SHOWN_EFFECTS = 8


class Selection(NamedTuple):
    """What the pages show, the same on every page."""

    scored: ScoredCustomers
    table: pd.DataFrame  # With decisions, the best customers for an offer first
    predictor: TelcoPredictor
    offer: RetentionOffer
    source: str  # Where the customers come from


def current_selection() -> Selection:
    """Return the customers and settings that app.py has prepared."""
    return st.session_state["selection"]


def average_risk(metadata: dict[str, Any]) -> float | None:
    """Return the share of the test customers who really left, if it was saved."""
    levels = metadata.get("test_risk_levels")
    if not levels:
        return None
    people = sum(level["customers"] for level in levels)
    return sum(level["customers"] * level["churn_rate"] for level in levels) / people


def show_intro(title: str, text: str, source: str = "") -> None:
    """Start a page: what it shows, how to read it and where the data comes from."""
    st.title(title)
    with st.container(key="intro"):
        st.markdown(text)
        if source:
            st.caption(source)


def read_offer(name: str, defaults: dict[str, Any]) -> RetentionOffer:
    """Return the offer with the assumptions of the user, or with the defaults."""
    start = {
        "cost": float(defaults["cost"]),
        "success": round(defaults["success_rate"] * 100),
        "months": int(defaults["months_kept"]),
    }
    for field, value in start.items():
        st.session_state.setdefault(f"{name}_{field}", value)
    cost, success, months = (st.session_state[f"{name}_{field}"] for field in start)
    return RetentionOffer(cost, success / 100, months)


def show_offer_settings(name: str, offer: RetentionOffer, currency: str = "$") -> None:
    """Say what is assumed about an offer, and let the user change it."""
    row = st.container(horizontal=True, vertical_alignment="center")
    # A dollar sign would start a formula
    price = f"{currency}{offer.cost:,.0f}".replace("$", r"\$")
    row.markdown(
        f"We assume that an offer costs **{price}** and convinces "
        f"**{offer.success_rate:.0%}** of the leavers to stay "
        f"**{offer.months_kept} months** longer.",
        width="content",
    )
    with row.popover("Change this", icon=":material/tune:"):
        keep = {"persist_state": "session"}  # Also on pages without these settings
        st.number_input(
            f"Cost of an offer ({currency})", 1.0, None, key=f"{name}_cost", **keep
        )
        st.slider("Leavers it convinces (%)", 1, 100, key=f"{name}_success", **keep)
        st.number_input("Months they stay longer", 1, 120, key=f"{name}_months", **keep)
        st.caption("These are assumptions. Replace them with results of real offers.")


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
                "Would leave": [f"{count:,.0f}" for count in leaving],
            },
            index=pd.Index(names, name="Risk of leaving"),
        )
    )


def show_answer(customer: pd.Series, effects: pd.Series, average: float | None) -> None:
    """Show the risk of one customer, the main reasons and what to do."""
    strongest = effects.abs().nlargest(MAIN_REASONS).index
    reasons = [
        (describe_effect(customer, feature), effects[feature]) for feature in strongest
    ]
    st.html(
        markup.answer(
            customer["churn_risk"], average, reasons, customer["expected_benefit"]
        )
    )


def show_customer(selection: Selection, index: int) -> None:
    """Show the risk of one customer, what to do and why."""
    customer = selection.table.loc[index]
    effects = selection.scored.effects.loc[index]

    left, right = st.columns([5, 6], gap="large")
    with left:
        show_answer(customer, effects, average_risk(selection.predictor.metadata))
    with right:
        st.subheader("All reasons, compared with the average customer")
        strongest = effects.abs().nlargest(SHOWN_EFFECTS).index
        show_chart(
            effect_bars(
                [describe_effect(customer, feature) for feature in strongest],
                effects[strongest].to_list(),
            ),
            key=f"effects-{index}",
        )
        st.caption(
            "The longer the bar, the stronger the effect in the model. These are "
            "patterns, not causes: changing one of them may not keep the customer."
        )
        with st.expander("All data about this customer"):
            details = customer[[name for name in LABELS if name != "TenureGroup"]]
            st.dataframe(
                details.astype(str).rename(index=LABELS).rename("Value"),
                width="stretch",
            )
