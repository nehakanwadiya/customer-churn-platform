"""Interactive charts for the dashboard.

Text and background follow the theme in .streamlit/config.toml. As everywhere in the
dashboard, orange means leaving and green means staying.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# This pair stays distinguishable for color-blind readers
LEAVE_COLOR = "#E8590C"
STAY_COLOR = "#00806B"
NEUTRAL_COLOR = "#6F8C87"  # For values without a good or bad direction
BAR_HEIGHT = 40
TEXT_SIZE = 14


def risk_bars(risks: pd.Series, customers: pd.Series) -> go.Figure:
    """Draw one bar per group of customers, with its average or real churn rate."""
    return _bars(
        [str(name) for name in risks.index],
        risks,
        color=LEAVE_COLOR,
        text=[f"{risk:.0%}" for risk in risks],
        hover=[
            f"<b>{risk:.1%}</b><br>{count:,} customers"
            for risk, count in zip(risks, customers, strict=True)
        ],
    )


def importance_bars(importance: pd.Series) -> go.Figure:
    """Draw how strongly each feature moves the risks, compared with the strongest."""
    share = importance / importance.max()
    return _bars(
        list(importance.index),
        share,
        color=NEUTRAL_COLOR,
        text=[f"{value:.0%}" for value in share],
        hover=[f"<b>{value:.0%}</b> of the strongest feature" for value in share],
    )


def effect_bars(labels: Sequence[str], effects: Sequence[float]) -> go.Figure:
    """Draw what raises and what lowers the risk of one customer."""
    factors = np.exp(effects)
    figure = _bars(
        labels,
        effects,
        color=[LEAVE_COLOR if effect > 0 else STAY_COLOR for effect in effects],
        text=["Raises" if effect > 0 else "Lowers" for effect in effects],
        hover=[f"Multiplies the odds of leaving by <b>{x:.2f}</b>" for x in factors],
    )
    # Use the full width if there are only bars on one side, and leave room for text
    low, high = min(*effects, 0), max(*effects, 0)
    room = 0.15 * (high - low)
    figure.update_xaxes(range=[low - room * (low < 0), high + room * (high > 0)])
    figure.add_vline(0, line_color=NEUTRAL_COLOR, line_width=1)
    return figure


def benefit_curve(
    total: Sequence[float], chosen: int, step: int = 1, currency: str = "$"
) -> go.Figure:
    """Draw the total benefit for each number of contacted customers.

    ``total`` has a value for every ``step`` customers. ``chosen`` is a position in it,
    counted from 1.
    """
    figure = go.Figure(
        go.Scatter(
            x=np.arange(1, len(total) + 1) * step,
            y=total,
            mode="lines",
            line={"color": STAY_COLOR, "width": 3},
            hovertemplate=f"<b>{currency}%{{y:,.0f}}</b><br>%{{x:,}} customers"
            "<extra></extra>",
        )
    )
    figure.add_scatter(
        x=[chosen * step],
        y=[total[chosen - 1]],
        mode="markers+text",
        marker={"color": STAY_COLOR, "size": 12},
        text=[f"{chosen * step:,} offers: {currency}{total[chosen - 1]:,.0f}"],
        textfont={"size": TEXT_SIZE},
        textposition="top center",
        cliponaxis=False,
        hoverinfo="skip",
    )
    figure.update_layout(
        height=320,
        showlegend=False,
        hovermode="x",
        # Room for the label above the highest point
        margin={"l": 0, "r": 10, "t": 30, "b": 0},
    )
    figure.update_xaxes(title="Number of offers, best customers first", showgrid=False)
    figure.update_yaxes(
        title="Expected gain", tickprefix=currency, tickformat=",.0f"
    )
    return figure


def _bars(
    labels: Sequence[str],
    values: Sequence[float],
    color: str | list[str],
    text: list[str],
    hover: list[str],
) -> go.Figure:
    figure = go.Figure(
        go.Bar(
            # Numbers instead of names, so that equal names do not share one bar
            y=list(range(len(labels))),
            x=list(values),
            orientation="h",
            width=0.6,
            marker={"color": color, "cornerradius": 4},
            text=text,
            textfont={"size": TEXT_SIZE},
            textposition="outside",
            cliponaxis=False,
            hovertext=hover,
            hovertemplate="%{hovertext}<extra></extra>",
        )
    )
    figure.update_layout(
        height=BAR_HEIGHT * len(labels) + 20,
        margin={"l": 0, "r": 45, "t": 10, "b": 10},
        showlegend=False,
    )
    figure.update_xaxes(visible=False)
    figure.update_yaxes(
        tickvals=list(range(len(labels))),
        ticktext=list(labels),
        autorange="reversed",
        tickfont={"size": TEXT_SIZE},
        showgrid=False,
        automargin=True,
    )
    return figure
