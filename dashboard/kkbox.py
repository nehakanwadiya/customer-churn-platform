"""Prepare the KKBox predictions for the dashboard. Does not depend on Streamlit.

The rules of the competition do not allow passing the data on. So these functions
return only totals and averages of large groups, never single users.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from src.models.retention import RetentionOffer

MIN_GROUP_SIZE = 1000  # Also makes sure that no small group of users can be seen
CURVE_POINTS = 500

# Names for the features that usually matter most. The others keep their short name.
LABELS = {
    "auto_renew": "Automatic renewal",
    "payment_method": "Payment method",
    "days_since_payment": "Days since the last payment",
    "paid": "Price of the plan",
    "paid_per_day": "Price per day",
    "transactions": "Payments so far",
    "days_since_listening": "Days since the last listening",
    "days_7": "Days with listening, last week",
    "days_30": "Days with listening, last 30 days",
    "songs_30": "Songs in the last 30 days",
    "hours_30": "Hours in the last 30 days",
    "member_days": "Days as a member",
    "plan_days": "Length of the plan",
    "cancelled": "Already cancelled",
}


def _yes_no(values: pd.Series) -> pd.Series:
    return values.map({1: "Yes", 0: "No"})


def _ranges(limits: list[float], names: list[str]) -> Callable[[pd.Series], pd.Series]:
    return lambda values: pd.cut(values, [-np.inf, *limits, np.inf], labels=names)


# How to form groups from the saved features
GROUPS = {
    "auto_renew": ("Automatic renewal", _yes_no),
    "cancelled": ("Already cancelled", _yes_no),
    "plan_days": (
        "Length of the plan",
        _ranges(
            [27, 31, 100],
            ["Under 4 weeks", "One month", "Up to 100 days", "Longer"],
        ),
    ),
    "transactions": (
        "Payments so far",
        _ranges([1, 5, 12, 20], ["1", "2 to 5", "6 to 12", "13 to 20", "Over 20"]),
    ),
    "days_30": (
        "Days with listening in the last 30 days",
        _ranges([0, 5, 15, 25], ["None", "1 to 5", "6 to 15", "16 to 25", "Over 25"]),
    ),
}


def prepare_users(predictions: pd.DataFrame) -> pd.DataFrame:
    """Replace the saved features by groups, and leave the user IDs out."""
    groups = {
        column: form(predictions[column]) for column, (_, form) in GROUPS.items()
    }
    return predictions[["churn_risk", "risk_level", "monthly_price"]].assign(**groups)


def add_decisions(users: pd.DataFrame, offer: RetentionOffer) -> pd.DataFrame:
    """Add what an offer is worth for each user."""
    benefit = offer.expected_benefit(users["churn_risk"], users["monthly_price"])
    return users.assign(expected_benefit=benefit, contact=benefit > 0)


def group_results(users: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return the size and the average risk of each group that is large enough."""
    groups = users.groupby(column, observed=True)["churn_risk"]
    table = groups.agg(customers="size", risk="mean")
    return table[table["customers"] >= MIN_GROUP_SIZE]


def benefit_points(users: pd.DataFrame) -> tuple[list[float], int, int]:
    """Return the total benefit after every ``step`` users, and the best position.

    The users with the highest benefit come first. The curve ends at twice the best
    number of users, because it only goes down from there.
    """
    benefit = np.sort(users["expected_benefit"].to_numpy())[::-1]
    best = int((benefit > 0).sum())
    shown = min(max(2 * best, CURVE_POINTS), len(benefit))
    step = max(shown // CURVE_POINTS, 1)
    total = benefit[:shown].cumsum()[step - 1 :: step]
    return total.tolist(), max(round(best / step), 1), step


def find_insights(users: pd.DataFrame) -> list[str]:
    """Describe the most important patterns in plain language."""
    expected = users["churn_risk"].sum()
    lost = (users["churn_risk"] * users["monthly_price"]).sum()
    insights = [
        f"Without any action, about **{expected:,.0f} users** would leave. They pay "
        f"about **NT${lost:,.0f} per month**."
    ]
    high = users[users["risk_level"] == "High"]
    if len(high) >= MIN_GROUP_SIZE:
        insights.append(
            f"Only **{len(high) / len(users):.1%} of users** have a high risk, but "
            f"they are **{high['churn_risk'].sum() / expected:.0%} of those who would "
            "leave**."
        )
    for column, (label, _) in GROUPS.items():
        groups = group_results(users, column)["risk"]
        if len(groups) < 2:
            continue
        insights.append(
            f'**{label}:** the average risk is **{groups.max():.1%}** for "'
            f'{groups.idxmax()}" and **{groups.min():.1%}** for "{groups.idxmin()}".'
        )
    return insights
