"""Prepare scored customers for the dashboard. Does not depend on Streamlit."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.telco import ID_COLUMN, TARGET_COLUMN
from src.data.telco_cleaning import clean_telco
from src.models.retention import RetentionOffer
from src.models.telco_predictor import TelcoPredictor

LABELS = {
    "tenure": "Months as a customer",
    "TenureGroup": "Time as a customer",
    "Contract": "Contract",
    "InternetService": "Internet service",
    "PaymentMethod": "Payment method",
    "MonthlyCharges": "Monthly bill",
    "TotalCharges": "Total paid",
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
    "PhoneService": "Phone service",
    "MultipleLines": "Multiple phone lines",
    "PaperlessBilling": "Paperless billing",
    "SeniorCitizen": "Senior citizen",
    "Dependents": "Dependents",
    "Partner": "Partner",
    "gender": "Gender",
}
GROUPS = ("Contract", "TenureGroup", "InternetService", "PaymentMethod")
MIN_GROUP_SIZE = 30  # The average risk of smaller groups is mostly chance


@dataclass(frozen=True)
class ScoredCustomers:
    """Customers with their churn risk and what it is based on."""

    table: pd.DataFrame
    effects: pd.DataFrame  # Same rows, one column per feature, in log-odds


def score_customers(predictor: TelcoPredictor, raw: pd.DataFrame) -> ScoredCustomers:
    """Score customers in the format of the raw CSV file.

    Raises ValueError if the customers cannot be scored.
    """
    if raw.empty:
        raise ValueError("The file contains no customers")
    predictions = predictor.predict(raw, n_reasons=len(raw.columns))
    if raw[ID_COLUMN].duplicated().any():
        raise ValueError(f"{ID_COLUMN} must be different for every customer")

    table = clean_telco(raw.drop(columns=TARGET_COLUMN, errors="ignore"))
    table = table.reset_index(drop=True).assign(
        InternetService=lambda data: data["InternetService"].replace("No", "None"),
        TenureGroup=pd.cut(
            table["tenure"].to_numpy(),
            bins=[-1, 6, 12, 24, 48, np.inf],
            labels=["Up to 6 months", "7-12", "13-24", "25-48", "Over 48 months"],
        ),
        churn_risk=[prediction.churn_risk for prediction in predictions],
        risk_level=[prediction.risk_level for prediction in predictions],
    )
    effects = pd.DataFrame(
        [
            {reason.feature: reason.effect for reason in prediction.reasons}
            for prediction in predictions
        ]
    )
    return ScoredCustomers(table, effects)


def add_decisions(table: pd.DataFrame, offer: RetentionOffer) -> pd.DataFrame:
    """Add what an offer is worth for each customer, and put the best ones first."""
    benefit = offer.expected_benefit(table["churn_risk"], table["MonthlyCharges"])
    return table.assign(expected_benefit=benefit, contact=benefit > 0).sort_values(
        "expected_benefit", ascending=False, kind="stable"
    )


def group_risks(table: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return the size and the average churn risk of each group of customers."""
    groups = table.groupby(column, observed=True)["churn_risk"]
    return groups.agg(customers="size", risk="mean")


def describe_effect(customer: pd.Series, feature: str) -> str:
    """Name a feature with the customer's value, for example "Contract: One year"."""
    value = customer[feature]
    if feature in ("MonthlyCharges", "TotalCharges"):
        value = f"${value:,.2f}"
    return f"{LABELS.get(feature, feature)}: {value}"


def main_reasons(scored: ScoredCustomers) -> pd.Series:
    """Return what raises the risk of each customer the most."""
    strongest = scored.effects.idxmax(axis=1)
    return pd.Series(
        [
            describe_effect(customer, strongest[index])
            for index, customer in scored.table.iterrows()
        ],
        index=scored.table.index,
    )


def find_insights(table: pd.DataFrame) -> list[str]:
    """Describe the most important patterns in the churn risks, in plain language."""
    expected = table["churn_risk"].sum()
    high = table[table["risk_level"] == "High"]
    lost = (table["churn_risk"] * table["MonthlyCharges"]).sum()
    insights = [
        f"Without any action, about **{expected:,.0f} customers** would leave. They "
        f"pay about **${lost:,.0f} per month**."
    ]
    if len(high):
        insights.append(
            f"Only **{len(high) / len(table):.0%} of customers** have a high risk, but "
            f"they are **{high['churn_risk'].sum() / expected:.0%} of those who would "
            "leave**."
        )

    contrasts = []
    for column in GROUPS:
        groups = group_risks(table, column)
        groups = groups[groups["customers"] >= MIN_GROUP_SIZE]
        if len(groups) < 2:
            continue
        top, bottom = groups["risk"].idxmax(), groups["risk"].idxmin()
        high_risk, low_risk = groups["risk"][top], groups["risk"][bottom]
        text = (
            f"**{LABELS[column]}:** the average risk is **{high_risk:.0%}** for "
            f'"{top}" and **{low_risk:.0%}** for "{bottom}".'
        )
        contrasts.append((high_risk - low_risk, text))
    contrasts.sort(reverse=True)
    return insights + [text for _, text in contrasts[:3]]
