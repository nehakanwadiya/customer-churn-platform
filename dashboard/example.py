"""A customer that visitors describe themselves. Does not depend on Streamlit."""

from typing import NamedTuple

import pandas as pd

from src.data.telco import ID_COLUMN
from src.data.telco_sample import INTERNET_PRICES, PHONE_PRICE, SERVICES

EXTRAS = {
    "Online security": "OnlineSecurity",
    "Tech support": "TechSupport",
    "Online backup": "OnlineBackup",
    "Device protection": "DeviceProtection",
    "Streaming TV": "StreamingTV",
    "Streaming movies": "StreamingMovies",
}
CONTRACTS = {
    "Month-to-month": "Monthly",
    "One year": "One year",
    "Two year": "Two years",
}
INTERNET = {"Fiber optic": "Fiber optic", "DSL": "DSL", "No": "None"}


class Example(NamedTuple):
    """What a visitor can choose. Everything else has a usual value."""

    months: int
    contract: str
    internet: str
    extras: tuple[str, ...]  # Labels from EXTRAS
    payment: str


PRESETS = {
    "Just joined": Example(
        2, "Month-to-month", "Fiber optic", ("Streaming TV",), "Electronic check"
    ),
    "Undecided": Example(
        20, "Month-to-month", "DSL", ("Online backup",), "Mailed check"
    ),
    "Loyal for years": Example(
        60,
        "Two year",
        "DSL",
        ("Online security", "Tech support"),
        "Credit card (automatic)",
    ),
}


def monthly_bill(example: Example) -> float:
    """Return what such a customer usually pays per month."""
    extras = example.extras if example.internet != "No" else ()
    prices = [SERVICES[EXTRAS[label]][1] for label in extras]
    return float(PHONE_PRICE + INTERNET_PRICES[example.internet] + sum(prices))


def make_customer(example: Example) -> pd.DataFrame:
    """Return the customer in the format of the raw CSV file."""
    online = example.internet != "No"
    chosen = {EXTRAS[label] for label in example.extras}
    bill = monthly_bill(example)
    return pd.DataFrame(
        [
            {
                ID_COLUMN: "EXAMPLE",
                "gender": "Female",
                "SeniorCitizen": "0",
                "Partner": "No",
                "Dependents": "No",
                "tenure": str(example.months),
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": example.internet,
                **{
                    service: ("Yes" if service in chosen else "No")
                    if online
                    else "No internet service"
                    for service in SERVICES
                },
                "Contract": example.contract,
                "PaperlessBilling": "Yes",
                "PaymentMethod": example.payment,
                "MonthlyCharges": str(bill),
                # New customers have not been billed yet. The dataset leaves this empty
                "TotalCharges": str(bill * example.months) if example.months else " ",
            }
        ]
    )
