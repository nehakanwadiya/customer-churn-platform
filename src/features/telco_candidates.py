"""Candidate Telco features, tested by scripts/compare_telco_features.py.

Each candidate uses only the customer's own row and never the target, so it cannot
leak information.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.telco import INTERNET_ADD_ONS


@dataclass(frozen=True)
class Candidate:
    """A feature idea, why it might help, and how to calculate it."""

    name: str
    reason: str
    build: Callable[[pd.DataFrame], pd.DataFrame]


def _is_monthly(data: pd.DataFrame) -> pd.Series:
    return data["Contract"] == "Month-to-month"


def _has_fiber(data: pd.DataFrame) -> pd.Series:
    return data["InternetService"] == "Fiber optic"


def _count_add_ons(data: pd.DataFrame) -> pd.Series:
    return (data[list(INTERNET_ADD_ONS)] == "Yes").sum(axis=1)


def new_customer(data: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"NewCustomer": (data["tenure"] <= 6).astype(int)})


def contract_months(data: pd.DataFrame) -> pd.DataFrame:
    months = {"Month-to-month": 1, "One year": 12, "Two year": 24}
    return pd.DataFrame({"ContractMonths": data["Contract"].map(months)})


def contract_and_tenure(data: pd.DataFrame) -> pd.DataFrame:
    tenure = np.log1p(data["tenure"]).where(_is_monthly(data), 0)
    return pd.DataFrame({"MonthlyContractTenure": tenure})


def monthly_fiber(data: pd.DataFrame) -> pd.DataFrame:
    segment = _is_monthly(data) & _has_fiber(data)
    return pd.DataFrame({"MonthlyContractFiber": segment.astype(int)})


def internet_and_charge(data: pd.DataFrame) -> pd.DataFrame:
    charge, dsl = data["MonthlyCharges"], data["InternetService"] == "DSL"
    return pd.DataFrame(
        {
            "FiberCharge": charge.where(_has_fiber(data), 0),
            "DslCharge": charge.where(dsl, 0),
        }
    )


def add_on_count(data: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"AddOnCount": _count_add_ons(data)})


def charge_per_service(data: pd.DataFrame) -> pd.DataFrame:
    """Every customer has phone or internet, so the count is never zero."""
    services = (
        _count_add_ons(data)
        + (data["PhoneService"] == "Yes")
        + (data["MultipleLines"] == "Yes")
        + (data["InternetService"] != "No")
    )
    return pd.DataFrame({"ChargePerService": data["MonthlyCharges"] / services})


def charge_change(data: pd.DataFrame) -> pd.DataFrame:
    """Compare the current charge with the past average (0 if never billed)."""
    past_average = data["TotalCharges"] / data["tenure"].where(data["tenure"] > 0)
    change = (data["MonthlyCharges"] - past_average).fillna(0)
    return pd.DataFrame({"ChargeChange": change})


def automatic_payment(data: pd.DataFrame) -> pd.DataFrame:
    automatic = data["PaymentMethod"].str.endswith("(automatic)")
    return pd.DataFrame({"AutomaticPayment": automatic.astype(int)})


CANDIDATES = (
    Candidate(
        "New customer (6 months or less)",
        "Churn is highest in the first months",
        new_customer,
    ),
    Candidate(
        "Contract length in months",
        "Puts the contract types in order",
        contract_months,
    ),
    Candidate(
        "Contract and tenure",
        "Tenure seemed to matter mostly on month-to-month contracts",
        contract_and_tenure,
    ),
    Candidate(
        "Month-to-month with fiber",
        "This segment has most of the churners",
        monthly_fiber,
    ),
    Candidate(
        "Internet type and charge",
        "Within each type, higher charges went with less churn",
        internet_and_charge,
    ),
    Candidate(
        "Number of add-ons",
        "Customers with more add-ons churn less",
        add_on_count,
    ),
    Candidate(
        "Charge per service",
        "Measures value for money",
        charge_per_service,
    ),
    Candidate(
        "Change in monthly charge",
        "A price rise could trigger churn",
        charge_change,
    ),
    Candidate(
        "Automatic payment",
        "Automatic payers churn less",
        automatic_payment,
    ),
)
