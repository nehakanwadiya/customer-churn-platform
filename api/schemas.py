"""What the API accepts and returns."""

import math
from collections.abc import Sequence
from typing import Annotated, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.data.telco import CATEGORIES
from src.models.explanations import Reason
from src.models.telco_predictor import CustomerPrediction

# The allowed values come from the dataset schema, so both always stay the same
YesNo = Literal["Yes", "No"]
AddOn = Literal[*CATEGORIES["OnlineSecurity"]]
Money = Annotated[float, Field(ge=0, le=1_000_000, allow_inf_nan=False)]

EXAMPLE_CUSTOMER = {
    "customerID": "0001-AAAAA",
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 75.5,
    "TotalCharges": 151.0,
}


class Customer(BaseModel):
    """One customer, with the same fields as the original dataset."""

    model_config = ConfigDict(
        extra="forbid",  # Finds misspelled fields
        json_schema_extra={"example": EXAMPLE_CUSTOMER},
    )

    customerID: str = Field(min_length=1, max_length=50)
    gender: Literal[*CATEGORIES["gender"]]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=1200, description="Months as a customer")
    PhoneService: YesNo
    MultipleLines: Literal[*CATEGORIES["MultipleLines"]]
    InternetService: Literal[*CATEGORIES["InternetService"]]
    OnlineSecurity: AddOn
    OnlineBackup: AddOn
    DeviceProtection: AddOn
    TechSupport: AddOn
    StreamingTV: AddOn
    StreamingMovies: AddOn
    Contract: Literal[*CATEGORIES["Contract"]]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[*CATEGORIES["PaymentMethod"]]
    MonthlyCharges: Money
    TotalCharges: Money | None = Field(
        default=None, description="May be empty for customers with tenure 0"
    )


class ReasonResponse(BaseModel):
    """One of the strongest reasons for a prediction."""

    feature: str
    value: str | int | float | None = Field(description="Empty if it is not known")
    direction: Literal["raises risk", "lowers risk"]
    effect: float = Field(description="Compared with the average customer, in log-odds")


class PredictionResponse(BaseModel):
    """The churn risk of one customer and what to do about it."""

    customerID: str
    churn_risk: float = Field(description="Probability of churn, from 0 to 1")
    risk_level: str
    expected_benefit: float = Field(
        description="Expected revenue kept by an offer minus its cost, in dollars"
    )
    contact: bool = Field(description="Whether an offer is expected to pay off")
    reasons: list[ReasonResponse]
    model_version: str


class BatchResponse(BaseModel):
    """Predictions in the same order as the customers in the request."""

    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_version: str


class ModelResponse(BaseModel):
    """Which model is in use and how well it did in its final test."""

    version: str
    model: str
    trained_at: str
    training_rows: int
    test_metrics: dict[str, float]


def to_raw_table(customers: list[Customer]) -> pd.DataFrame:
    """Return the customers as text, like the raw CSV file that training starts from."""
    rows = [
        {
            field: "" if value is None else str(value)
            for field, value in customer.model_dump().items()
        }
        for customer in customers
    ]
    return pd.DataFrame(rows)


def to_response(prediction: CustomerPrediction, version: str) -> PredictionResponse:
    """Convert a prediction into the API format."""
    return PredictionResponse(
        customerID=prediction.customer_id,
        churn_risk=round(prediction.churn_risk, 4),
        risk_level=prediction.risk_level,
        expected_benefit=round(prediction.expected_benefit, 2),
        contact=prediction.contact,
        reasons=to_reasons(prediction.reasons),
        model_version=version,
    )


def to_reasons(reasons: Sequence[Reason]) -> list[ReasonResponse]:
    """Convert reasons into the API format."""
    return [
        ReasonResponse(
            feature=reason.feature,
            value=_to_json_value(reason.value),
            direction="raises risk" if reason.effect > 0 else "lowers risk",
            effect=round(reason.effect, 3),
        )
        for reason in reasons
    ]


def _to_json_value(value: str | int | float) -> str | int | float | None:
    """Round numbers, and replace missing ones, which JSON does not know."""
    if not isinstance(value, float):
        return value
    return None if math.isnan(value) else round(value, 4)
