"""The KKBox part of the prediction service.

A request contains the history of one user, and the service calculates the features
itself. So the caller cannot calculate them in a different way than in training.
"""

import logging
from datetime import date
from typing import Annotated, Any, Literal

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from api.schemas import ModelResponse, ReasonResponse, to_reasons
from src.features.kkbox_history import UserHistory
from src.models.kkbox_predictor import (
    KKBoxPredictor,
    UserPrediction,
    kkbox_model_folder,
    load_kkbox_predictor,
)
from src.models.model_store import list_versions

logger = logging.getLogger(__name__)

# DuckDB would refuse larger numbers than these column types can hold
Code = Annotated[int, Field(ge=-1, le=32_000)]
Count = Annotated[int, Field(ge=0, le=1_000_000)]
Flag = Literal[0, 1]

# Made up, not a real user
EXAMPLE_USER = {
    "user_id": "example",
    "as_of": "2017-02-28",
    "transactions": [
        {
            "payment_method_id": 38,
            "payment_plan_days": 30,
            "plan_list_price": 149,
            "actual_amount_paid": 149,
            "is_auto_renew": 0,
            "transaction_date": day,
            "membership_expire_date": end,
            "is_cancel": 0,
        }
        for day, end in (("2017-01-10", "2017-02-09"), ("2017-02-12", "2017-03-14"))
    ],
    "listening": [
        {
            "date": "2017-02-20",
            "num_25": 4,
            "num_50": 1,
            "num_75": 0,
            "num_985": 1,
            "num_100": 22,
            "num_unq": 25,
            "total_secs": 5400.0,
        }
    ],
    "member": {
        "city": 5,
        "bd": 28,
        "gender": "female",
        "registered_via": 9,
        "registration_init_time": "2015-06-01",
    },
}


class Transaction(BaseModel):
    """One row of KKBox's transactions, without the user ID."""

    model_config = ConfigDict(extra="forbid")

    payment_method_id: Code
    payment_plan_days: Count
    plan_list_price: Count
    actual_amount_paid: Count
    is_auto_renew: Flag
    transaction_date: date
    membership_expire_date: date
    is_cancel: Flag


class ListeningDay(BaseModel):
    """What the user played on one day."""

    model_config = ConfigDict(extra="forbid")

    date: date
    num_25: Count
    num_50: Count
    num_75: Count
    num_985: Count
    num_100: Count
    num_unq: Count
    total_secs: float = Field(allow_inf_nan=False)


class Member(BaseModel):
    """What the user entered at registration."""

    model_config = ConfigDict(extra="forbid")

    city: Code
    bd: int = Field(ge=-10_000, le=10_000, description="Age as entered by the user")
    gender: Literal["female", "male"] | None = None
    registered_via: Code
    registration_init_time: date


def _one_row_per_day(days: list[ListeningDay]) -> list[ListeningDay]:
    if len({day.date for day in days}) < len(days):
        raise ValueError("There must be one entry per day")
    return days


class User(BaseModel):
    """The history of one user, with the columns of the original files."""

    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"example": EXAMPLE_USER}
    )

    user_id: str = Field(min_length=1, max_length=50)
    as_of: date = Field(description="The prediction ignores everything after this day")
    transactions: list[Transaction] = Field(min_length=1, max_length=1000)
    listening: Annotated[
        list[ListeningDay], Field(max_length=1000), AfterValidator(_one_row_per_day)
    ] = Field(description="Only the last 90 days before as_of matter")
    member: Member | None = None

    def to_history(self) -> UserHistory:
        return UserHistory(
            transactions=pd.DataFrame([row.model_dump() for row in self.transactions]),
            logs=pd.DataFrame([row.model_dump() for row in self.listening]),
            member=self.member.model_dump() if self.member else None,
        )


class UserResponse(BaseModel):
    """The churn risk of one user and what to do about it."""

    user_id: str
    churn_risk: float = Field(description="Probability of churn, from 0 to 1")
    risk_level: str
    expected_benefit: float = Field(
        description="Expected revenue kept by an offer minus its cost, in New Taiwan "
        "dollars"
    )
    contact: bool = Field(description="Whether an offer is expected to pay off")
    reasons: list[ReasonResponse]
    model_version: str


def load_if_saved(config: dict[str, Any]) -> KKBoxPredictor | None:
    """Load the KKBox model, or return None if there is none.

    KKBox's data may not be passed on, so not everyone can train this model. The Telco
    part works without it. A damaged model is still an error.
    """
    if not list_versions(kkbox_model_folder(config)):
        logger.warning("No KKBox model found, so /kkbox is not available")
        return None
    version = config["datasets"]["kkbox"]["model_version"]
    predictor = load_kkbox_predictor(config, version)
    logger.info("Serving KKBox model %s", predictor.version)
    return predictor


def get_predictor(request: Request) -> KKBoxPredictor:
    if request.app.state.kkbox is None:
        raise HTTPException(503, "There is no KKBox model in this service")
    return request.app.state.kkbox


Predictor = Annotated[KKBoxPredictor, Depends(get_predictor)]
router = APIRouter(prefix="/kkbox", tags=["KKBox"])


@router.get("/model")
def kkbox_model_details(predictor: Predictor) -> ModelResponse:
    """Describe the KKBox model that is in use."""
    return ModelResponse.model_validate(predictor.metadata)


@router.post("/predict")
def predict_kkbox_user(user: User, predictor: Predictor) -> UserResponse:
    """Predict whether a user renews a membership that ends within a month."""
    prediction = predictor.predict_user(user.to_history(), user.as_of)
    return _to_response(user.user_id, prediction, predictor.version)


def _to_response(
    user_id: str, prediction: UserPrediction, version: str
) -> UserResponse:
    return UserResponse(
        user_id=user_id,
        churn_risk=round(prediction.churn_risk, 4),
        risk_level=prediction.risk_level,
        expected_benefit=round(prediction.expected_benefit, 2),
        contact=prediction.contact,
        reasons=to_reasons(prediction.reasons),
        model_version=version,
    )
