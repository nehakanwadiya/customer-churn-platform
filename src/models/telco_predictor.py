"""Turn raw Telco customers into churn risks, decisions and reasons.

This is the only code path for predictions. The batch script, the API and the
dashboard all use it, with the same checks and cleaning as in training.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from src.data.telco import ID_COLUMN, check_customers
from src.data.telco_cleaning import clean_telco
from src.models.explanations import LinearExplainer, Reason
from src.models.model_store import load_model
from src.models.retention import RetentionOffer
from src.utils.config import resolve_path

# Risk levels for reports and the dashboard, from the highest to the lowest
RISK_LEVELS = (("High", 0.5), ("Medium", 0.25), ("Low", 0.0))


class InvalidCustomerError(ValueError):
    """Raised when customer data does not match what the model was trained on."""


@dataclass(frozen=True)
class CustomerPrediction:
    """What we know about one customer after scoring."""

    customer_id: str
    churn_risk: float
    risk_level: str
    expected_benefit: float  # Of a retention offer, in dollars
    contact: bool
    reasons: list[Reason]


class TelcoPredictor:
    """Score customers with a trained model."""

    def __init__(
        self,
        model: Pipeline,
        explainer: LinearExplainer,
        offer: RetentionOffer,
        version: str = "unsaved",
        metadata: dict[str, Any] | None = None,
        reference: dict[str, Any] | None = None,
    ) -> None:
        self.version = version
        self.metadata = metadata or {}
        self.reference = reference or {}  # The training customers, for monitoring
        self._model = model
        self._explainer = explainer
        self._offer = offer

    def predict(
        self, raw: pd.DataFrame, n_reasons: int = 3
    ) -> list[CustomerPrediction]:
        """Score customers in the format of the raw CSV file, as text.

        Raises InvalidCustomerError if any value is not allowed.
        """
        if raw.empty:
            return []
        failed = [result for result in check_customers(raw) if not result.passed]
        if failed:
            problems = "; ".join(f"{result.name}: {result.detail}" for result in failed)
            raise InvalidCustomerError(problems)

        customers = clean_telco(raw)
        risks = self._model.predict_proba(customers)[:, 1]
        benefits = self._offer.expected_benefit(risks, customers["MonthlyCharges"])
        reasons = self._explainer.top_reasons(customers, n_reasons)
        return [
            CustomerPrediction(
                customer_id=customer_id,
                churn_risk=float(risk),
                risk_level=risk_level(risk),
                expected_benefit=float(benefit),
                contact=bool(benefit > 0),
                reasons=why,
            )
            for customer_id, risk, benefit, why in zip(
                customers[ID_COLUMN], risks, benefits, reasons, strict=True
            )
        ]


def risk_level(risk: float) -> str:
    """Return the name of the level that a churn risk belongs to."""
    return next(name for name, minimum in RISK_LEVELS if risk >= minimum)


def telco_model_folder(config: dict[str, Any]) -> Path:
    """Return the folder with all saved versions of the Telco model."""
    return resolve_path(config["paths"]["models"]) / "telco"


def load_telco_predictor(config: dict[str, Any], version: str) -> TelcoPredictor:
    """Load a saved version, with the retention offer from the config."""
    saved = load_model(telco_model_folder(config), version)
    return TelcoPredictor(
        model=saved.artifact["model"],
        explainer=saved.artifact["explainer"],
        offer=RetentionOffer(**config["datasets"]["telco"]["retention_offer"]),
        version=saved.version,
        metadata=saved.metadata,
        reference=saved.artifact.get("reference"),
    )
