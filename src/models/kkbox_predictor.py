"""Turn KKBox users into churn risks, decisions and reasons.

This is the only code path for predictions, for all users of a month as well as for a
single one.
"""

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.data.kkbox import KKBoxFiles
from src.features.kkbox_features import FEATURES
from src.features.kkbox_history import UserHistory, features_from_history
from src.models.explanations import LightGBMExplainer, Reason
from src.models.model_store import list_versions, load_model, read_metadata
from src.models.retention import RetentionOffer
from src.models.risk_levels import RISK_LEVELS
from src.utils.config import resolve_path

DAYS_PER_MONTH = 30
HIGHEST_PRICE = 2  # Times the usual price. A plan of one day would seem far too dear


@dataclass(frozen=True)
class UserPrediction:
    """What we know about one user after scoring."""

    churn_risk: float
    risk_level: str
    expected_benefit: float  # Of a retention offer, in Taiwan dollars
    contact: bool
    reasons: list[Reason]


class KKBoxPredictor:
    """Score KKBox users with a trained model."""

    def __init__(
        self,
        model: Pipeline,
        offer: RetentionOffer,
        usual_price: float,
        version: str = "unsaved",
        metadata: dict[str, Any] | None = None,
        reference: dict[str, Any] | None = None,
    ) -> None:
        self.version = version
        self.metadata = metadata or {}
        self.reference = reference or {}  # The training users, for monitoring
        self._model = model
        self._explainer = LightGBMExplainer(model)
        self._offer = offer
        self._usual_price = usual_price

    def score(self, features: pd.DataFrame) -> pd.DataFrame:
        """Return the risk and the decision for many users, in the same order."""
        risks = self._model.predict_proba(features[list(FEATURES)])[:, 1]
        benefits = self._offer.expected_benefit(risks, self.monthly_price(features))
        names, minimums = zip(*RISK_LEVELS, strict=True)
        levels = np.select([risks >= limit for limit in minimums], names, default="")
        return pd.DataFrame(
            {
                "churn_risk": risks,
                "risk_level": levels,
                "expected_benefit": benefits,
                "contact": benefits > 0,
            },
            index=features.index,
        )

    def monthly_price(self, features: pd.DataFrame) -> pd.Series:
        """Return what a user pays per month. Free users would pay the usual price."""
        price = features["paid_per_day"].astype(float) * DAYS_PER_MONTH
        price = price.where(price > 0, self._usual_price)
        return price.clip(upper=HIGHEST_PRICE * self._usual_price)

    def explain(self, features: pd.DataFrame, n_reasons: int = 3) -> list[list[Reason]]:
        """Return the strongest reasons for the risk of each user."""
        return self._explainer.top_reasons(features[list(FEATURES)], n_reasons)

    def contributions(self, features: pd.DataFrame) -> pd.DataFrame:
        """Return how much each feature moves the risk of each user."""
        return self._explainer.contributions(features[list(FEATURES)])

    def predict_user(
        self, history: UserHistory, as_of: date, n_reasons: int = 3
    ) -> UserPrediction:
        """Score one user from the raw history.

        Raises InvalidHistoryError if the membership does not end within a month.
        """
        features = features_from_history(history, as_of)
        result = self.score(features).iloc[0]
        return UserPrediction(
            churn_risk=float(result["churn_risk"]),
            risk_level=str(result["risk_level"]),
            expected_benefit=float(result["expected_benefit"]),
            contact=bool(result["contact"]),
            reasons=self.explain(features, n_reasons)[0],
        )


def kkbox_model_folder(config: dict[str, Any]) -> Path:
    """Return the folder with all saved versions of the KKBox model."""
    return resolve_path(config["paths"]["models"]) / "kkbox"


def versions_tested_on(config: dict[str, Any], month: str) -> list[dict[str, Any]]:
    """Describe all saved versions that were tested on a month such as 2017-02.

    With every further look at a test month, its results can become slightly too good.
    """
    folder = kkbox_model_folder(config)
    versions = [read_metadata(folder, version) for version in list_versions(folder)]
    return [version for version in versions if version["test_month"] == month]


def predictions_path(files: KKBoxFiles, month: date, version: str) -> Path:
    """Return the file with the predictions of one model for all users of a month."""
    return files.processed / "predictions" / f"{month:%Y-%m}_{version}.parquet"


def load_kkbox_predictor(config: dict[str, Any], version: str) -> KKBoxPredictor:
    """Load a saved version, with the retention offer from the config."""
    kkbox = config["datasets"]["kkbox"]
    saved = load_model(kkbox_model_folder(config), version)
    return KKBoxPredictor(
        model=saved.artifact["model"],
        offer=RetentionOffer(**kkbox["retention_offer"]),
        usual_price=kkbox["usual_monthly_price"],
        version=saved.version,
        metadata=saved.metadata,
        reference=saved.artifact.get("reference"),
    )
