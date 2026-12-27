"""Explain the predictions of a churn model. Shared by both datasets."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


@dataclass(frozen=True)
class Reason:
    """One feature that moves a customer's risk away from the average."""

    feature: str
    value: Any
    effect: float  # In log-odds: above 0 raises the churn risk, below 0 lowers it


class Explainer(ABC):
    """Find the features that matter most for a single prediction."""

    @abstractmethod
    def contributions(self, data: pd.DataFrame) -> pd.DataFrame:
        """Return SHAP values: one row per customer and one column per feature."""

    def top_reasons(self, data: pd.DataFrame, n_reasons: int) -> list[list[Reason]]:
        """Return the features with the strongest effect for each customer."""
        contributions = self.contributions(data)
        features = contributions.columns
        reasons = []
        for position, effects in enumerate(contributions.to_numpy()):
            strongest = np.argsort(-np.abs(effects), kind="stable")[:n_reasons]
            customer = data.iloc[position].map(_plain)
            reasons.append(
                [
                    Reason(features[i], customer[features[i]], float(effects[i]))
                    for i in strongest
                ]
            )
        return reasons


class LinearExplainer(Explainer):
    """Compute SHAP values: how much each feature adds to a prediction.

    For a linear model they have a simple exact formula: the coefficient times the
    distance from the average training customer. The tests check it against the shap
    library, which is slow to load and therefore not needed for predictions.
    """

    def __init__(self, model: Pipeline, background: pd.DataFrame) -> None:
        self._preprocessor = model.named_steps["preprocessor"]
        self._coefficients = model.named_steps["classifier"].coef_[0]
        encoded = self._preprocessor.transform(background)
        self._average = encoded.mean()
        self._features = original_features(encoded.columns, background.columns)

    def contributions(self, data: pd.DataFrame) -> pd.DataFrame:
        """Return one row per customer and one column per original feature.

        The parts of a feature that was split into several columns, such as the
        contract type, are added up again.
        """
        _, effects = self.encoded_contributions(data)
        return effects.T.groupby(self._features, sort=False).sum().T

    def encoded_contributions(
        self, data: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return the encoded columns that the model receives, and their effects."""
        encoded = self._preprocessor.transform(data)
        return encoded, (encoded - self._average) * self._coefficients


class LightGBMExplainer(Explainer):
    """Compute the SHAP values of a LightGBM model, which can do this by itself."""

    def __init__(self, model: Pipeline) -> None:
        self._preprocessor = model.named_steps["preprocessor"]
        self._booster = model.named_steps["classifier"].booster_
        self._features = list(self._preprocessor.get_feature_names_out())

    def contributions(self, data: pd.DataFrame) -> pd.DataFrame:
        """Return one row per customer and one column per feature."""
        effects = self._booster.predict(
            self._preprocessor.transform(data), pred_contrib=True
        )
        # The last column is the average prediction, which is the same for everyone
        return pd.DataFrame(effects[:, :-1], columns=self._features, index=data.index)


def effects_by_value(
    values: pd.Series, effects: pd.Series, n_groups: int = 6
) -> pd.Series:
    """Return the average effect for small to large values of one feature.

    A feature with few different values gets one group for each of them. Otherwise the
    groups have about the same number of customers.
    """
    if values.nunique() <= n_groups:
        groups = values.map("{:g}".format, na_action="ignore")
        order = [f"{value:g}" for value in sorted(values.dropna().unique())]
    else:
        ranges = pd.qcut(values, n_groups, duplicates="drop", precision=1)
        lowest = values.min()
        names = {
            part: f"{max(part.left, lowest):,.4g} to {part.right:,.4g}"
            for part in ranges.cat.categories
        }
        groups = ranges.map(names).astype(object)
        order = list(names.values())
    if values.isna().any():
        groups = groups.fillna("missing")
        order.append("missing")
    return effects.groupby(groups).mean().reindex(order)


def _plain(value: Any) -> Any:
    """Turn a NumPy number into a normal one, so that 2 stays 2 and not 2.0."""
    return value.item() if isinstance(value, np.generic) else value


def original_features(encoded: pd.Index, original: pd.Index) -> list[str]:
    """Find the original feature of each encoded column.

    For example, ``Contract_One year`` comes from ``Contract``.
    """
    features = []
    for column in encoded:
        matches = [
            name for name in original if column == name or column.startswith(f"{name}_")
        ]
        if not matches:
            raise ValueError(f"No original feature found for column: {column}")
        features.append(max(matches, key=len))
    return features
