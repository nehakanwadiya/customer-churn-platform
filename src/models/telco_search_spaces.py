"""The settings that tuning may try for each Telco model.

The model comparison showed that the tree-based models overfit, so their ranges lean
towards simple models: shallow trees, larger leaves and slower learning.
"""

from typing import Any

from optuna.trial import BaseTrial

from src.models.telco_models import LOGISTIC_REGRESSION

TUNED_MODELS = (LOGISTIC_REGRESSION, "CatBoost", "LightGBM", "Random Forest")


def suggest_settings(trial: BaseTrial, name: str) -> dict[str, Any]:
    """Pick one combination of settings for the model."""

    def number(setting: str, low: float, high: float, log: bool = False) -> float:
        return trial.suggest_float(setting, low, high, log=log)

    def whole(setting: str, low: int, high: int, log: bool = False) -> int:
        return trial.suggest_int(setting, low, high, log=log)

    match name:
        case "Logistic Regression":
            return {
                # Strength of regularization: larger means a simpler model
                "alpha": number("alpha", 0.01, 300, log=True),
                # 0 shrinks all coefficients (L2), 1 removes weak features (L1)
                "l1_ratio": number("l1_ratio", 0, 1),
                "solver": "saga",  # The only solver that supports any l1_ratio
                "max_iter": 5000,
            }
        case "Random Forest":
            return {
                "n_estimators": 200,
                "max_depth": whole("max_depth", 3, 15),
                "min_samples_leaf": whole("min_samples_leaf", 1, 50, log=True),
                "max_features": number("max_features", 0.1, 0.8),
            }
        case "LightGBM":
            return {
                "n_estimators": whole("n_estimators", 50, 600, log=True),
                "learning_rate": number("learning_rate", 0.01, 0.2, log=True),
                "num_leaves": whole("num_leaves", 3, 31, log=True),
                "min_child_samples": whole("min_child_samples", 5, 100, log=True),
                "colsample_bytree": number("colsample_bytree", 0.3, 1),
                "subsample": number("subsample", 0.5, 1),
                "subsample_freq": 1,  # Without this, LightGBM ignores subsample
                "reg_lambda": number("reg_lambda", 0.01, 30, log=True),
            }
        case "CatBoost":
            return {
                "iterations": whole("iterations", 50, 600, log=True),
                "learning_rate": number("learning_rate", 0.01, 0.2, log=True),
                "depth": whole("depth", 2, 6),
                "l2_leaf_reg": number("l2_leaf_reg", 1, 30, log=True),
            }
    raise ValueError(f"No search space for model: {name}")
