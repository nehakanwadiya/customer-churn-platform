"""The settings that tuning may try for each KKBox model."""

from typing import Any

from optuna.trial import BaseTrial

TUNED_MODELS = ("LightGBM", "CatBoost")


def suggest_settings(trial: BaseTrial, name: str) -> dict[str, Any]:
    """Pick one combination of settings for the model."""

    def number(setting: str, low: float, high: float, log: bool = False) -> float:
        return trial.suggest_float(setting, low, high, log=log)

    def whole(setting: str, low: int, high: int, log: bool = False) -> int:
        return trial.suggest_int(setting, low, high, log=log)

    match name:
        case "LightGBM":
            return {
                "n_estimators": whole("n_estimators", 150, 800, log=True),
                "learning_rate": number("learning_rate", 0.02, 0.15, log=True),
                "num_leaves": whole("num_leaves", 15, 255, log=True),
                "min_child_samples": whole("min_child_samples", 20, 1000, log=True),
                "colsample_bytree": number("colsample_bytree", 0.3, 1),
                "subsample": number("subsample", 0.5, 1),
                "subsample_freq": 1,  # Without this, LightGBM ignores subsample
                "reg_lambda": number("reg_lambda", 0.01, 30, log=True),
            }
        case "XGBoost":
            return {
                "n_estimators": whole("n_estimators", 150, 800, log=True),
                "learning_rate": number("learning_rate", 0.02, 0.15, log=True),
                "max_depth": whole("max_depth", 4, 10),
                "min_child_weight": number("min_child_weight", 1, 200, log=True),
                "colsample_bytree": number("colsample_bytree", 0.3, 1),
                "subsample": number("subsample", 0.5, 1),
                "reg_lambda": number("reg_lambda", 0.01, 30, log=True),
            }
        case "CatBoost":
            return {
                # More or deeper trees would take several times longer to train
                "iterations": whole("iterations", 200, 700, log=True),
                "learning_rate": number("learning_rate", 0.03, 0.2, log=True),
                "depth": whole("depth", 4, 8),
                "l2_leaf_reg": number("l2_leaf_reg", 1, 30, log=True),
            }
    raise ValueError(f"No search space for model: {name}")
