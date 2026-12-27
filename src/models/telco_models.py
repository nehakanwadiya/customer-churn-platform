"""The algorithms compared on the Telco data, each with its preprocessing."""

from typing import Any

import yaml
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.features.telco_preprocessor import build_preprocessor
from src.utils.config import PROJECT_ROOT

TUNED_SETTINGS_PATH = PROJECT_ROOT / "configs" / "telco_tuned_settings.yaml"
BASELINE = "Baseline (no model)"
LOGISTIC_REGRESSION = "Logistic Regression"
MODEL_NAMES = (
    LOGISTIC_REGRESSION,
    "Decision Tree",
    "Random Forest",
    "HistGradientBoosting",
    "XGBoost",
    "LightGBM",
    "CatBoost",
)

# Chosen in reports/telco_evaluation.md
FINAL_MODEL = LOGISTIC_REGRESSION


def build_model(
    name: str,
    seed: int,
    churn_weight: float = 1.0,
    settings: dict[str, Any] | None = None,
) -> Pipeline:
    """Return an untrained pipeline.

    ``churn_weight`` is how much one churner counts compared with one customer who
    stayed. 1 means no correction for class imbalance. ``settings`` replaces the
    library's default settings, for example with tuned ones.
    """
    preprocessor = build_preprocessor(for_linear_model=name == LOGISTIC_REGRESSION)
    classifier = _build_classifier(name, seed, churn_weight)
    classifier.set_params(**(settings or {}))
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def build_tuned_model(name: str, seed: int) -> Pipeline:
    """Return an untrained pipeline with the settings that tuning found."""
    tuned = yaml.safe_load(TUNED_SETTINGS_PATH.read_text(encoding="utf-8"))
    if name not in tuned:
        raise ValueError(f"No tuned settings for model: {name}")
    return build_model(name, seed, settings=tuned[name])


def _build_classifier(name: str, seed: int, churn_weight: float) -> ClassifierMixin:
    # Each model uses one thread, because the cross-validation folds run in parallel.
    weights = {0: 1.0, 1: churn_weight}
    match name:
        case "Baseline (no model)":
            return DummyClassifier(strategy="prior")
        case "Logistic Regression":
            return LogisticRegression(
                class_weight=weights, max_iter=1000, random_state=seed
            )
        case "Decision Tree":
            return DecisionTreeClassifier(class_weight=weights, random_state=seed)
        case "Random Forest":
            return RandomForestClassifier(class_weight=weights, random_state=seed)
        case "HistGradientBoosting":
            return HistGradientBoostingClassifier(
                class_weight=weights, random_state=seed
            )
        case "XGBoost":
            return XGBClassifier(
                scale_pos_weight=churn_weight, random_state=seed, n_jobs=1
            )
        case "LightGBM":
            return LGBMClassifier(
                class_weight=weights, random_state=seed, n_jobs=1, verbose=-1
            )
        case "CatBoost":
            return CatBoostClassifier(
                scale_pos_weight=churn_weight,
                random_seed=seed,
                thread_count=1,
                verbose=False,
                allow_writing_files=False,
            )
    raise ValueError(f"Unknown model: {name}")
