"""The algorithms compared on the KKBox data, each with its preprocessing."""

from typing import Any

import numpy as np
import yaml
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.features.kkbox_features import CATEGORICAL_FEATURES, FEATURES
from src.utils.config import PROJECT_ROOT

TUNED_SETTINGS_PATH = PROJECT_ROOT / "configs" / "kkbox_tuned_settings.yaml"
SIMPLE_RULE = "Simple rule"
LOGISTIC_REGRESSION = "Logistic Regression"
MODEL_NAMES = (
    SIMPLE_RULE,
    LOGISTIC_REGRESSION,
    "Random Forest",
    "XGBoost",
    "LightGBM",
    "CatBoost",
)
# What someone could look up by hand. A useful model must be clearly better.
RULE_FEATURES = ["auto_renew", "cancelled", "plan_days"]
THREADS = 4  # One model at a time uses all physical cores

# Chosen in reports/kkbox_tuning.md
FINAL_MODEL = "LightGBM"


def build_model(
    name: str, seed: int, settings: dict[str, Any] | None = None
) -> Pipeline:
    """Return an untrained pipeline. ``settings`` replaces the defaults."""
    classifier = _build_classifier(name, seed)
    classifier.set_params(**(settings or {}))
    return Pipeline(
        [("preprocessor", _build_preprocessor(name)), ("classifier", classifier)]
    )


def build_tuned_model(name: str, seed: int) -> Pipeline:
    """Return an untrained pipeline with the settings that were best after tuning."""
    tuned = yaml.safe_load(TUNED_SETTINGS_PATH.read_text(encoding="utf-8"))
    if name not in tuned:
        raise ValueError(f"No tuned settings for model: {name}")
    return build_model(name, seed, settings=tuned[name])


def _build_preprocessor(name: str) -> ColumnTransformer:
    if name == SIMPLE_RULE:
        columns = [("rule", "passthrough", RULE_FEATURES)]
    elif name == LOGISTIC_REGRESSION:
        numeric = [column for column in FEATURES if column not in CATEGORICAL_FEATURES]
        # Many features have a few very large values, which the logarithm brings closer
        scale = make_pipeline(
            FunctionTransformer(_signed_log, feature_names_out="one-to-one"),
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
        )
        codes = OneHotEncoder(min_frequency=1000, handle_unknown="infrequent_if_exist")
        columns = [
            ("numeric", scale, numeric),
            ("codes", codes, list(CATEGORICAL_FEATURES)),
        ]
    else:
        # Trees need no scaling, handle missing values and can split the codes
        columns = [("all", "passthrough", list(FEATURES))]
    return ColumnTransformer(columns, verbose_feature_names_out=False)


def _signed_log(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log1p(np.abs(values))


def _build_classifier(name: str, seed: int) -> ClassifierMixin:
    match name:
        case "Simple rule":
            return DecisionTreeClassifier(max_depth=4, min_samples_leaf=1000)
        case "Logistic Regression":
            return LogisticRegression(max_iter=300, random_state=seed)
        case "Random Forest":
            return RandomForestClassifier(
                n_estimators=100,
                min_samples_leaf=50,
                max_samples=0.3,  # Each tree sees a part of the users, to save time
                random_state=seed,
                n_jobs=THREADS,
            )
        case "XGBoost":
            return XGBClassifier(
                n_estimators=300, learning_rate=0.1, random_state=seed, n_jobs=THREADS
            )
        case "LightGBM":
            return LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                random_state=seed,
                n_jobs=THREADS,
                verbose=-1,
            )
        case "CatBoost":
            return CatBoostClassifier(
                iterations=500,
                learning_rate=0.1,
                random_seed=seed,
                thread_count=THREADS,
                verbose=False,
                allow_writing_files=False,
            )
    raise ValueError(f"Unknown model: {name}")
