"""Train the final Telco model, for the first training run and for every later one."""

import platform
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.data.telco import TARGET_COLUMN
from src.evaluation.cross_validation import out_of_fold_probabilities
from src.models.explanations import LinearExplainer
from src.models.telco_models import FINAL_MODEL, build_tuned_model
from src.utils.config import PROJECT_ROOT


@dataclass(frozen=True)
class TrainedModel:
    """A new model with what is needed to explain and monitor it."""

    model: Pipeline
    explainer: LinearExplainer
    typical_risks: np.ndarray  # For the training customers, each unseen when scored


def train_final_model(
    data: pd.DataFrame, seed: int, weights: np.ndarray | None = None
) -> TrainedModel:
    """Train the final model. ``weights`` lets some customers count more."""
    target = data[TARGET_COLUMN]
    folds = StratifiedKFold(5, shuffle=True, random_state=seed + 1)
    options = {} if weights is None else {"classifier__sample_weight": weights}
    model = build_tuned_model(FINAL_MODEL, seed)
    typical_risks = out_of_fold_probabilities(model, data, target, folds, options)
    model.fit(data, target, **options)
    return TrainedModel(model, LinearExplainer(model, data), typical_risks)


def describe_training(
    trained: TrainedModel, data: pd.DataFrame, metrics: dict[str, float], seed: int
) -> dict[str, Any]:
    """Collect what is needed to repeat a training run and to judge the model."""
    settings = trained.model.named_steps["classifier"].get_params()
    return {
        "model": FINAL_MODEL,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": current_commit(),
        "python_version": platform.python_version(),
        "training_rows": len(data),
        "training_churn_rate": round(float(data[TARGET_COLUMN].mean()), 4),
        "seed": seed,
        "settings": {
            name: settings[name] for name in ("alpha", "l1_ratio", "solver", "max_iter")
        },
        "test_metrics": {name: round(value, 4) for name, value in metrics.items()},
    }


def current_commit() -> str:
    """Return the Git commit of the code, or "unknown" without Git."""
    try:
        result = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--abbrev=12"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip()
