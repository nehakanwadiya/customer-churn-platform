"""Hyperparameter tuning with Optuna, shared by both datasets."""

from collections.abc import Callable
from typing import Any

import optuna
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import average_precision_score
from sklearn.model_selection import BaseCrossValidator, cross_val_score

from src.evaluation.cross_validation import PARALLEL_FOLDS


def tune_model(
    build: Callable[[optuna.Trial], BaseEstimator],
    data: pd.DataFrame,
    target: pd.Series,
    folds: BaseCrossValidator,
    n_trials: int,
    seed: int,
) -> optuna.Study:
    """Search for the settings with the best cross-validated PR-AUC.

    ``build`` receives an Optuna trial, picks settings from it and returns a model.
    The sampler learns from earlier trials where good settings are likely to be.
    """

    def objective(trial: optuna.Trial) -> float:
        scores = cross_val_score(
            build(trial),
            data,
            target,
            cv=folds,
            scoring="average_precision",
            n_jobs=PARALLEL_FOLDS,
            error_score="raise",
        )
        return scores.mean()

    return _run_study(objective, n_trials, seed)


def tune_on_later_data(
    build: Callable[[optuna.Trial], BaseEstimator],
    training: tuple[pd.DataFrame, pd.Series],
    later: tuple[pd.DataFrame, pd.Series],
    n_trials: int,
    seed: int,
) -> optuna.Study:
    """Search for the settings with the best PR-AUC on customers from a later month.

    Both groups are pairs of features and outcomes.
    """

    def objective(trial: optuna.Trial) -> float:
        model = build(trial).fit(*training)
        return average_precision_score(later[1], model.predict_proba(later[0])[:, 1])

    return _run_study(objective, n_trials, seed)


def best_settings(
    study: optuna.Study,
    name: str,
    suggest: Callable[[optuna.trial.BaseTrial, str], dict[str, Any]],
) -> dict[str, Any]:
    """Return all settings of the best trial, also the fixed ones.

    Numbers keep three significant digits. More would suggest false precision.
    """
    best = suggest(optuna.trial.FixedTrial(study.best_params), name)
    return {
        setting: float(f"{value:.3g}") if isinstance(value, float) else value
        for setting, value in best.items()
    }


def _run_study(
    objective: Callable[[optuna.Trial], float], n_trials: int, seed: int
) -> optuna.Study:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(objective, n_trials=n_trials)
    return study
