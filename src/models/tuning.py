"""Hyperparameter tuning with Optuna, shared by both datasets."""

from collections.abc import Callable

import optuna
import pandas as pd
from sklearn.base import BaseEstimator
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

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(objective, n_trials=n_trials)
    return study
