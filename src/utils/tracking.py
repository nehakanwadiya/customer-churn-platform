"""Experiment tracking with MLflow, stored in a local database file."""

import logging
from pathlib import Path

import mlflow
import optuna


def start_experiment(database: Path, name: str) -> None:
    """Record the runs that follow under the given experiment name."""
    logging.getLogger("alembic").setLevel(logging.WARNING)  # Database setup messages
    mlflow.set_tracking_uri(f"sqlite:///{database.as_posix()}")
    mlflow.set_experiment(name)


def log_study(study: optuna.Study, model_name: str, metrics: dict[str, float]) -> None:
    """Record a tuned model as one run, with every trial as a run inside it."""
    with mlflow.start_run(run_name=model_name):
        mlflow.log_params(study.best_params)
        mlflow.log_metrics(metrics)
        for trial in study.trials:
            with mlflow.start_run(run_name=f"Trial {trial.number}", nested=True):
                mlflow.log_params(trial.params)
                mlflow.log_metric("tuning_pr_auc", trial.value)
