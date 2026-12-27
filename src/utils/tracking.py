"""Experiment tracking with MLflow, stored in a local database file."""

import logging
from pathlib import Path
from typing import Any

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


def log_final_model(version: str, metadata: dict[str, Any]) -> None:
    """Record the training run of a saved model version."""
    with mlflow.start_run(run_name=f"{metadata['model']} {version}"):
        mlflow.set_tags({"version": version, "git_commit": metadata["git_commit"]})
        mlflow.log_params(metadata["settings"] | {"seed": metadata["seed"]})
        mlflow.log_metrics(
            {f"test_{name}": value for name, value in metadata["test_metrics"].items()}
        )
        mlflow.log_dict(metadata, "metadata.json")
