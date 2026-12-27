"""Phase 13: train a new Telco model with recent customers, and keep it if it is better.

Run from the project root with the virtual environment active, when
scripts.monitor_telco asks for it:

    python -m scripts.retrain_telco

The new model learns from the original customers and from recent ones with a known
outcome. Cross-validation on the recent customers decides: the new model is saved as a
new version only if its predictions are clearly closer to what really happened than
those of the current model. Use --dry-run to see the result without saving.
"""

import argparse
import logging
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from monitoring.health import MIN_CHURNERS
from monitoring.prediction_log import PredictionLog
from monitoring.telco import build_telco_reference, telco_log_path
from src.data.telco import TARGET_COLUMN
from src.data.telco_cleaning import clean_telco
from src.evaluation.metrics import brier_gain, churn_metrics
from src.models.model_store import ModelStoreError, save_model
from src.models.telco_models import FINAL_MODEL, build_tuned_model
from src.models.telco_predictor import load_telco_predictor, telco_model_folder
from src.models.telco_training import describe_training, train_final_model
from src.utils.config import load_config, resolve_path
from src.utils.logger import setup_logging
from src.utils.tracking import log_final_model, start_experiment

logger = logging.getLogger(__name__)

RISK = "current_risk"


def recent_customers(log: PredictionLog, version: str, days: int) -> pd.DataFrame:
    """Return recent customers with their outcome and the risk predicted for them."""
    customers, results = log.read(datetime.now(UTC) - timedelta(days=days), version)
    known = results["churned"].notna()
    if not known.any():
        return pd.DataFrame(columns=[TARGET_COLUMN, RISK])
    recent = clean_telco(customers[known].drop(columns=TARGET_COLUMN, errors="ignore"))
    recent[TARGET_COLUMN] = results.loc[known, "churned"].astype(int)
    recent[RISK] = results.loc[known, "churn_risk"]
    return recent


def balance_old_and_new(n_old: int, n_new: int) -> np.ndarray:
    """Let the recent customers count as much as all of the older ones together.

    Otherwise the few recent customers would hardly change the model.
    """
    total = n_old + n_new
    return np.repeat([total / (2 * n_old), total / (2 * n_new)], [n_old, n_new])


def combine(
    older: pd.DataFrame, recent: pd.DataFrame
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return all customers for learning, with their weights."""
    data = pd.concat([older, recent.drop(columns=RISK)], ignore_index=True)
    return data, balance_old_and_new(len(older), len(recent))


def candidate_risks(
    older: pd.DataFrame, recent: pd.DataFrame, seed: int
) -> np.ndarray:
    """Return the risks from new models, each for recent customers it never saw."""
    risks = np.empty(len(recent))
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    for learn, check in folds.split(recent, recent[TARGET_COLUMN]):
        data, weights = combine(older, recent.iloc[learn])
        model = build_tuned_model(FINAL_MODEL, seed).fit(
            data, data[TARGET_COLUMN], classifier__sample_weight=weights
        )
        risks[check] = model.predict_proba(recent.iloc[check])[:, 1]
    return risks


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retrain the Telco model.")
    parser.add_argument("--days", type=int, help="How many days to look back")
    parser.add_argument("--database", type=Path, help="Another prediction database")
    parser.add_argument("--dry-run", action="store_true", help="Do not save the model")
    return parser.parse_args()


def main() -> int:
    """Train a candidate, compare it with the current model and return the exit code."""
    arguments = parse_arguments()
    config = load_config()
    setup_logging(config["logging"]["level"])
    seed = config["random_seed"]
    telco = config["datasets"]["telco"]
    folder = resolve_path(telco["processed_dir"])
    days = arguments.days or config["monitoring"]["window_days"]

    try:
        current = load_telco_predictor(config, telco["model_version"])
        older = pd.concat(
            [
                pd.read_parquet(folder / f"{name}.parquet")
                for name in ("train", "validation")
            ],
            ignore_index=True,
        )
    except (ModelStoreError, FileNotFoundError) as error:
        logger.error("%s", error)
        return 1

    log = PredictionLog(arguments.database or telco_log_path(config))
    recent = recent_customers(log, current.version, days)
    churners = int(recent[TARGET_COLUMN].sum())
    if min(churners, len(recent) - churners) < MIN_CHURNERS:
        logger.error(
            "Only %d recent churners are known, at least %d are needed",
            churners,
            MIN_CHURNERS,
        )
        return 1

    logger.info("Comparing on %d recent customers", len(recent))
    churned = recent[TARGET_COLUMN].to_numpy()
    new_risks = candidate_risks(older, recent, seed)
    gain, low, high = brier_gain(churned, before=recent[RISK], after=new_risks)
    before = churn_metrics(churned, recent[RISK])
    after = churn_metrics(churned, new_risks)
    for name in ("brier", "roc_auc", "pr_auc"):
        logger.info("    %-8s %.3f -> %.3f", name, before[name], after[name])
    logger.info("Lower Brier by %.4f (95%% range %.4f to %.4f)", gain, low, high)

    if low <= 0:
        logger.info("The new model is not clearly better. Keeping %s", current.version)
        return 0
    if arguments.dry_run:
        logger.info("The new model is clearly better, but this is a dry run")
        return 0

    data, weights = combine(older, recent)
    trained = train_final_model(data, seed, weights)
    reference = build_telco_reference(data, trained.typical_risks)
    metadata = describe_training(trained, data, after, seed) | {
        "replaces": current.version,
        "recent_customers": len(recent),
    }
    version = save_model(
        telco_model_folder(config),
        {
            "model": trained.model,
            "explainer": trained.explainer,
            "reference": reference,
        },
        metadata,
    )
    start_experiment(resolve_path(config["mlflow"]["database"]), "telco-final-model")
    log_final_model(version, metadata)
    logger.info("Saved %s. Restart the service to use it", version)
    return 0


if __name__ == "__main__":
    sys.exit(main())
