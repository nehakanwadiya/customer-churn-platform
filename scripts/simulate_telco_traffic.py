"""Phase 13: make up production traffic to try out the monitoring.

Run from the project root with the virtual environment active, after
scripts.train_telco:

    python -m scripts.simulate_telco_traffic normal
    python -m scripts.simulate_telco_traffic changed

This is a simulation, not real data. "normal" uses customers from the test set as they
are. "changed" makes up a different market: more new customers with monthly contracts, a
higher price for fiber, and a competitor who wins over many fiber customers. Each
scenario has its own database, so real predictions stay untouched.
"""

import argparse
import logging
import sys

import numpy as np
import pandas as pd

from monitoring.prediction_log import PredictionLog
from monitoring.telco import telco_log_path
from src.data.telco import ID_COLUMN, TARGET_COLUMN, load_raw_telco
from src.models.telco_predictor import load_telco_predictor
from src.utils.config import load_config, resolve_path
from src.utils.logger import setup_logging

logger = logging.getLogger(__name__)

N_CUSTOMERS = 900
FIBER_PRICE_INCREASE = 15
FIBER_LOSS = 0.4  # Share of loyal fiber customers who leave for the competitor


def change_market(raw: pd.DataFrame, random: np.random.Generator) -> pd.DataFrame:
    """Return other customers, with a higher price and more churn for fiber."""
    monthly = raw["Contract"] == "Month-to-month"
    new = raw["tenure"].astype(int) <= 12
    weights = np.where(monthly & new, 4.0, 1.0)
    chosen = random.choice(
        len(raw), N_CUSTOMERS, replace=False, p=weights / weights.sum()
    )
    data = raw.iloc[chosen].reset_index(drop=True)

    fiber = data["InternetService"] == "Fiber optic"
    price = data["MonthlyCharges"].astype(float) + fiber * FIBER_PRICE_INCREASE
    data["MonthlyCharges"] = price.round(2).astype(str)
    leaves = random.random(len(data)) < FIBER_LOSS
    data.loc[fiber & leaves, TARGET_COLUMN] = "Yes"
    return data


def main() -> int:
    """Score the simulated customers, store the outcomes and return the exit code."""
    parser = argparse.ArgumentParser(description="Simulate Telco traffic.")
    parser.add_argument("scenario", choices=["normal", "changed"])
    scenario = parser.parse_args().scenario
    config = load_config()
    setup_logging(config["logging"]["level"])
    telco = config["datasets"]["telco"]

    test = pd.read_parquet(resolve_path(telco["processed_dir"]) / "test.parquet")
    raw = load_raw_telco(resolve_path(telco["raw_dir"]) / telco["raw_file"])
    raw = raw[raw[ID_COLUMN].isin(test[ID_COLUMN])].reset_index(drop=True)
    random = np.random.default_rng(config["random_seed"])
    if scenario == "changed":
        customers = change_market(raw, random)
    else:
        chosen = random.choice(len(raw), N_CUSTOMERS, replace=False)
        customers = raw.iloc[chosen].reset_index(drop=True)

    database = telco_log_path(config).with_name(f"telco_simulated_{scenario}.db")
    database.unlink(missing_ok=True)
    log = PredictionLog(database)
    predictor = load_telco_predictor(config, telco["model_version"])
    outcomes = customers.pop(TARGET_COLUMN) == "Yes"
    log.add_predictions(customers, predictor.predict(customers), predictor.version)
    log.add_outcomes(dict(zip(customers[ID_COLUMN], outcomes, strict=True)))
    logger.info("Simulated %d customers in %s", len(customers), database)
    return 0


if __name__ == "__main__":
    sys.exit(main())
