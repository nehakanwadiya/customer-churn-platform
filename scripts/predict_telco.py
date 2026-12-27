"""Phase 10: predict churn for a file with Telco customers.

Run from the project root with the virtual environment active, after
scripts.train_telco:

    python -m scripts.predict_telco customers.csv

The file needs the same columns as the original dataset. A Churn column is ignored.
Writes one row per customer, with the highest expected benefit first.
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from src.data.telco import load_raw_telco
from src.models.model_store import ModelStoreError
from src.models.telco_predictor import (
    CustomerPrediction,
    InvalidCustomerError,
    load_telco_predictor,
)
from src.utils.config import load_config, resolve_path
from src.utils.logger import setup_logging

logger = logging.getLogger(__name__)


def to_table(predictions: list[CustomerPrediction]) -> pd.DataFrame:
    """Return one row per customer, with the most worthwhile customers first."""
    rows = []
    for prediction in predictions:
        row = {
            "customerID": prediction.customer_id,
            "churn_risk": round(prediction.churn_risk, 4),
            "risk_level": prediction.risk_level,
            "expected_benefit": round(prediction.expected_benefit, 2),
            "contact": prediction.contact,
        }
        for number, reason in enumerate(prediction.reasons, start=1):
            direction = "raises" if reason.effect > 0 else "lowers"
            row[f"reason_{number}"] = f"{reason.feature}={reason.value} ({direction})"
        rows.append(row)
    return pd.DataFrame(rows).sort_values("expected_benefit", ascending=False)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict churn for Telco customers.")
    parser.add_argument("input", type=Path, help="CSV file with customers")
    parser.add_argument("--output", type=Path, help="Where to write the predictions")
    return parser.parse_args()


def main() -> int:
    """Score the customers and return the exit code."""
    arguments = parse_arguments()
    config = load_config()
    setup_logging(config["logging"]["level"])
    telco = config["datasets"]["telco"]
    default_output = resolve_path(telco["processed_dir"]) / "predictions.csv"
    output = arguments.output or default_output

    try:
        predictor = load_telco_predictor(config, telco["model_version"])
        predictions = predictor.predict(load_raw_telco(arguments.input))
    except ModelStoreError as error:
        logger.error("%s. Run scripts.train_telco first.", error)
        return 1
    except (FileNotFoundError, InvalidCustomerError) as error:
        logger.error("Cannot score %s. %s", arguments.input, error)
        return 1
    if not predictions:
        logger.error("%s contains no customers", arguments.input)
        return 1

    table = to_table(predictions)
    table.to_csv(output, index=False)
    logger.info("Scored %d customers with model %s", len(table), predictor.version)
    logger.info("Worth contacting: %d", table["contact"].sum())
    logger.info("Predictions saved to %s", output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
