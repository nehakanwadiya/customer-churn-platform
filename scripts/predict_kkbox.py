"""KKBox: predict the churn risk of all users whose membership ends in a month.

Run from the project root with the virtual environment active, after
scripts.train_kkbox:

    python -m scripts.predict_kkbox
    python -m scripts.predict_kkbox --month 2017-02

Without --month it uses the month of the new users in configs/config.yaml. Writes one
row per user next to the prepared KKBox data. That file is under the rules of the
competition, so do not share it.
"""

import argparse
import logging
import sys
from datetime import date, datetime

from src.data.kkbox import USER_ID, kkbox_files
from src.data.kkbox_months import kkbox_months, load_months
from src.models.kkbox_predictor import load_kkbox_predictor, predictions_path
from src.models.model_store import ModelStoreError
from src.utils.config import load_config
from src.utils.logger import setup_logging

logger = logging.getLogger(__name__)

# What the users in a group have in common, for the dashboard
KEPT_FEATURES = ["auto_renew", "cancelled", "plan_days", "transactions", "days_30"]


def read_month(text: str) -> date:
    """Read a month such as 2017-03."""
    return datetime.strptime(text, "%Y-%m").date()


def main(arguments: list[str] | None = None) -> int:
    """Score the users, save the result and return the exit code."""
    parser = argparse.ArgumentParser(description="Predict the churn of KKBox users.")
    parser.add_argument("--month", type=read_month, help="For example 2017-03")
    month = parser.parse_args(arguments).month
    config = load_config()
    setup_logging(config["logging"]["level"])
    files = kkbox_files(config)
    month = month or kkbox_months(config).new
    try:
        predictor = load_kkbox_predictor(
            config, config["datasets"]["kkbox"]["model_version"]
        )
        users = load_months(files, [month])
    except (ModelStoreError, FileNotFoundError) as error:
        logger.error("%s", error)
        return 1

    scores = predictor.score(users).assign(monthly_price=predictor.monthly_price(users))
    result = users[[USER_ID, *KEPT_FEATURES]].join(scores)
    path = predictions_path(files, month, predictor.version)
    path.parent.mkdir(exist_ok=True)
    result.sort_values("expected_benefit", ascending=False).to_parquet(
        path, index=False
    )

    contact = scores["contact"]
    logger.info(
        "Scored %s users of %s. An offer pays off for %s of them (%.1f%%)",
        f"{len(users):,}",
        f"{month:%B %Y}",
        f"{contact.sum():,}",
        100 * contact.mean(),
    )
    logger.info("Predictions saved to %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
