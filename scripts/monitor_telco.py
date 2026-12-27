"""Phase 13: check whether the Telco model still works well for recent customers.

Run from the project root with the virtual environment active, for example once a
week:

    python -m scripts.monitor_telco

When you know which customers churned, add a CSV file with the columns customerID and
Churn (Yes or No):

    python -m scripts.monitor_telco --outcomes outcomes.csv

Reads the predictions that the service stored and writes reports/telco_monitoring.md
with a chart. The exit code is 0 if all is well or needs a closer look, 2 if the model
should be retrained and 1 after an error, so that a scheduler can react to it.
"""

import argparse
import logging
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from monitoring.drift import (
    LARGE,
    MIN_CUSTOMERS,
    NOTICEABLE,
    describe_drift,
    largest_shift,
    measure_drift,
)
from monitoring.health import (
    MIN_CHURNERS,
    Performance,
    Status,
    judge,
    measure_performance,
)
from monitoring.prediction_log import PredictionLog
from monitoring.telco import monitored_columns, telco_log_path
from src.data.telco import ID_COLUMN, TARGET_COLUMN
from src.data.telco_cleaning import clean_telco
from src.models.model_store import ModelStoreError
from src.models.telco_predictor import TelcoPredictor, load_telco_predictor
from src.utils.config import load_config, resolve_path
from src.utils.logger import setup_logging
from src.utils.markdown import markdown_table
from src.utils.plotting import apply_chart_style, draw_drift, save_figure

logger = logging.getLogger(__name__)

RETRAIN_EXIT_CODE = 2


def read_outcomes(path: Path) -> dict[str, bool]:
    """Read which customers churned from a CSV file."""
    data = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = {ID_COLUMN, TARGET_COLUMN} - set(data.columns)
    if missing:
        raise ValueError(f"Columns are missing in {path}: {sorted(missing)}")
    if not data[TARGET_COLUMN].isin(["Yes", "No"]).all():
        raise ValueError(f"{TARGET_COLUMN} must be Yes or No for every customer")
    return dict(zip(data[ID_COLUMN], data[TARGET_COLUMN] == "Yes", strict=True))


def plot_drift(drift: pd.Series, path: Path) -> None:
    """Show which features changed the most."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    draw_drift(ax, drift.head(10), noticeable=NOTICEABLE, large=LARGE)
    ax.set_xlabel("Change since training (population stability index)")
    save_figure(fig, "How much recent customers differ from the training data", path)


def describe_drift_section(
    drift: pd.Series | None,
    predictor: TelcoPredictor,
    data: pd.DataFrame,
    chart: str,
) -> list[str]:
    """Report how the customers changed."""
    if drift is None:
        return [
            f"Only {len(data):,} customers. At least {MIN_CUSTOMERS} are needed, "
            "because smaller groups differ by chance alone."
        ]
    rows = []
    for feature, index in drift.items():
        value, before, now = largest_shift(predictor.reference[feature], data[feature])
        rows.append(
            [
                feature,
                f"{index:.3f}",
                describe_drift(index),
                f"{value}: {before:.0%} to {now:.0%}",
            ]
        )
    return [
        f"The index is 0 for no change. From {NOTICEABLE} a change is noticeable, and "
        f"from {LARGE} it is large.",
        "",
        f"![Drift]({chart})",
        "",
        *markdown_table(
            ["Feature", "Index", "Change", "Largest shift, from training to now"], rows
        ),
    ]


def describe_performance_section(
    performance: Performance | None, results: pd.DataFrame
) -> list[str]:
    """Report how good the predictions were."""
    if performance is None:
        known = results["churned"].notna().sum()
        return [
            f"The outcome is known for {known:,} customers. At least {MIN_CHURNERS} "
            "churners and as many others are needed to judge the model."
        ]
    metrics = performance.metrics
    low, high = performance.roc_auc_range
    return [
        f"The outcome is known for {performance.customers:,} customers, and "
        f"{performance.churners:,} of them churned.",
        "",
        *markdown_table(
            ["Measure", "Expected", "Now"],
            [
                [
                    "ROC-AUC (95% range)",
                    f"{performance.expected_roc_auc:.3f}",
                    f"{metrics['roc_auc']:.3f} ({low:.3f} to {high:.3f})",
                ],
                [
                    "Churn rate, predicted and real",
                    f"{performance.predicted_rate:.1%}",
                    f"{performance.actual_rate:.1%}",
                ],
                ["PR-AUC", "-", f"{metrics['pr_auc']:.3f}"],
                ["Brier", "-", f"{metrics['brier']:.3f}"],
                ["Precision at 50% risk", "-", f"{metrics['precision']:.3f}"],
                ["Recall at 50% risk", "-", f"{metrics['recall']:.3f}"],
            ],
        ),
        "",
        "PR-AUC, precision and recall also change with the churn rate, so they do not "
        "decide about retraining. Successful offers keep customers who would have "
        "churned, which makes a good model look worse. To measure this fairly, leave "
        "a random group of customers without offers.",
    ]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check the Telco model in production.")
    parser.add_argument("--outcomes", type=Path, help="CSV file with known outcomes")
    parser.add_argument("--days", type=int, help="How many days to look back")
    parser.add_argument("--database", type=Path, help="Another prediction database")
    parser.add_argument("--report", type=Path, help="Where to write the report")
    return parser.parse_args()


def main() -> int:
    """Check the model, write the report and return the exit code."""
    arguments = parse_arguments()
    config = load_config()
    setup_logging(config["logging"]["level"])
    days = arguments.days or config["monitoring"]["window_days"]
    reports = resolve_path(config["paths"]["reports"])
    report_path = arguments.report or reports / "telco_monitoring.md"
    chart_path = resolve_path(config["paths"]["figures"]) / f"{report_path.stem}.png"
    log = PredictionLog(arguments.database or telco_log_path(config))

    try:
        predictor = load_telco_predictor(
            config, config["datasets"]["telco"]["model_version"]
        )
        if arguments.outcomes:
            log.add_outcomes(read_outcomes(arguments.outcomes))
    except (ModelStoreError, FileNotFoundError, ValueError) as error:
        logger.error("%s", error)
        return 1

    since = datetime.now(UTC) - timedelta(days=days)
    customers, results = log.read(since, predictor.version)
    if results.empty:
        logger.error(
            "No predictions of model %s in the last %d days", predictor.version, days
        )
        return 1

    data = monitored_columns(clean_telco(customers), results["churn_risk"])
    enough = len(data) >= MIN_CUSTOMERS
    drift = measure_drift(predictor.reference, data) if enough else None
    performance = measure_performance(
        results, predictor.metadata["test_metrics"]["roc_auc"], config["random_seed"]
    )
    status, reasons = judge(drift, performance)

    if drift is not None:
        apply_chart_style()
        plot_drift(drift, chart_path)
    lines = [
        "# Telco model monitoring",
        "",
        "Generated by `python -m scripts.monitor_telco`. Do not edit by hand.",
        "",
        f"**{status}.** {'. '.join(reasons)}.",
        "",
        f"Model {predictor.version}, {len(results):,} customers scored in the last "
        f"{days} days. {results['contact'].mean():.0%} of them were worth an offer.",
        "",
        "## Did the customers change?",
        "",
        *describe_drift_section(
            drift, predictor, data, chart=f"figures/{chart_path.name}"
        ),
        "",
        "## Were the predictions right?",
        "",
        *describe_performance_section(performance, results),
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    level = logging.INFO if status is Status.OK else logging.WARNING
    logger.log(level, "%s: %s", status, "; ".join(reasons))
    logger.info("Report saved to %s", report_path)
    return RETRAIN_EXIT_CODE if status is Status.RETRAIN else 0


if __name__ == "__main__":
    sys.exit(main())
