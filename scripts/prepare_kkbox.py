"""KKBox: calculate the features and outcomes of every month.

Run from the project root with the virtual environment active, after
scripts.validate_kkbox:

    python -m scripts.prepare_kkbox

Writes one Parquet file per month next to the imported tables, and
reports/kkbox_features.md, which contains only totals. Takes about 5 minutes.
"""

import logging
import sys
from datetime import date
from typing import NamedTuple

import duckdb
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data.kkbox import (
    TABLES,
    TARGET_COLUMN,
    USER_ID,
    KKBoxFiles,
    connect,
    kkbox_files,
)
from src.data.kkbox_gaps import find_payment_gaps, forget_unreliable_outcomes
from src.data.kkbox_labels import (
    combine_transactions,
    create_cohort,
    cutoff_of,
    label_cohort,
)
from src.data.kkbox_months import KKBoxMonths, has_outcome, kkbox_months, load_months
from src.features.kkbox_features import FEATURES, create_features
from src.utils.config import load_config, resolve_path
from src.utils.logger import setup_logging
from src.utils.markdown import markdown_table

logger = logging.getLogger(__name__)


class MonthSize(NamedTuple):
    """The users of a month."""

    users: int
    churn_rate: float | None  # Of the users with a known outcome
    unreliable: int  # Users whose outcome is unknown because of missing payments


def prepare_month(
    connection: duckdb.DuckDBPyConnection, files: KKBoxFiles, month: date
) -> MonthSize:
    """Write the features of a month and return its size."""
    create_cohort(connection, month)
    create_features(connection, cutoff_of(month))
    unreliable = 0
    if has_outcome(month):
        label_cohort(connection, month)
        unreliable = forget_unreliable_outcomes(connection)
    else:
        connection.execute(
            f"CREATE OR REPLACE TABLE labels AS "
            f"SELECT {USER_ID}, CAST(NULL AS TINYINT) AS {TARGET_COLUMN} FROM cohort"
        )
    target = files.features(month)
    target.parent.mkdir(exist_ok=True)
    unfinished = target.with_suffix(".unfinished")
    # The user ID comes from a hash, so this order is random but always the same
    connection.execute(
        f"""
        COPY (
            SELECT * FROM labels JOIN features USING ({USER_ID}) ORDER BY {USER_ID}
        ) TO '{str(unfinished).replace("'", "''")}' (FORMAT parquet, COMPRESSION zstd)
        """
    )
    unfinished.replace(target)
    counts = f"(SELECT count(*) FROM cohort), count(*), avg({TARGET_COLUMN})"
    expected, users, churn_rate = connection.execute(
        f"SELECT {counts} FROM read_parquet(?)", [str(target)]
    ).fetchall()[0]
    if users != expected:
        raise RuntimeError(f"{month:%Y-%m} has {users} users instead of {expected}")
    return MonthSize(users, churn_rate, unreliable)


def rate_features(data: pd.DataFrame) -> pd.DataFrame:
    """Measure how well each feature alone separates churners from others."""
    churned = data[TARGET_COLUMN]
    manual = data["auto_renew"] == 0
    rows = {}
    for name in FEATURES:
        known = data[name].notna()
        rows[name] = {
            "missing": 1 - known.mean(),
            "auc": roc_auc_score(churned[known], data.loc[known, name]),
            "auc_manual": roc_auc_score(
                churned[known & manual], data.loc[known & manual, name]
            ),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def describe_gaps(gaps: pd.DataFrame) -> list[str]:
    """Report the days with missing payments that matter for the prepared months."""
    lines = ["## Days with missing payments", ""]
    if gaps.empty:
        return [*lines, "None."]
    return [
        *lines,
        "On these days, a payment method has less than half of its usual automatic "
        "payments, and the next seven days do not make up for them. So the payments "
        "are most likely missing in the data.",
        "",
        *markdown_table(
            ["Day", "Payment method", "Payments", "Usual"],
            [
                [
                    f"{row.day:%Y-%m-%d}",
                    str(row.payment_method_id),
                    f"{row.payments:,}",
                    f"{row.usual:,}",
                ]
                for row in gaps.itertuples()
            ],
        ),
        "",
        "Without the payment, a loyal user seems to leave. If the next monthly payment "
        "comes 30 or more days later, this looks like churn. The outcome of all users "
        "whose automatic payment was due on such a day is therefore unreliable, and "
        "models do not learn from them. Most users pay on the day their membership "
        "ends, and some one day earlier. After a gap in February, the next payment "
        "comes in time, so the outcomes stay.",
    ]


def build_report(
    months: KKBoxMonths,
    sizes: dict[date, MonthSize],
    gaps: pd.DataFrame,
    ratings: pd.DataFrame,
) -> str:
    """Build the Markdown report."""
    return "\n".join(
        [
            "# KKBox features",
            "",
            "Generated by `python -m scripts.prepare_kkbox`. Do not edit by hand.",
            "",
            "## Months",
            "",
            "Each row contains the users whose membership ends in that month. Their "
            "features use only what was known on the last day of the month before.",
            "",
            *markdown_table(
                ["Month", "Users", "Churned", "Unreliable outcome", "Used to"],
                [
                    [
                        f"{month:%Y-%m}",
                        f"{size.users:,}",
                        "not known yet"
                        if size.churn_rate is None
                        else f"{size.churn_rate:.1%}",
                        f"{size.unreliable:,}",
                        months.role(month),
                    ]
                    for month, size in sizes.items()
                ],
            ),
            "",
            "It takes up to 30 days after the end of a membership until we know who "
            "churned. On the day of a prediction, the outcome of the latest month is "
            "therefore still unknown. That is why one month always lies between the "
            "last training month and the month a model is judged on.",
            "",
            *describe_gaps(gaps),
            "",
            "## Features",
            "",
            f"AUC is measured for each feature alone, on the training months "
            f"({months.training[0]:%Y-%m} to {months.training[-1]:%Y-%m}). 0.5 means "
            "no separation, below 0.5 that churners have lower values. The last column "
            "covers only users without automatic renewal. For codes such as the city "
            "it means little, because their order has no meaning.",
            "",
            *markdown_table(
                ["Feature", "Why", "Missing", "AUC", "AUC, no automatic renewal"],
                [
                    [
                        f"`{name}`",
                        FEATURES[name],
                        f"{row.missing:.0%}",
                        f"{row.auc:.2f}",
                        f"{row.auc_manual:.2f}",
                    ]
                    for name, row in ratings.iterrows()
                ],
            ),
            "",
            "Users without a row in the member file are treated like users who left "
            "the fields empty, because the missing row gives the outcome away.",
        ]
    ) + "\n"


def main() -> int:
    """Prepare all months, write the report and return the exit code."""
    config = load_config()
    setup_logging(config["logging"]["level"])
    files = kkbox_files(config)
    months = kkbox_months(config)
    missing = [table for table in TABLES if not files.parquet(table).is_file()]
    if missing:
        logger.error("%s missing. Run scripts.import_kkbox first.", ", ".join(missing))
        return 1

    sizes = {}
    with connect(files, config["datasets"]["kkbox"]["memory_limit"]) as connection:
        logger.info("Combining the transactions")
        combine_transactions(connection)
        find_payment_gaps(connection)
        gaps = connection.execute(
            "FROM payment_gaps WHERE day >= ?", [months.all()[0]]
        ).df()
        for month in months.all():
            sizes[month] = prepare_month(connection, files, month)
            logger.info("%s: %s users", f"{month:%Y-%m}", f"{sizes[month].users:,}")

    ratings = rate_features(load_months(files, months.training))
    report_path = resolve_path(config["paths"]["reports"]) / "kkbox_features.md"
    report_path.write_text(build_report(months, sizes, gaps, ratings), encoding="utf-8")
    logger.info("Report saved to %s", report_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
