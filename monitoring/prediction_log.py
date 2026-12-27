"""Remember predictions and what really happened, in a small SQLite database.

The database contains customer data. Keep it as safe as the original data, and delete
old entries when you no longer need them.
"""

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import pandas as pd

TABLES = """
CREATE TABLE IF NOT EXISTS predictions (
    predicted_at TEXT NOT NULL,
    model_version TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    churn_risk REAL NOT NULL,
    contact INTEGER NOT NULL,
    customer TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS by_time ON predictions (predicted_at);
CREATE TABLE IF NOT EXISTS outcomes (
    customer_id TEXT PRIMARY KEY,
    churned INTEGER NOT NULL,
    recorded_at TEXT NOT NULL
);
"""

# The last prediction for each customer, with the outcome if it became known later
RECENT_PREDICTIONS = """
SELECT p.customer_id, p.churn_risk, p.contact, p.customer, o.churned
FROM predictions AS p
LEFT JOIN outcomes AS o
    ON o.customer_id = p.customer_id AND o.recorded_at >= p.predicted_at
WHERE p.predicted_at >= ? AND p.model_version = ?
ORDER BY p.predicted_at, p.rowid
"""


class Prediction(Protocol):
    """What the log needs to know about a prediction."""

    customer_id: str
    churn_risk: float
    contact: bool


class PredictionLog:
    """Store predictions and outcomes, and read them for monitoring."""

    def __init__(self, database: Path) -> None:
        self._database = database

    def add_predictions(
        self,
        customers: pd.DataFrame,
        predictions: Sequence[Prediction],
        model_version: str,
        predicted_at: datetime | None = None,
    ) -> None:
        """Store predictions together with the customer data that they are based on."""
        time = _to_text(predicted_at or datetime.now(UTC))
        rows = [
            (
                time,
                model_version,
                prediction.customer_id,
                prediction.churn_risk,
                int(prediction.contact),
                json.dumps(customer),
            )
            for customer, prediction in zip(
                customers.to_dict("records"), predictions, strict=True
            )
        ]
        with self._connect() as connection:
            connection.executemany(
                "INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?)", rows
            )

    def add_outcomes(
        self, churned: dict[str, bool], recorded_at: datetime | None = None
    ) -> None:
        """Store which customers churned. A newer outcome replaces an older one."""
        time = _to_text(recorded_at or datetime.now(UTC))
        rows = [(customer, int(left), time) for customer, left in churned.items()]
        with self._connect() as connection:
            connection.executemany("REPLACE INTO outcomes VALUES (?, ?, ?)", rows)

    def read(
        self, since: datetime, model_version: str
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return the customers as they were scored, and the results for them.

        Both tables have one row per customer, in the same order. ``churned`` is
        empty for customers whose outcome is not known yet.
        """
        with self._connect() as connection:
            results = pd.read_sql_query(
                RECENT_PREDICTIONS,
                connection,
                params=(_to_text(since), model_version),
            )
        results = results.drop_duplicates("customer_id", keep="last", ignore_index=True)
        customers = pd.DataFrame([json.loads(text) for text in results.pop("customer")])
        results["contact"] = results["contact"].astype(bool)
        return customers, results

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self._database.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self._database, timeout=10)) as connection:
            connection.executescript(TABLES)
            with connection:  # Saves everything, or nothing if there is an error
                yield connection


def _to_text(time: datetime) -> str:
    # All times are in UTC and have the same length, so they sort like text
    return time.astimezone(UTC).isoformat(timespec="microseconds")
