"""Check the imported KKBox tables.

All results are totals. The competition rules do not allow sharing the data, so nothing
about a single user may appear in a report.
"""

from dataclasses import dataclass
from datetime import date

import duckdb

from src.data.kkbox import TABLES, TARGET_COLUMN, USER_ID
from src.data.validation import CheckResult

# The last day that each file should contain, from the description on Kaggle
LAST_DAYS = {
    "transactions": ("transaction_date", date(2017, 2, 28)),
    "transactions_v2": ("transaction_date", date(2017, 3, 31)),
    "user_logs": ("date", date(2017, 2, 28)),
    "user_logs_v2": ("date", date(2017, 3, 31)),
}
FIRST_DAY = date(2015, 1, 1)
LABELS = ("train", "train_v2")

# Values that are allowed to be odd. The cleaning has to deal with them.
_ODD_TRANSACTIONS = {
    "Expires before the transaction": "membership_expire_date < transaction_date",
    "Plan of 0 days": "payment_plan_days = 0",
    "Nothing paid": "actual_amount_paid = 0",
    "Paid more than the list price": "actual_amount_paid > plan_list_price",
    "Cancellation": "is_cancel = 1",
}
_ODD_LOGS = {
    "Negative listening time": "total_secs < 0",
    "More than 24 hours in a day": "total_secs > 86400",
    "No song played": "num_25 + num_50 + num_75 + num_985 + num_100 = 0",
}
ODDITIES = {
    "members_v3": {
        "Age below 10 or above 90": "bd NOT BETWEEN 10 AND 90",
        "Gender missing": "gender IS NULL",
    },
    "transactions": _ODD_TRANSACTIONS,
    "transactions_v2": _ODD_TRANSACTIONS,
    "user_logs": _ODD_LOGS,
    "user_logs_v2": _ODD_LOGS,
}


@dataclass(frozen=True)
class Oddity:
    """An unusual value and how often it occurs."""

    table: str
    name: str
    rows: int
    share: float


def describe_tables(
    connection: duckdb.DuckDBPyConnection,
) -> list[tuple[str, int, int, date | None, date | None]]:
    """Return the rows, users, first day and last day of each table."""
    result = []
    for table in TABLES:
        day = LAST_DAYS[table][0] if table in LAST_DAYS else "CAST(NULL AS DATE)"
        query = f"""
            SELECT count(*), count(DISTINCT {USER_ID}), min({day}), max({day})
            FROM {table}
        """
        result.append((table, *_row(connection, query)))
    return result


def check_tables(connection: duckdb.DuckDBPyConnection) -> list[CheckResult]:
    """Run the checks that every table must pass."""
    return [
        *(_check_missing(connection, table) for table in TABLES),
        *(_check_labels(connection, table) for table in LABELS),
        *(_check_flags(connection, f"transactions{end}") for end in ("", "_v2")),
        *(_check_period(connection, table) for table in LAST_DAYS),
        _check_unique_members(connection),
        *(_check_unique_days(connection, f"user_logs{end}") for end in ("", "_v2")),
        *(_check_known_users(connection, table) for table in LABELS),
    ]


def count_oddities(connection: duckdb.DuckDBPyConnection) -> list[Oddity]:
    """Count unusual values, with one pass over each table."""
    result = []
    for table, conditions in ODDITIES.items():
        counts = ", ".join(f"count(*) FILTER ({sql})" for sql in conditions.values())
        total, *found = _row(connection, f"SELECT count(*), {counts} FROM {table}")
        result += [
            Oddity(table, name, rows, rows / total)
            for name, rows in zip(conditions, found, strict=True)
        ]
    return result


def describe_labels(
    connection: duckdb.DuckDBPyConnection, table: str
) -> dict[str, float]:
    """Return the churn rate, and how many labeled users the other tables know."""
    others = ("members_v3", "transactions", "user_logs")
    known = ", ".join(
        f"avg(CAST({USER_ID} IN (SELECT {USER_ID} FROM {other}) AS INTEGER))"
        for other in others
    )
    query = f"SELECT avg({TARGET_COLUMN}), {known} FROM {table}"
    return dict(zip(("churned", *others), _row(connection, query), strict=True))


def _row(connection: duckdb.DuckDBPyConnection, query: str) -> tuple:
    return connection.execute(query).fetchall()[0]


def _check_missing(connection: duckdb.DuckDBPyConnection, table: str) -> CheckResult:
    """Gender may be missing, because users do not have to fill it in."""
    columns = [name for name in connection.table(table).columns if name != "gender"]
    counts = ", ".join(f"count(*) - count({name})" for name in columns)
    total, *missing = _row(connection, f"SELECT count(*), {counts} FROM {table}")
    found = [f"{n:,} in {c}" for c, n in zip(columns, missing, strict=True) if n]
    detail = ", ".join(found) or f"{total:,} complete rows"
    return CheckResult(f"No missing values in {table}", total > 0 and not found, detail)


def _check_labels(connection: duckdb.DuckDBPyConnection, table: str) -> CheckResult:
    query = f"""
        SELECT count(*) - count(DISTINCT {USER_ID}),
               count(*) FILTER ({TARGET_COLUMN} NOT IN (0, 1))
        FROM {table}
    """
    repeated, wrong = _row(connection, query)
    return CheckResult(
        f"One label of 0 or 1 per user in {table}",
        repeated == wrong == 0,
        f"{repeated:,} repeated users, {wrong:,} other labels",
    )


def _check_flags(connection: duckdb.DuckDBPyConnection, table: str) -> CheckResult:
    condition = "is_auto_renew NOT IN (0, 1) OR is_cancel NOT IN (0, 1)"
    wrong = _row(connection, f"SELECT count(*) FILTER ({condition}) FROM {table}")[0]
    return CheckResult(f"Flags are 0 or 1 in {table}", wrong == 0, f"{wrong:,} others")


def _check_period(connection: duckdb.DuckDBPyConnection, table: str) -> CheckResult:
    column, last_day = LAST_DAYS[table]
    first, last = _row(connection, f"SELECT min({column}), max({column}) FROM {table}")
    return CheckResult(
        f"Days between {FIRST_DAY} and {last_day} in {table}",
        first is not None and first >= FIRST_DAY and last <= last_day,
        f"{first} to {last}",
    )


def _check_unique_members(connection: duckdb.DuckDBPyConnection) -> CheckResult:
    query = f"SELECT count(*) - count(DISTINCT {USER_ID}) FROM members_v3"
    repeated = _row(connection, query)[0]
    return CheckResult(
        "One row per user in members_v3", repeated == 0, f"{repeated:,} repeated"
    )


def _check_unique_days(
    connection: duckdb.DuckDBPyConnection, table: str
) -> CheckResult:
    """Check one month at a time, because all of them together need too much memory."""
    months = connection.execute(
        f"SELECT DISTINCT date_trunc('month', date) FROM {table} WHERE date IS NOT NULL"
    ).fetchall()
    repeated = 0
    for (month,) in months:
        rows, unique = connection.execute(
            f"""
            SELECT coalesce(sum(n), 0), count(*) FROM (
                SELECT count(*) AS n FROM {table}
                WHERE date >= ? AND date < CAST(? AS DATE) + INTERVAL 1 MONTH
                GROUP BY {USER_ID}, date
            )
            """,
            [month, month],
        ).fetchall()[0]
        repeated += int(rows) - unique
    return CheckResult(
        f"One row per user and day in {table}", repeated == 0, f"{repeated:,} repeated"
    )


def _check_known_users(
    connection: duckdb.DuckDBPyConnection, table: str
) -> CheckResult:
    query = f"""
        SELECT count(*) FROM {table} WHERE {USER_ID} NOT IN (
            SELECT {USER_ID} FROM transactions
            UNION SELECT {USER_ID} FROM transactions_v2
        )
    """
    unknown = _row(connection, query)[0]
    return CheckResult(
        f"Every user in {table} has a transaction", unknown == 0, f"{unknown:,} without"
    )
