"""Calculate the features of single users from their raw history.

For the API. It uses the same query as the training data, on a small database in memory.
"""

from dataclasses import dataclass
from datetime import date

import duckdb
import pandas as pd

from src.data.kkbox import ID_COLUMN, TABLES, USER_ID
from src.data.kkbox_labels import combine_transactions
from src.features.kkbox_features import FEATURES, create_features

MAX_DAYS_LEFT = 31  # The model only knows memberships that end within a month
_NUMBER = 1  # Stands for the only user in the database


class InvalidHistoryError(ValueError):
    """Raised when the model cannot make a prediction for a history."""


@dataclass(frozen=True)
class UserHistory:
    """What KKBox knows about one user, with the columns of the original files."""

    transactions: pd.DataFrame
    logs: pd.DataFrame
    member: dict | None = None


def features_from_history(history: UserHistory, as_of: date) -> pd.DataFrame:
    """Return one row of features with what was known at the end of ``as_of``."""
    with duckdb.connect() as connection:
        member = pd.DataFrame([history.member] if history.member else [])
        _fill(connection, "transactions", history.transactions)
        _fill(connection, "user_logs", history.logs)
        _fill(connection, "members_v3", member)
        for table in ("transactions_v2", "user_logs_v2"):
            _fill(connection, table, pd.DataFrame())
        combine_transactions(connection)
        _check_membership(connection, as_of)
        create_features(connection, as_of, users="chosen")
        return connection.execute(f"SELECT {', '.join(FEATURES)} FROM features").df()


def _fill(
    connection: duckdb.DuckDBPyConnection, table: str, rows: pd.DataFrame
) -> None:
    """Create a table with the types of the imported files and add the rows."""
    columns = {name: kind for name, kind in TABLES[table].items() if name != ID_COLUMN}
    types = ", ".join(f"{name} {kind}" for name, kind in columns.items())
    connection.execute(f"CREATE TABLE {table} ({USER_ID} UBIGINT, {types})")
    if rows.empty:
        return
    missing = [name for name in columns if name not in rows]
    if missing:
        raise InvalidHistoryError(f"{table} needs the columns {', '.join(missing)}")
    connection.register("rows", rows)
    connection.execute(
        f"INSERT INTO {table} SELECT {_NUMBER}, {', '.join(columns)} FROM rows"
    )
    connection.unregister("rows")


def _check_membership(connection: duckdb.DuckDBPyConnection, as_of: date) -> None:
    """Create the table of chosen users, if the membership ends soon."""
    connection.execute(
        f"""
        CREATE TABLE chosen AS
        SELECT {USER_ID}, arg_max(membership_expire_date, position) AS expires
        FROM all_transactions WHERE transaction_date <= ? GROUP BY {USER_ID}
        """,
        [as_of],
    )
    found = connection.execute("SELECT expires FROM chosen").fetchall()
    if not found:
        raise InvalidHistoryError(f"There is no transaction until {as_of}")
    days_left = (found[0][0] - as_of).days
    if not 0 < days_left <= MAX_DAYS_LEFT:
        raise InvalidHistoryError(
            f"The membership ends on {found[0][0]}. A prediction is possible in the "
            f"last {MAX_DAYS_LEFT} days before the end"
        )
