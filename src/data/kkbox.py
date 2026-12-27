"""The KKBox dataset: its files, columns and how to query them.

The listening log has hundreds of millions of rows, which is more than fits in memory.
DuckDB reads it from disk in parts and returns only the results.
"""

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import duckdb

from src.utils.config import resolve_path

ID_COLUMN = "msno"  # KKBox's name for the user ID, a text with 44 characters
USER_ID = "user_id"  # The same as a number, which is much smaller and faster
TARGET_COLUMN = "is_churn"

_LABELS = {ID_COLUMN: "VARCHAR", TARGET_COLUMN: "TINYINT"}
_TRANSACTIONS = {
    ID_COLUMN: "VARCHAR",
    "payment_method_id": "SMALLINT",
    "payment_plan_days": "INTEGER",
    "plan_list_price": "INTEGER",
    "actual_amount_paid": "INTEGER",
    "is_auto_renew": "TINYINT",
    "transaction_date": "DATE",
    "membership_expire_date": "DATE",
    "is_cancel": "TINYINT",
}
_LOGS = {
    ID_COLUMN: "VARCHAR",
    "date": "DATE",
    "num_25": "INTEGER",
    "num_50": "INTEGER",
    "num_75": "INTEGER",
    "num_985": "INTEGER",
    "num_100": "INTEGER",
    "num_unq": "INTEGER",
    "total_secs": "DOUBLE",
}

# The columns of every file that we use. The two sample_submission files only list
# users whose outcome was never published, so they are left out.
TABLES = {
    "train": _LABELS,
    "train_v2": _LABELS,
    "members_v3": {
        ID_COLUMN: "VARCHAR",
        "city": "SMALLINT",
        "bd": "INTEGER",
        "gender": "VARCHAR",
        "registered_via": "SMALLINT",
        "registration_init_time": "DATE",
    },
    "transactions": _TRANSACTIONS,
    "transactions_v2": _TRANSACTIONS,
    "user_logs": _LOGS,
    "user_logs_v2": _LOGS,
}


@dataclass(frozen=True)
class KKBoxFiles:
    """Where the data is stored."""

    raw: Path
    processed: Path

    def csv(self, table: str) -> Path:
        return self.raw / f"{table}.csv"

    def parquet(self, table: str) -> Path:
        return self.processed / f"{table}.parquet"

    def features(self, month: date) -> Path:
        """Return the prepared users whose membership ends in a month."""
        return self.processed / "features" / f"{month:%Y-%m}.parquet"

    @property
    def temporary(self) -> Path:
        return self.processed / "temporary"


def kkbox_files(config: dict[str, Any]) -> KKBoxFiles:
    """Return the folders from the config."""
    kkbox = config["datasets"]["kkbox"]
    return KKBoxFiles(
        resolve_path(kkbox["raw_dir"]), resolve_path(kkbox["processed_dir"])
    )


def connect(files: KKBoxFiles, memory_limit: str) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB session that uses the disk when the memory limit is reached.

    Every imported table can be used by its name in SQL.
    """
    connection = duckdb.connect()
    connection.execute("SET memory_limit = ?", [memory_limit])
    connection.execute("SET temp_directory = ?", [str(files.temporary)])
    connection.execute("SET preserve_insertion_order = false")  # Needs less memory
    connection.execute("SET enable_progress_bar = false")
    for table in TABLES:
        path = files.parquet(table)
        if path.is_file():
            connection.read_parquet(str(path)).create_view(table)
    return connection


def import_table(
    connection: duckdb.DuckDBPyConnection, files: KKBoxFiles, table: str
) -> int:
    """Convert a CSV file to Parquet and return its number of rows.

    Parquet is several times smaller, and a query reads only the columns it needs. A
    value that does not fit its column type stops the import. Dates that do not exist
    become empty, and the validation counts them.

    The user ID becomes a number made from its MD5 hash. Two of a few million users get
    the same number with a chance of about one in a million.
    """
    columns = TABLES[table]
    with files.csv(table).open(encoding="utf-8-sig") as file:
        header = file.readline().strip().split(",")
    if header != list(columns):
        raise ValueError(f"Expected the columns {list(columns)}, but found {header}")
    raw_types = {
        name: "VARCHAR" if kind in ("DATE", "VARCHAR") else kind
        for name, kind in columns.items()
    }
    selected = [f"md5_number_lower({ID_COLUMN}) AS {USER_ID}"]
    for name, kind in columns.items():
        if kind == "DATE":
            selected.append(f"CAST(try_strptime({name}, '%Y%m%d') AS DATE) AS {name}")
        elif name != ID_COLUMN:
            selected.append(name)

    target = files.parquet(table)
    unfinished = target.with_suffix(".unfinished")
    source = connection.read_csv(
        str(files.csv(table)), columns=raw_types, header=True, auto_detect=False
    )
    source.create_view("source", replace=True)
    connection.execute(
        f"COPY (SELECT {', '.join(selected)} FROM source) "
        f"TO '{_quoted(unfinished)}' (FORMAT parquet, COMPRESSION zstd)"
    )
    unfinished.replace(target)  # A stopped import never looks like a finished one
    connection.read_parquet(str(target)).create_view(table, replace=True)
    # DuckDB allows the next query only after all rows of the last one were read
    return connection.execute(f"SELECT count(*) FROM {table}").fetchall()[0][0]


def _quoted(path: Path) -> str:
    return str(path).replace("'", "''")
