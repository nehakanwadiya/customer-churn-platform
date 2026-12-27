"""Made-up KKBox tables for the tests. None of these users exist."""

from pathlib import Path

import duckdb

N_USERS = 200

# Every table as a query. A user ID is just a number written as text.
QUERIES = {
    "train": "SELECT u AS msno, u % 10 = 0 AS is_churn FROM users",
    "train_v2": "SELECT u AS msno, u % 9 = 0 AS is_churn FROM users WHERE u % 5 > 0",
    "members_v3": """
        SELECT u AS msno, 1 + u % 22 AS city, u % 60 AS bd,
               CASE u % 3 WHEN 0 THEN 'male' WHEN 1 THEN 'female' END AS gender,
               3 + u % 7 AS registered_via, 20110101 + u % 28 AS registration_init_time
        FROM users WHERE u % 8 > 0
    """,
    "transactions": """
        SELECT u AS msno, 41 AS payment_method_id, 30 AS payment_plan_days,
               149 AS plan_list_price, 149 AS actual_amount_paid,
               u % 4 > 0 AS is_auto_renew,
               20160000 + 100 * m + 1 + u % 28 AS transaction_date,
               20160000 + 100 * (m + 1) + 1 + u % 28 AS membership_expire_date,
               u % 10 = 0 AND m = 11 AS is_cancel
        FROM users, range(1, 12) AS months(m)
    """,
    "user_logs": """
        SELECT u AS msno, 20170200 + d AS date, u % 7 AS num_25, 1 AS num_50,
               0 AS num_75, 1 AS num_985, d AS num_100, d + 2 AS num_unq,
               240.5 * d AS total_secs
        FROM users, range(1, 29) AS days(d) WHERE (u + d) % 3 = 0
    """,
}
QUERIES["transactions_v2"] = QUERIES["transactions"].replace("20160000", "20150000")
QUERIES["user_logs_v2"] = QUERIES["user_logs"].replace("20170200", "20170300")


def write_kkbox_csv_files(folder: Path) -> None:
    """Write all tables in the format of the competition."""
    with duckdb.connect() as connection:
        connection.execute(
            f"CREATE VIEW users AS SELECT range AS u FROM range({N_USERS})"
        )
        for table, query in QUERIES.items():
            # KKBox writes flags as 0 and 1
            columns = connection.sql(query).columns
            values = ", ".join(
                f"CAST({name} AS INTEGER) AS {name}" if name.startswith("is_") else name
                for name in columns
            )
            path = str(folder / f"{table}.csv").replace("'", "''")
            connection.execute(f"COPY (SELECT {values} FROM ({query})) TO '{path}'")
