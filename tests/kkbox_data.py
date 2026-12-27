"""Made-up KKBox tables for the tests. None of these users exist.

Every user buys one month after another, and some stop between November 2016 and
March 2017. A user ID is just a number written as text.
"""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.features.kkbox_features import FEATURES

N_USERS = 400

# Month 0 is January 2015, so month 26 is March 2017
_PURCHASES = """
    SELECT u, m, 10 + u % 8 AS first_month, 22 + u % 8 AS last_month,
           CAST(DATE '2015-01-01' + to_months(CAST(m AS INTEGER)) AS DATE)
               + CAST(u % 28 AS INTEGER) AS day,
           -- Some users buy a long plan in February or March 2017
           (m = 25 AND u % 5 = 0) OR (m = 26 AND u % 5 = 1) AS long_plan
    FROM users, range(0, 27) AS months(m)
"""
_TRANSACTIONS = f"""
    SELECT u AS msno, 38 + u % 4 AS payment_method_id,
           CASE WHEN long_plan THEN 120 ELSE 30 END AS payment_plan_days,
           149 AS plan_list_price, 149 AS actual_amount_paid,
           u % 4 > 0 AS is_auto_renew,
           strftime(day, '%Y%m%d') AS transaction_date,
           strftime(day + to_months(CASE WHEN long_plan THEN 4 ELSE 1 END), '%Y%m%d')
               AS membership_expire_date,
           u % 10 = 0 AND m = last_month AS is_cancel
    FROM ({_PURCHASES}) WHERE m BETWEEN first_month AND last_month
"""
_LOGS = """
    SELECT u AS msno, strftime(day, '%Y%m%d') AS date, u % 7 AS num_25, 1 AS num_50,
           0 AS num_75, 1 AS num_985, u % 30 AS num_100, u % 30 + 2 AS num_unq,
           240.5 * (u % 30) AS total_secs
    FROM users, range(DATE '2016-10-01', DATE '2017-04-01', INTERVAL 1 DAY) AS days(day)
    WHERE u % 9 > 0 AND (u + dayofyear(day)) % (1 + u % 6) = 0
"""

QUERIES = {
    "train": "SELECT u AS msno, u % 10 = 0 AS is_churn FROM users",
    "train_v2": "SELECT u AS msno, u % 9 = 0 AS is_churn FROM users WHERE u % 5 > 0",
    "members_v3": """
        SELECT u AS msno, 1 + u % 22 AS city, u % 60 AS bd,
               CASE u % 3 WHEN 0 THEN 'male' WHEN 1 THEN 'female' END AS gender,
               3 + u % 7 AS registered_via, 20110101 + u % 28 AS registration_init_time
        FROM users WHERE u % 8 > 0
    """,
    "transactions": f"{_TRANSACTIONS} AND m < 26",
    "transactions_v2": f"{_TRANSACTIONS} AND m = 26",
    "user_logs": f"{_LOGS} AND day < DATE '2017-03-01'",
    "user_logs_v2": f"{_LOGS} AND day >= DATE '2017-03-01'",
}


def make_features(n_users: int = 3000) -> tuple[pd.DataFrame, pd.Series]:
    """Return random features and who churned.

    Users without automatic renewal who hardly listen leave.
    """
    random = np.random.default_rng(0)
    data = pd.DataFrame(
        {name: random.integers(0, 30, n_users).astype("float32") for name in FEATURES}
    )
    data["auto_renew"] = random.integers(0, 2, n_users).astype("float32")
    data.loc[::5, ["age", "finished_percent"]] = np.nan
    churned = (data["auto_renew"] == 0) & (data["days_30"] < 10)
    return data, (churned ^ (random.random(n_users) < 0.05)).astype(int)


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
