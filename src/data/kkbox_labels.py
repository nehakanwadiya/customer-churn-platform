"""Find the users whose membership ends in a month, and who of them churned.

A group ("cohort") is named after the first day of the month in which the memberships
end. The prediction is made on the last day of the month before, the cutoff:

- Of all transactions until the cutoff, the last one decides when the membership ends.
- A user churned if no new subscription follows within 30 days after that day. A
  cancellation after the cutoff can move the end to an earlier day.

These are the rules of KKBox's own program, WSDMChurnLabeller.scala, applied to the
whole history. We use them instead of the labels in train.csv and train_v2.csv, because

- they work for every month, so that models can be chosen on earlier months,
- KKBox also selected users who had already renewed before the cutoff, and
- KKBox marks users as churned who did buy again within 30 days, in March nearly
  everyone who bought a long membership. scripts.kkbox_eda measures this.
"""

from datetime import date, timedelta

import duckdb

from src.data.kkbox import USER_ID

DAYS_TO_RENEW = 30

# The order of transactions on the same day, as in KKBox's program. The price, plan and
# payment method are compared as one text, just like there.
_ORDER = """
    transaction_date,
    concat(plan_list_price, payment_plan_days, payment_method_id) DESC,
    is_cancel,
    CASE WHEN is_cancel = 1 THEN -epoch(membership_expire_date)
         ELSE epoch(membership_expire_date) END
"""


def combine_transactions(connection: duckdb.DuckDBPyConnection) -> None:
    """Create ``all_transactions`` from both files, without repeated rows.

    ``position`` numbers the transactions of each user from the first to the last. It
    is sorted only once here, so that the queries for every month do not have to.
    """
    connection.execute(
        f"""
        CREATE OR REPLACE TABLE all_transactions AS
        SELECT *, row_number() OVER (PARTITION BY {USER_ID} ORDER BY {_ORDER})
            AS position
        FROM (FROM transactions UNION FROM transactions_v2)
        """
    )


def cutoff_of(cohort: date) -> date:
    """Return the day of the prediction: the last one before the cohort's month."""
    if cohort.day != 1:
        raise ValueError(f"A cohort is the first day of a month, not {cohort}")
    return cohort - timedelta(days=1)


def next_month(day: date) -> date:
    """Return the first day of the next month."""
    return (day.replace(day=28) + timedelta(days=4)).replace(day=1)


def last_day_needed(cohort: date) -> date:
    """Return the day until which transactions must be known to label a cohort."""
    return next_month(cohort) + timedelta(days=DAYS_TO_RENEW - 2)


def create_cohort(
    connection: duckdb.DuckDBPyConnection, cohort: date, name: str = "cohort"
) -> None:
    """Create a table with ``user_id`` and ``expires``, the end of each membership.

    It uses nothing that happened after the cutoff.
    """
    connection.execute(
        f"""
        CREATE OR REPLACE TABLE {name} AS
        SELECT {USER_ID}, expires FROM (
            SELECT {USER_ID}, arg_max(membership_expire_date, position) AS expires
            FROM all_transactions
            WHERE transaction_date <= ?
            GROUP BY {USER_ID}
        )
        WHERE expires >= ? AND expires < ?
        """,
        [cutoff_of(cohort), cohort, next_month(cohort)],
    )


def label_cohort(
    connection: duckdb.DuckDBPyConnection, cohort: date, name: str = "labels"
) -> None:
    """Create a table with ``user_id`` and ``is_churn`` for the table ``cohort``."""
    connection.execute(
        f"""
        CREATE OR REPLACE TABLE {name} AS
        WITH later AS (
            SELECT {USER_ID}, transaction_date, membership_expire_date, is_cancel,
                   position
            FROM all_transactions SEMI JOIN cohort USING ({USER_ID})
            WHERE transaction_date > ?
        ),
        renewals AS (
            SELECT {USER_ID}, min(position) AS position,
                   arg_min(transaction_date, position) AS renewed
            FROM later WHERE is_cancel = 0 GROUP BY {USER_ID}
        ),
        cancellations AS (
            SELECT {USER_ID}, min(membership_expire_date) AS expires
            FROM later JOIN renewals USING ({USER_ID})
            WHERE is_cancel = 1 AND later.position < renewals.position
            GROUP BY {USER_ID}
        )
        SELECT {USER_ID},
               CAST(coalesce(
                   renewed - least(cohort.expires, cancellations.expires)
                       >= {DAYS_TO_RENEW},
                   true
               ) AS TINYINT) AS is_churn
        FROM cohort
        LEFT JOIN renewals USING ({USER_ID})
        LEFT JOIN cancellations USING ({USER_ID})
        """,
        [cutoff_of(cohort)],
    )
