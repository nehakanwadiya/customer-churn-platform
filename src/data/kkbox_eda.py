"""Queries for the exploratory analysis of KKBox.

Everything about a user is what was known at the cutoff of the cohort.
"""

from datetime import date

import duckdb
import pandas as pd

from src.data.kkbox import TARGET_COLUMN, USER_ID
from src.data.kkbox_labels import (
    DAYS_TO_RENEW,
    create_cohort,
    cutoff_of,
    label_cohort,
)

LONG_PLAN_DAYS = 90
SECONDS_PER_DAY = 86_400


def _create_listening(connection: duckdb.DuckDBPyConnection, cutoff: date) -> None:
    """Summarize the last 60 days of listening. Impossible times are limited."""
    connection.execute(
        f"""
        CREATE OR REPLACE TABLE listening AS
        WITH days AS (
            SELECT {USER_ID}, date_diff('day', date, $cutoff) AS age, num_100,
                   num_25 + num_50 + num_75 + num_985 + num_100 AS songs,
                   least(greatest(total_secs, 0), {SECONDS_PER_DAY}) / 3600 AS hours
            FROM user_logs SEMI JOIN cohort USING ({USER_ID})
            WHERE date <= $cutoff AND date > $cutoff - 60
        )
        SELECT {USER_ID},
               count(*) FILTER (age < 30) AS days_listened,
               count(*) FILTER (age >= 30) AS days_listened_before,
               coalesce(sum(hours) FILTER (age < 30), 0) AS hours_listened,
               100 * sum(num_100) FILTER (age < 30)
                   / nullif(sum(songs) FILTER (age < 30), 0) AS percent_finished,
               min(age) AS days_since_listening
        FROM days GROUP BY {USER_ID}
        """,
        {"cutoff": cutoff},
    )


def load_snapshot(connection: duckdb.DuckDBPyConnection, cohort: date) -> pd.DataFrame:
    """Return one row per user of a cohort, with the outcome and no user ID."""
    create_cohort(connection, cohort)
    label_cohort(connection, cohort)
    cutoff = cutoff_of(cohort)
    _create_listening(connection, cutoff)
    return connection.execute(
        f"""
        WITH history AS (
            SELECT {USER_ID},
                   arg_max({{
                       'plan_days': payment_plan_days,
                       'list_price': plan_list_price,
                       'paid': actual_amount_paid,
                       'payment_method': payment_method_id,
                       'auto_renew': is_auto_renew,
                       'cancelled': is_cancel,
                       'last_transaction': transaction_date
                   }}, position) AS latest,
                   count(*) AS transactions,
                   sum(is_cancel) AS cancellations,
                   count(DISTINCT payment_plan_days) AS different_plans
            FROM all_transactions SEMI JOIN cohort USING ({USER_ID})
            WHERE transaction_date <= $cutoff
            GROUP BY {USER_ID}
        )
        SELECT labels.{TARGET_COLUMN},
               latest.* EXCLUDE (last_transaction),
               CAST(transactions AS INTEGER) AS transactions,
               CAST(cancellations AS INTEGER) AS cancellations,
               CAST(different_plans AS INTEGER) AS different_plans,
               date_diff('day', latest.last_transaction, $cutoff) AS days_since_payment,
               date_diff('day', $cutoff, cohort.expires) AS days_left,
               members.{USER_ID} IS NOT NULL AS has_member_row,
               city, bd, gender, registered_via,
               date_diff('day', registration_init_time, $cutoff) AS days_registered,
               CAST(coalesce(days_listened, 0) AS INTEGER) AS days_listened,
               CAST(coalesce(days_listened_before, 0) AS INTEGER)
                   AS days_listened_before,
               coalesce(hours_listened, 0) AS hours_listened,
               percent_finished, days_since_listening
        FROM labels
        JOIN cohort USING ({USER_ID})
        JOIN history USING ({USER_ID})
        LEFT JOIN members_v3 AS members USING ({USER_ID})
        LEFT JOIN listening USING ({USER_ID})
        """,
        {"cutoff": cutoff},
    ).df()


def churn_by_month(
    connection: duckdb.DuckDBPyConnection, cohorts: list[date]
) -> pd.DataFrame:
    """Return the size and churn of each cohort, with and without automatic renewal."""
    rows = []
    for cohort in cohorts:
        create_cohort(connection, cohort)
        label_cohort(connection, cohort)
        rows += connection.execute(
            f"""
            WITH latest AS (
                SELECT {USER_ID}, arg_max(is_auto_renew, position) AS auto_renew
                FROM all_transactions SEMI JOIN cohort USING ({USER_ID})
                WHERE transaction_date <= $cutoff
                GROUP BY {USER_ID}
            )
            SELECT $cohort, auto_renew = 1, count(*), avg({TARGET_COLUMN})
            FROM labels JOIN latest USING ({USER_ID})
            GROUP BY auto_renew
            ORDER BY auto_renew
            """,
            {"cutoff": cutoff_of(cohort), "cohort": cohort},
        ).fetchall()
    return pd.DataFrame(rows, columns=["cohort", "auto_renew", "users", "churn_rate"])


def compare_with_official(
    connection: duckdb.DuckDBPyConnection, cohort: date, table: str
) -> dict[str, float]:
    """Compare our users and labels with a label file from KKBox."""
    create_cohort(connection, cohort)
    label_cohort(connection, cohort)
    query = f"""
        SELECT (SELECT count(*) FROM {table}) AS official_users,
               count(*) AS shared_users,
               avg(ours.{TARGET_COLUMN}) AS our_rate,
               avg(official.{TARGET_COLUMN}) AS official_rate,
               avg(CAST(ours.{TARGET_COLUMN} = official.{TARGET_COLUMN} AS INTEGER))
                   AS same_label,
               count(*) FILTER (official.{TARGET_COLUMN} = 1) AS official_churners,
               count(*) FILTER (official.{TARGET_COLUMN} = 1
                                AND ours.{TARGET_COLUMN} = 0) AS bought_again
        FROM labels AS ours JOIN {table} AS official USING ({USER_ID})
    """
    result = connection.execute(query)
    names = [column[0] for column in result.description]
    return dict(zip(names, result.fetchall()[0], strict=True))


def official_churn_of_renewals(
    connection: duckdb.DuckDBPyConnection, cohort: date, table: str
) -> pd.DataFrame:
    """Return the official churn rate of users who did buy again within 30 days.

    By KKBox's own rule it should be 0. The users are grouped by how many days the new
    subscription added to their membership.
    """
    create_cohort(connection, cohort)
    return connection.execute(
        f"""
        WITH renewals AS (
            SELECT {USER_ID}, min(transaction_date) AS renewed,
                   arg_min(membership_expire_date, transaction_date) AS new_end
            FROM all_transactions SEMI JOIN cohort USING ({USER_ID})
            WHERE transaction_date > $cutoff AND is_cancel = 0
            GROUP BY {USER_ID}
        )
        SELECT new_end - expires >= {LONG_PLAN_DAYS} AS long_renewal,
               count(*) AS users, avg({TARGET_COLUMN}) AS official_rate
        FROM renewals
        JOIN cohort USING ({USER_ID})
        JOIN {table} USING ({USER_ID})
        WHERE renewed - expires < {DAYS_TO_RENEW}
        GROUP BY long_renewal
        ORDER BY long_renewal
        """,
        {"cutoff": cutoff_of(cohort)},
    ).df()
