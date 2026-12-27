"""Features of KKBox users, calculated in DuckDB.

Training and prediction use the same query. It gets a cutoff day and reads nothing
after it, so a feature can never contain the outcome.
"""

from datetime import date

import duckdb

from src.data.kkbox import USER_ID

LOG_DAYS = 90  # How far back the listening features look
RETURN_DAYS = 30  # A longer break counts as having left and come back

# Every feature with the reason for it
FEATURES = {
    # The last transaction decides how and when the membership ends
    "auto_renew": "Renewal happens by itself, the strongest signal in the analysis",
    "cancelled": "The user has already cancelled",
    "plan_days": "Trials and long plans are renewed less often than monthly plans",
    "paid": "Price of the membership, 0 for a free one",
    "paid_per_day": "Compares the price of short and long plans",
    "discount": "List price minus paid price. Offers attract less loyal users",
    "payment_method": "Some methods renew more reliably than others",
    "days_left": "A membership that ends later leaves more time to decide",
    "days_since_payment": "How long ago the user last made a decision",
    # The payment history shows habits
    "transactions": "Users who have renewed often tend to do it again",
    "member_days": "Time since the first transaction in the data",
    "cancellations": "Earlier cancellations, even if the user came back",
    "auto_renew_share": "Shows whether automatic renewal is new or a habit",
    "different_plans": "Users who switch plans are less settled",
    "different_methods": "The same for payment methods",
    "times_returned": "Has left before and come back",
    "longest_break": "The longest time without a membership, in days",
    "recent_payments": "Transactions in the last 90 days",
    # Listening shows whether the user still needs the service
    "days_7": "Days with listening in the last week",
    "days_30": "Days with listening in the last 30 days",
    "days_30_before": "The same for the 30 days before, to see a change",
    "days_change": "Listening less than before can announce leaving",
    "hours_30": "Hours of listening in the last 30 days",
    "hours_per_day": "Hours on a day with listening, the intensity of use",
    "songs_30": "Different songs per listening day, the variety of use",
    "finished_percent": "Songs played to the end. A low share can mean no interest",
    "skipped_percent": "Songs stopped in the first quarter",
    "days_since_listening": f"Days since the last listening, at most {LOG_DAYS}",
    # What the user entered at registration
    "age": "Empty if it is not between 10 and 90",
    "gender": "0 not given, 1 female, 2 male",
    "city": "Code of the city",
    "registered_via": "Code of the registration channel",
    "days_registered": "Age of the account",
}
CATEGORICAL_FEATURES = ("payment_method", "gender", "city", "registered_via")

# The values of most users who left the fields empty
_NO_CITY = 1
_NO_CHANNEL = 7


def create_features(
    connection: duckdb.DuckDBPyConnection, cutoff: date, users: str = "cohort"
) -> None:
    """Create the table ``features`` for the users in a table with ``expires``."""
    _create_payment_features(connection, cutoff, users)
    _create_listening_features(connection, cutoff, users)
    selected = ", ".join(f"CAST({name} AS FLOAT) AS {name}" for name in FEATURES)
    connection.execute(
        f"""
        CREATE OR REPLACE TABLE features AS
        WITH joined AS (
            SELECT payments.*,
                   date_diff('day', $cutoff, expires) AS days_left,
                   paid / greatest(plan_days, 1) AS paid_per_day,
                   coalesce(days_7, 0) AS days_7,
                   coalesce(days_30, 0) AS days_30,
                   coalesce(days_30_before, 0) AS days_30_before,
                   coalesce(days_30 - days_30_before, 0) AS days_change,
                   coalesce(hours_30, 0) AS hours_30,
                   hours_30 / nullif(days_30, 0) AS hours_per_day,
                   unique_songs / nullif(days_30, 0) AS songs_30,
                   100 * finished / nullif(songs, 0) AS finished_percent,
                   100 * skipped / nullif(songs, 0) AS skipped_percent,
                   coalesce(days_since_listening, {LOG_DAYS}) AS days_since_listening,
                   CASE WHEN bd BETWEEN 10 AND 90 THEN bd END AS age,
                   CASE gender WHEN 'female' THEN 1 WHEN 'male' THEN 2 ELSE 0 END
                       AS gender,
                   -- A missing member row would give the outcome away (see the
                   -- analysis), so these users look like others with empty fields
                   coalesce(city, {_NO_CITY}) AS city,
                   coalesce(registered_via, {_NO_CHANNEL}) AS registered_via,
                   greatest(
                       date_diff('day', registration_init_time, $cutoff), member_days
                   ) AS days_registered
            FROM payments
            JOIN {users} USING ({USER_ID})
            LEFT JOIN listening USING ({USER_ID})
            LEFT JOIN members_v3 USING ({USER_ID})
        )
        SELECT {USER_ID}, {selected} FROM joined
        """,
        {"cutoff": cutoff},
    )


def _create_payment_features(
    connection: duckdb.DuckDBPyConnection, cutoff: date, users: str
) -> None:
    connection.execute(
        f"""
        CREATE OR REPLACE TABLE payments AS
        WITH known AS (
            SELECT *,
                   lag(transaction_date) OVER history AS previous_day,
                   lag(membership_expire_date) OVER history AS previous_end
            FROM all_transactions SEMI JOIN {users} USING ({USER_ID})
            WHERE transaction_date <= $cutoff
            WINDOW history AS (PARTITION BY {USER_ID} ORDER BY position)
        ),
        breaks AS (
            -- Some memberships "end" before they were bought. They are not a break.
            SELECT *,
                   CASE WHEN is_cancel = 0 AND previous_end >= previous_day
                        THEN greatest(transaction_date - previous_end, 0)
                   END AS break_days
            FROM known
        )
        SELECT {USER_ID},
               arg_max(is_auto_renew, position) AS auto_renew,
               arg_max(is_cancel, position) AS cancelled,
               arg_max(payment_plan_days, position) AS plan_days,
               arg_max(actual_amount_paid, position) AS paid,
               -- Some rows have a list price of 0 although something was paid
               greatest(
                   arg_max(plan_list_price - actual_amount_paid, position), 0
               ) AS discount,
               arg_max(payment_method_id, position) AS payment_method,
               date_diff('day', max(transaction_date), $cutoff) AS days_since_payment,
               count(*) AS transactions,
               date_diff('day', min(transaction_date), $cutoff) AS member_days,
               sum(is_cancel) AS cancellations,
               avg(is_auto_renew) AS auto_renew_share,
               count(DISTINCT payment_plan_days) AS different_plans,
               count(DISTINCT payment_method_id) AS different_methods,
               count(*) FILTER (break_days >= {RETURN_DAYS}) AS times_returned,
               coalesce(max(break_days), 0) AS longest_break,
               count(*) FILTER (transaction_date > $cutoff - 90) AS recent_payments
        FROM breaks GROUP BY {USER_ID}
        """,
        {"cutoff": cutoff},
    )


def _create_listening_features(
    connection: duckdb.DuckDBPyConnection, cutoff: date, users: str
) -> None:
    connection.execute(
        f"""
        CREATE OR REPLACE TABLE listening AS
        WITH days AS (
            SELECT *, date_diff('day', date, $cutoff) AS age,
                   num_25 + num_50 + num_75 + num_985 + num_100 AS played,
                   -- Impossible times are limited to between 0 and 24 hours
                   least(greatest(total_secs, 0), 86400) / 3600 AS hours
            FROM (FROM user_logs UNION ALL FROM user_logs_v2)
            SEMI JOIN {users} USING ({USER_ID})
            WHERE date <= $cutoff AND date > $cutoff - {LOG_DAYS}
        )
        SELECT {USER_ID},
               count(*) FILTER (age < 7) AS days_7,
               count(*) FILTER (age < 30) AS days_30,
               count(*) FILTER (age BETWEEN 30 AND 59) AS days_30_before,
               sum(hours) FILTER (age < 30) AS hours_30,
               sum(num_unq) FILTER (age < 30) AS unique_songs,
               sum(played) FILTER (age < 30) AS songs,
               sum(num_100) FILTER (age < 30) AS finished,
               sum(num_25) FILTER (age < 30) AS skipped,
               min(age) AS days_since_listening
        FROM days GROUP BY {USER_ID}
        """,
        {"cutoff": cutoff},
    )
