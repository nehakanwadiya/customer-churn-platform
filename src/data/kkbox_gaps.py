"""Find days on which payments are missing in KKBox's data.

Without the payment of a loyal user, the membership seems to end. If the next monthly
payment comes too late, the user looks like a churner who never left. A model would
learn this false pattern, so the outcome of these users has to count as unknown.
"""

import duckdb

from src.data.kkbox import TARGET_COLUMN, USER_ID
from src.data.kkbox_labels import DAYS_TO_RENEW

# With fewer payments per day, chance alone causes large differences between days
MIN_USUAL_PAYMENTS = 300
# Around the end of a month, payments regularly move to its last day
STABLE_DAYS = "BETWEEN 2 AND 27"


def find_payment_gaps(
    connection: duckdb.DuckDBPyConnection, min_usual: int = MIN_USUAL_PAYMENTS
) -> None:
    """Create ``payment_gaps`` with the days and payment methods that are affected.

    A day is affected if a method has less than half of its usual automatic payments,
    and the next seven days do not make up for at least half of the missing ones.
    """
    connection.execute(
        f"""
        CREATE OR REPLACE TABLE payment_gaps AS
        WITH counts AS (
            SELECT payment_method_id, transaction_date AS day, count(*) AS payments
            FROM all_transactions WHERE is_auto_renew = 1 AND is_cancel = 0
            GROUP BY payment_method_id, transaction_date
        ),
        calendar AS (
            SELECT payment_method_id, CAST(unnest(generate_series(
                       min(day), max(day), INTERVAL 1 DAY
                   )) AS DATE) AS day
            FROM counts GROUP BY payment_method_id
        ),
        compared AS (
            SELECT payment_method_id, day, coalesce(payments, 0) AS payments,
                   median(coalesce(payments, 0)) OVER (
                       PARTITION BY payment_method_id ORDER BY day
                       ROWS BETWEEN 7 PRECEDING AND 7 FOLLOWING
                   ) AS usual
            FROM calendar LEFT JOIN counts USING (payment_method_id, day)
        ),
        made_up AS (
            SELECT *,
                   coalesce(sum(greatest(payments - usual, 0))
                       FILTER (day(day) {STABLE_DAYS}) OVER (
                           PARTITION BY payment_method_id ORDER BY day
                           ROWS BETWEEN 1 FOLLOWING AND 7 FOLLOWING
                       ), 0) AS later
            FROM compared
        )
        SELECT day, payment_method_id, payments, CAST(usual AS INTEGER) AS usual
        FROM made_up
        WHERE usual >= {int(min_usual)} AND payments < usual / 2
          AND day(day) {STABLE_DAYS} AND later < (usual - payments) / 2
        ORDER BY day, payment_method_id
        """
    )


def forget_unreliable_outcomes(connection: duckdb.DuckDBPyConnection) -> int:
    """Empty the outcomes in ``labels`` that a gap can turn into false churn.

    This concerns all users whose automatic payment was due on such a day, whether they
    seem to have left or not. Most users pay on the day their membership ends. Some pay
    one day earlier. Their last payment was then exactly one month before the gap.

    Where the next monthly payment comes in time to see that a user stayed, for example
    after a gap in February, the outcomes are kept.
    """
    affected = f"""
        SELECT {USER_ID} FROM cohort JOIN features USING ({USER_ID})
        JOIN payment_gaps ON features.payment_method = payment_gaps.payment_method_id
        WHERE features.auto_renew = 1
          AND (
              cohort.expires = payment_gaps.day
              OR cohort.expires = payment_gaps.day + 1
              AND cohort.expires - CAST(days_left + days_since_payment AS INTEGER)
                  = CAST(payment_gaps.day - INTERVAL 1 MONTH AS DATE)
          )
          AND date_diff('day', cohort.expires, payment_gaps.day + INTERVAL 1 MONTH)
              >= {DAYS_TO_RENEW}
    """
    connection.execute(
        f"UPDATE labels SET {TARGET_COLUMN} = NULL WHERE {USER_ID} IN ({affected})"
    )
    return connection.execute(f"SELECT count(*) FROM ({affected})").fetchall()[0][0]
