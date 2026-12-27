"""Tests for the users and labels of a month. All transactions are made up."""

from datetime import date

import duckdb
import pytest

from src.data.kkbox_labels import (
    combine_transactions,
    create_cohort,
    cutoff_of,
    label_cohort,
    last_day_needed,
    next_month,
)

JANUARY = date(2017, 1, 1)
START = ("2016-12-10", "2017-01-10", 0)  # Bought in December, ends on January 10


def run(*transactions, cohort=JANUARY) -> tuple[list, list]:
    """Return the cohort and the labels for the transactions of one user."""
    with duckdb.connect() as connection:
        for table in ("transactions", "transactions_v2"):
            connection.execute(
                f"""
                CREATE TABLE {table} (
                    user_id INTEGER, payment_method_id INTEGER,
                    payment_plan_days INTEGER, plan_list_price INTEGER,
                    transaction_date DATE, membership_expire_date DATE,
                    is_cancel INTEGER
                )
                """
            )
        for day, end, cancel in transactions:
            connection.execute(
                "INSERT INTO transactions VALUES (7, 41, 30, 149, ?, ?, ?)",
                [day, end, cancel],
            )
        combine_transactions(connection)
        create_cohort(connection, cohort)
        label_cohort(connection, cohort)
        users = connection.execute("SELECT expires FROM cohort").fetchall()
        labels = connection.execute("SELECT is_churn FROM labels").fetchall()
    return [day for (day,) in users], [label for (label,) in labels]


@pytest.mark.parametrize(
    ("later", "churned"),
    [
        ([], 1),
        ([("2017-01-10", "2017-02-10", 0)], 0),
        ([("2017-01-05", "2017-02-10", 0)], 0),
        ([("2017-02-08", "2017-03-10", 0)], 0),  # 29 days after the end
        ([("2017-02-09", "2017-03-10", 0)], 1),  # 30 days are too late
        ([("2017-01-08", "2017-01-08", 1)], 1),  # Cancelled and never came back
    ],
)
def test_churn_means_no_purchase_within_30_days(later, churned):
    assert run(START, *later) == ([date(2017, 1, 10)], [churned])


def test_cancellation_moves_the_end_forward():
    back_after_29_days = ("2017-02-08", "2017-03-10", 0)
    cancelled = ("2017-01-05", "2017-01-05", 1)
    assert run(START, cancelled, back_after_29_days)[1] == [1]


def test_users_are_chosen_by_what_is_known_at_the_cutoff():
    renewed_before = ("2016-12-31", "2017-02-10", 0)
    assert run(START, renewed_before) == ([], [])
    renewed_after = ("2017-01-01", "2017-02-10", 0)
    assert run(START, renewed_after) == ([date(2017, 1, 10)], [0])


def test_cancellation_comes_last_on_the_same_day():
    same_day = [("2016-12-31", "2017-01-20", 1), ("2016-12-31", "2017-02-20", 0)]
    assert run(START, *same_day)[0] == [date(2017, 1, 20)]


def test_dates():
    assert cutoff_of(date(2017, 3, 1)) == date(2017, 2, 28)
    assert next_month(date(2016, 12, 1)) == date(2017, 1, 1)
    # The last membership of February ends on the 28th, and 29 days later is March 29
    assert last_day_needed(date(2017, 2, 1)) == date(2017, 3, 29)
    with pytest.raises(ValueError, match="first day"):
        cutoff_of(date(2017, 2, 15))
