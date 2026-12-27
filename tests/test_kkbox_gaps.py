"""Tests for finding days with missing payments."""

from datetime import date

import duckdb
import pytest

from src.data.kkbox_gaps import find_payment_gaps, forget_unreliable_outcomes

GAP = date(2016, 12, 5)


@pytest.fixture
def connection():
    """Ten automatic payments a day from November 2016 to February 2017."""
    with duckdb.connect() as connection:
        connection.execute(
            """
            CREATE TABLE all_transactions AS
            SELECT 41 AS payment_method_id, CAST(day AS DATE) AS transaction_date,
                   1 AS is_auto_renew, 0 AS is_cancel
            FROM generate_series(
                DATE '2016-11-01', DATE '2017-02-28', INTERVAL 1 DAY
            ) AS days(day), range(10)
            """
        )
        yield connection


def remove(connection, day: date) -> None:
    connection.execute("DELETE FROM all_transactions WHERE transaction_date = ?", [day])


def add(connection, day: date, payments: int) -> None:
    connection.execute(
        "INSERT INTO all_transactions SELECT 41, ?, 1, 0 FROM range(?)", [day, payments]
    )


def gaps(connection) -> list[date]:
    find_payment_gaps(connection, min_usual=5)
    return [row[0] for row in connection.execute("FROM payment_gaps").fetchall()]


def test_complete_days_have_no_gap(connection):
    assert gaps(connection) == []


def test_missing_day_is_found(connection):
    remove(connection, GAP)
    assert gaps(connection) == [GAP]


def test_payments_that_come_a_few_days_later_are_no_gap(connection):
    remove(connection, GAP)
    add(connection, date(2016, 12, 8), 8)
    assert gaps(connection) == []


def test_quiet_days_around_the_end_of_a_month_are_no_gap(connection):
    for day in (date(2016, 11, 29), date(2016, 11, 30), date(2016, 12, 1)):
        remove(connection, day)
    assert gaps(connection) == []


def test_small_payment_methods_are_left_out(connection):
    remove(connection, GAP)
    find_payment_gaps(connection)
    assert not connection.execute("FROM payment_gaps").fetchall()


@pytest.mark.parametrize(
    ("day", "unknown"),
    [
        (GAP, [1, 2, 6]),
        # The next payment comes after 28 days, so nobody looks like a churner
        (date(2017, 2, 13), []),
    ],
)
def test_outcomes_become_unknown_for_everyone_who_was_due(connection, day, unknown):
    """Users 1 and 2 were due, and user 6, who pays a day early. The others were not."""
    remove(connection, day)
    assert gaps(connection) == [day]
    connection.execute(
        """
        CREATE TABLE users AS
        SELECT *, CAST($day - INTERVAL 1 MONTH AS DATE) + paid_later AS paid
        FROM (VALUES
            (1, $day, 1.0, 41.0, 0), (2, $day, 1.0, 41.0, 1),
            (3, $day + 1, 1.0, 41.0, 1), (4, $day, 0.0, 41.0, 0),
            (5, $day, 1.0, 40.0, 0), (6, $day + 1, 1.0, 41.0, 0),
            (7, $day + 2, 1.0, 41.0, 0)
        ) AS users(user_id, expires, auto_renew, payment_method, paid_later)
        """,
        {"day": day},
    )
    connection.execute("CREATE TABLE cohort AS SELECT user_id, expires FROM users")
    connection.execute(
        """
        CREATE TABLE features AS
        SELECT user_id, auto_renew, payment_method,
               CAST(day(expires) AS DOUBLE) AS days_left,
               CAST(expires - paid - day(expires) AS DOUBLE) AS days_since_payment
        FROM users
        """
    )
    connection.execute(
        "CREATE TABLE labels AS SELECT user_id, user_id % 2 AS is_churn FROM cohort"
    )
    assert forget_unreliable_outcomes(connection) == len(unknown)
    empty = connection.execute(
        "SELECT user_id FROM labels WHERE is_churn IS NULL ORDER BY user_id"
    ).fetchall()
    assert [row[0] for row in empty] == unknown
