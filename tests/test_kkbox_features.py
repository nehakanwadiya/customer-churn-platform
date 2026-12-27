"""Tests for the KKBox features and the months they are used in."""

from datetime import date

import pandas as pd
import pytest

from scripts import prepare_kkbox
from src.data.kkbox import connect, kkbox_files
from src.data.kkbox_labels import combine_transactions, create_cohort, cutoff_of
from src.data.kkbox_months import KKBoxMonths, has_outcome, kkbox_months, load_months
from src.features.kkbox_features import CATEGORICAL_FEATURES, FEATURES, create_features
from src.utils.config import load_config

JANUARY = date(2017, 1, 1)


@pytest.fixture
def connection(kkbox_config):
    with connect(kkbox_files(kkbox_config), "500MB") as connection:
        combine_transactions(connection)
        yield connection


def january_features(connection) -> pd.DataFrame:
    create_cohort(connection, JANUARY)
    create_features(connection, cutoff_of(JANUARY))
    data = connection.execute("FROM features ORDER BY user_id").df()
    return data.set_index("user_id")


def change(connection, view: str, query: str) -> None:
    """Replace a table for this connection only."""
    connection.execute(f"CREATE TABLE new_{view} AS {query}")
    connection.execute(f"CREATE OR REPLACE VIEW {view} AS FROM new_{view}")


def test_features_do_not_change_with_the_future(connection):
    before = january_features(connection)
    connection.execute(
        "DELETE FROM all_transactions WHERE transaction_date >= '2017-01-01'"
    )
    change(connection, "user_logs", "FROM user_logs WHERE date < '2017-01-01'")
    change(connection, "user_logs_v2", "FROM user_logs_v2 LIMIT 0")
    pd.testing.assert_frame_equal(before, january_features(connection))


def test_missing_member_row_looks_like_empty_fields(connection):
    empty = "SELECT * REPLACE (0 AS bd, NULL AS gender, 1 AS city, 7 AS registered_via"
    change(
        connection,
        "members_v3",
        f"{empty}, DATE '2016-12-31' AS registration_init_time) FROM members_v3",
    )
    with_rows = january_features(connection)
    connection.execute(
        "CREATE OR REPLACE VIEW members_v3 AS FROM new_members_v3 LIMIT 0"
    )
    pd.testing.assert_frame_equal(with_rows, january_features(connection))


def test_payment_history(connection):
    """One user who paid, cancelled, left for 60 days and came back."""
    connection.execute("DELETE FROM all_transactions WHERE user_id <> 1")
    columns = """
        user_id, payment_method_id, payment_plan_days, plan_list_price,
        actual_amount_paid, is_auto_renew, transaction_date, membership_expire_date,
        is_cancel, position
    """
    connection.execute(
        f"""
        INSERT INTO all_transactions ({columns}) VALUES
        (1, 41, 30, 149, 149, 1, '2016-08-01', '2016-09-01', 0, 1),
        (1, 41, 30, 149, 149, 1, '2016-09-01', '2016-10-01', 0, 2),
        (1, 41, 30, 149, 149, 1, '2016-09-10', '2016-09-12', 1, 3),
        (1, 38, 30, 149, 100, 0, '2016-11-11', '2016-12-11', 0, 4),
        (1, 38, 30, 0, 100, 0, '2016-12-11', '2017-01-10', 0, 5)
        """
    )
    row = january_features(connection).loc[1]
    assert row["auto_renew"] == 0
    assert row["auto_renew_share"] == pytest.approx(3 / 5)
    assert row["transactions"] == 5
    assert row["cancellations"] == 1
    assert row["different_methods"] == 2
    assert (row["times_returned"], row["longest_break"]) == (1, 60)
    assert row["recent_payments"] == 2
    assert (row["days_left"], row["days_since_payment"]) == (10, 20)
    assert row["discount"] == 0  # A missing list price is not a discount
    assert row["days_30"] == 0
    assert row["days_since_listening"] == 90
    assert pd.isna(row["finished_percent"])


def test_every_feature_is_explained():
    assert set(CATEGORICAL_FEATURES) <= set(FEATURES)
    assert all(FEATURES.values())


def test_months_in_the_config_are_allowed():
    months = kkbox_months(load_config())
    assert months.test not in months.final_training
    assert has_outcome(months.test)
    assert not has_outcome(months.new)


def test_month_with_unknown_outcome_is_refused():
    december = date(2016, 12, 1)
    with pytest.raises(ValueError, match="not known before 2017-01"):
        KKBoxMonths([december], JANUARY, [december], date(2017, 2, 1), date(2017, 3, 1))


def test_script_prepares_every_month(kkbox_config, tmp_path, monkeypatch):
    # The shared tables stay unchanged: only the feature files go to another folder
    files = kkbox_files(kkbox_config)
    monkeypatch.setattr(
        type(files), "features", lambda _, month: tmp_path / "f" / f"{month}.parquet"
    )
    monkeypatch.setattr(prepare_kkbox, "load_config", lambda: kkbox_config)
    assert prepare_kkbox.main() == 0

    months = kkbox_months(kkbox_config)
    training = load_months(files, months.training)
    assert set(FEATURES) | {"user_id", "is_churn"} == set(training.columns)
    assert training["is_churn"].isin([0, 1]).all()
    assert load_months(files, [months.new])["is_churn"].isna().all()
    report = (tmp_path / "kkbox_features.md").read_text("utf-8")
    assert "not known yet" in report
    assert not any(str(user) in report for user in training["user_id"])
