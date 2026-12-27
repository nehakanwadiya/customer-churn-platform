"""Tests for the exploratory analysis of KKBox."""

from datetime import date

import pandas as pd
import pytest

from scripts import kkbox_eda
from src.data import kkbox_charts
from src.data.kkbox import connect, kkbox_files
from src.data.kkbox_eda import churn_by_month, load_snapshot, official_churn_of_renewals
from src.data.kkbox_labels import combine_transactions

JANUARY = date(2017, 1, 1)


@pytest.fixture
def connection(kkbox_config):
    with connect(kkbox_files(kkbox_config), "500MB") as connection:
        combine_transactions(connection)
        yield connection


def sorted_rows(data: pd.DataFrame) -> pd.DataFrame:
    return data.sort_values(list(data.columns)).reset_index(drop=True)


def test_snapshot_does_not_change_with_the_future(connection):
    """Without anything after the cutoff, only the outcome may be different."""
    before = load_snapshot(connection, JANUARY).drop(columns="is_churn")
    connection.execute(
        "DELETE FROM all_transactions WHERE transaction_date >= '2017-01-01'"
    )
    connection.execute(
        "CREATE TABLE known_logs AS FROM user_logs WHERE date < '2017-01-01'"
    )
    connection.execute("CREATE OR REPLACE VIEW user_logs AS FROM known_logs")
    after = load_snapshot(connection, JANUARY)
    assert (after["is_churn"] == 1).all()  # Nobody renews any more
    pd.testing.assert_frame_equal(
        sorted_rows(before), sorted_rows(after.drop(columns="is_churn"))
    )


def test_snapshot_has_no_user_ids(connection):
    data = load_snapshot(connection, JANUARY)
    assert not {"user_id", "msno"} & set(data.columns)
    assert data["days_listened"].between(0, 30).all()
    assert 0 < data["is_churn"].mean() < 1


def test_months_match_the_snapshot(connection):
    months = churn_by_month(connection, [JANUARY])
    data = load_snapshot(connection, JANUARY)
    expected = data.groupby("auto_renew")["is_churn"].agg(["size", "mean"])
    assert months["users"].tolist() == expected["size"].tolist()
    assert months["churn_rate"].tolist() == pytest.approx(expected["mean"].tolist())


def test_wrong_official_labels_are_found(connection):
    connection.execute(
        "CREATE OR REPLACE VIEW train AS SELECT user_id, 1 AS is_churn FROM members_v3"
    )
    result = official_churn_of_renewals(connection, date(2017, 2, 1), "train")
    assert result["long_renewal"].tolist() == [False, True]
    assert result["official_rate"].tolist() == [1, 1]


def test_script_writes_charts_and_a_report_without_users(
    kkbox_config, tmp_path, monkeypatch
):
    monkeypatch.setattr(kkbox_eda, "load_config", lambda: kkbox_config)
    monkeypatch.setattr(kkbox_charts, "MIN_GROUP_SIZE", 1)
    assert kkbox_eda.main() == 0

    assert len(list((tmp_path / "figures").glob("kkbox_*.png"))) == 5
    report = (tmp_path / "kkbox_eda.md").read_text("utf-8")
    assert "## Labels" in report
    with connect(kkbox_files(kkbox_config), "500MB") as connection:
        users = connection.execute("SELECT user_id FROM train").fetchall()
    assert not any(str(user) in report for (user,) in users)


def test_small_groups_are_not_shown():
    assert kkbox_charts.MIN_GROUP_SIZE >= 100
