"""Tests for the checks of the KKBox tables."""

import pytest

from kkbox_data import N_USERS
from scripts import validate_kkbox
from src.data.kkbox import connect, kkbox_files
from src.data.kkbox_validation import (
    check_tables,
    count_oddities,
    describe_labels,
    describe_tables,
)


@pytest.fixture
def connection(kkbox_config):
    with connect(kkbox_files(kkbox_config), "500MB") as connection:
        yield connection


def failed_checks(connection) -> list[str]:
    return [result.name for result in check_tables(connection) if not result.passed]


def replace(connection, table: str, query: str) -> None:
    """Change a table for this connection only."""
    connection.execute(f"CREATE TABLE changed AS {query}")
    connection.execute(f"CREATE OR REPLACE VIEW {table} AS SELECT * FROM changed")


def test_good_tables_pass(connection):
    assert failed_checks(connection) == []


@pytest.mark.parametrize(
    ("table", "query", "check"),
    [
        (
            "train",
            "SELECT * FROM train UNION ALL (SELECT * FROM train LIMIT 1)",
            "One label",
        ),
        ("train", "SELECT user_id, 2 AS is_churn FROM train", "One label"),
        ("train", "SELECT user_id + 1 AS user_id, is_churn FROM train", "Every user"),
        (
            "members_v3",
            "SELECT * REPLACE (NULL AS registration_init_time) FROM members_v3",
            "No missing",
        ),
        ("members_v3", "FROM members_v3 UNION ALL FROM members_v3", "One row per user"),
        (
            "transactions",
            "SELECT * REPLACE (3 AS is_cancel) FROM transactions",
            "Flags are 0 or 1",
        ),
        (
            "user_logs",
            "SELECT * REPLACE (date + 60 AS date) FROM user_logs",
            "Days between",
        ),
        ("user_logs", "FROM user_logs UNION ALL FROM user_logs", "One row per user"),
    ],
)
def test_each_problem_is_found(connection, table, query, check):
    replace(connection, table, query)
    failed = failed_checks(connection)
    assert len(failed) == 1
    assert failed[0].startswith(check)


def test_totals(connection):
    tables = {name: rest for name, *rest in describe_tables(connection)}
    assert tables["train"][:2] == [N_USERS, N_USERS]
    assert tables["transactions"][1] == N_USERS
    assert str(tables["user_logs_v2"][3]) == "2017-03-31"

    labels = describe_labels(connection, "train")
    assert labels["churned"] == pytest.approx(0.1)
    assert labels["members_v3"] == pytest.approx(7 / 8)
    assert labels["transactions"] == 1

    oddities = {(odd.table, odd.name): odd for odd in count_oddities(connection)}
    # Every tenth user cancels in the last month, if it is before March 2017
    cancelled = sum(user % 10 == 0 and user % 8 < 4 for user in range(N_USERS))
    assert oddities["transactions", "Cancellation"].rows == cancelled
    no_gender = oddities["members_v3", "Gender missing"]
    assert no_gender.share == pytest.approx(1 / 3, abs=0.02)


def test_script_writes_a_report_without_users(kkbox_config, tmp_path, monkeypatch):
    monkeypatch.setattr(validate_kkbox, "load_config", lambda: kkbox_config)
    assert validate_kkbox.main() == 0
    report = (tmp_path / "kkbox_data_validation.md").read_text("utf-8")
    assert "FAIL" not in report
    with connect(kkbox_files(kkbox_config), "500MB") as connection:
        users = connection.execute("SELECT user_id FROM train").fetchall()
    assert not any(str(user) in report for (user,) in users)


def test_script_needs_the_import(kkbox_config, tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(validate_kkbox, "load_config", lambda: kkbox_config)
    kkbox_config["datasets"]["kkbox"]["processed_dir"] = str(tmp_path)
    assert validate_kkbox.main() == 1
    assert "scripts.import_kkbox" in caplog.text
