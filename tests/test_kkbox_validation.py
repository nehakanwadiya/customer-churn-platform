"""Tests for the checks of the KKBox tables."""

import copy

import pytest

from kkbox_data import N_USERS, write_kkbox_csv_files
from scripts import validate_kkbox
from src.data.kkbox import TABLES, connect, import_table, kkbox_files
from src.data.kkbox_validation import (
    check_tables,
    count_oddities,
    describe_labels,
    describe_tables,
)
from src.utils.config import load_config


@pytest.fixture
def config(tmp_path):
    """Imported made-up tables, and a config that points to them."""
    config = copy.deepcopy(load_config())
    config["paths"]["reports"] = str(tmp_path)
    kkbox = config["datasets"]["kkbox"]
    kkbox |= {"raw_dir": str(tmp_path), "processed_dir": str(tmp_path)}
    kkbox["memory_limit"] = "500MB"
    write_kkbox_csv_files(tmp_path)
    files = kkbox_files(config)
    with connect(files, "500MB") as connection:
        for table in TABLES:
            import_table(connection, files, table)
    return config


@pytest.fixture
def connection(config):
    with connect(kkbox_files(config), "500MB") as connection:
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
    assert tables["transactions"][:2] == [11 * N_USERS, N_USERS]
    assert str(tables["user_logs_v2"][3]) == "2017-03-28"

    labels = describe_labels(connection, "train")
    assert labels["churned"] == pytest.approx(0.1)
    assert labels["members_v3"] == pytest.approx(7 / 8)
    assert labels["transactions"] == 1

    oddities = {(odd.table, odd.name): odd for odd in count_oddities(connection)}
    assert oddities["transactions", "Cancellation"].rows == N_USERS / 10
    no_gender = oddities["members_v3", "Gender missing"]
    assert no_gender.share == pytest.approx(1 / 3, abs=0.02)


def test_script_writes_a_report_without_users(config, tmp_path, monkeypatch):
    monkeypatch.setattr(validate_kkbox, "load_config", lambda: config)
    assert validate_kkbox.main() == 0
    report = (tmp_path / "kkbox_data_validation.md").read_text("utf-8")
    assert "FAIL" not in report
    with connect(kkbox_files(config), "500MB") as connection:
        users = connection.execute("SELECT user_id FROM train").fetchall()
    assert not any(str(user) in report for (user,) in users)


def test_script_needs_the_import(config, tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(validate_kkbox, "load_config", lambda: config)
    (tmp_path / "train.parquet").unlink()
    assert validate_kkbox.main() == 1
    assert "scripts.import_kkbox" in caplog.text
