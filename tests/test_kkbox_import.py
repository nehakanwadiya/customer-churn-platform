"""Tests for unpacking and importing KKBox files. All users are made up."""

import copy
import subprocess
import sys
import zipfile
from datetime import date
from pathlib import Path

import duckdb
import pytest

from scripts import import_kkbox
from src.data.archives import ArchiveError, unpack_file
from src.data.kkbox import TABLES, connect, import_table, kkbox_files
from src.utils.config import load_config

TAR = Path(r"C:\Windows\System32\tar.exe")
needs_7z = pytest.mark.skipif(not TAR.is_file(), reason="needs the tar of Windows")

VALUES = {
    "msno": ("userA=", "userB="),
    "date": ("20170301", "20170331"),
    "transaction_date": ("20170131", "20170228"),
    "membership_expire_date": ("20170302", "19700101"),
    "registration_init_time": ("20110915", "20170101"),
    "gender": ("female", ""),
    "total_secs": ("1862.9", "-9223372036854.77"),
}


def write_csv(path: Path, table: str) -> None:
    columns = TABLES[table]
    rows = [[VALUES.get(name, ("1", "0"))[i] for name in columns] for i in (0, 1)]
    lines = [",".join(line) for line in ([*columns], *rows)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def config(tmp_path):
    config = copy.deepcopy(load_config())
    for name in ("raw", "processed"):
        (tmp_path / name).mkdir()
        config["datasets"]["kkbox"][f"{name}_dir"] = str(tmp_path / name)
    config["datasets"]["kkbox"]["memory_limit"] = "500MB"
    return config


@pytest.fixture
def files(config):
    return kkbox_files(config)


def run_import(monkeypatch, config, *arguments) -> int:
    monkeypatch.setattr(import_kkbox, "load_config", lambda: config)
    monkeypatch.setattr(sys, "argv", ["import_kkbox", *arguments])
    return import_kkbox.main()


def test_values_keep_their_meaning(files):
    write_csv(files.csv("transactions"), "transactions")
    write_csv(files.csv("members_v3"), "members_v3")
    with connect(files, "500MB") as connection:
        assert import_table(connection, files, "transactions") == 2
        import_table(connection, files, "members_v3")
        rows = connection.execute(
            "SELECT transaction_date, membership_expire_date, is_auto_renew "
            "FROM transactions ORDER BY transaction_date"
        ).fetchall()
        same_users = connection.execute(
            "SELECT count(*) FROM transactions JOIN members_v3 USING (user_id)"
        ).fetchall()
        genders = connection.execute("SELECT gender FROM members_v3").fetchall()
        columns = connection.table("transactions").columns
    assert rows == [
        (date(2017, 1, 31), date(2017, 3, 2), 1),
        (date(2017, 2, 28), date(1970, 1, 1), 0),
    ]
    assert same_users == [(2,)]
    assert set(genders) == {("female",), (None,)}
    assert "msno" not in columns


def test_impossible_date_becomes_empty(files):
    path = files.csv("user_logs")
    write_csv(path, "user_logs")
    path.write_text(path.read_text().replace("20170331", "20170231"))
    with connect(files, "500MB") as connection:
        import_table(connection, files, "user_logs")
        empty = connection.execute("SELECT count(*) FROM user_logs WHERE date IS NULL")
        assert empty.fetchall() == [(1,)]


def test_wrong_value_stops_the_import(files):
    path = files.csv("train")
    path.write_text("msno,is_churn\nuserA=,maybe\n")
    with connect(files, "500MB") as connection, pytest.raises(duckdb.Error):
        import_table(connection, files, "train")
    assert not files.parquet("train").exists()


def test_columns_in_another_order_stop_the_import(files):
    files.csv("train").write_text("is_churn,msno\n1,0\n")
    with connect(files, "500MB") as connection, pytest.raises(ValueError, match="Expe"):
        import_table(connection, files, "train")


@needs_7z
def test_import_from_the_kaggle_download(files, config, monkeypatch, tmp_path):
    """One ZIP file that contains 7z files, some of them with folders inside."""
    with zipfile.ZipFile(files.raw / "download.zip", "w") as bundle:
        for table in TABLES:
            folder = tmp_path / table / "data"
            folder.mkdir(parents=True)
            write_csv(folder / f"{table}.csv", table)
            packed = tmp_path / f"{table}.csv.7z"
            content = f"data/{table}.csv" if table.endswith("v2") else "."
            where = folder.parent if table.endswith("v2") else folder
            subprocess.run(
                [TAR, "--format", "7zip", "-cf", packed, "-C", where, content],
                check=True,
            )
            bundle.write(packed, packed.name)

    assert run_import(monkeypatch, config) == 0

    assert {path.stem for path in files.processed.glob("*.parquet")} == set(TABLES)
    assert [path.name for path in files.raw.iterdir()] == ["download.zip"]
    before = files.parquet("train").stat().st_mtime_ns
    assert run_import(monkeypatch, config) == 0
    assert files.parquet("train").stat().st_mtime_ns == before


def test_own_csv_files_are_kept(files, config, monkeypatch):
    for table in TABLES:
        write_csv(files.csv(table), table)
    assert run_import(monkeypatch, config) == 0
    assert len(list(files.raw.glob("*.csv"))) == len(TABLES)


def test_missing_and_unfinished_downloads_are_explained(
    files, config, monkeypatch, caplog
):
    assert run_import(monkeypatch, config) == 1
    assert "train.csv.7z is not in" in caplog.text

    (files.raw / "download.zip").write_bytes(b"PK\x03\x04 half of a file")
    assert run_import(monkeypatch, config) == 1
    assert "still downloading" in caplog.text


@needs_7z
def test_broken_archive_is_reported(tmp_path):
    broken = tmp_path / "train.csv.7z"
    broken.write_bytes(b"7z\xbc\xaf\x27\x1c broken")
    with pytest.raises(ArchiveError, match="Cannot unpack"):
        unpack_file(broken, "train.csv", tmp_path / "train.csv")
    assert [path.name for path in tmp_path.iterdir()] == ["train.csv.7z"]
