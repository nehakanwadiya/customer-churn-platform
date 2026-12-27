"""KKBox: unpack the downloaded files and convert them to Parquet.

Run from the project root with the virtual environment active, after downloading the
competition data into the raw folder from configs/config.yaml:

    python -m scripts.import_kkbox

Accepts the ZIP file from "Download All", the single 7z files or unpacked CSV files.
Files that are already imported are skipped, so you can run it again after a problem.
Needs about 40 GB of free space while it runs, and deletes only what it unpacked itself.
"""

import argparse
import logging
import sys
import time
import zipfile
from pathlib import Path

import duckdb

from src.data.archives import ArchiveError, unpack_file
from src.data.kkbox import TABLES, KKBoxFiles, connect, import_table, kkbox_files
from src.utils.config import load_config
from src.utils.logger import setup_logging

logger = logging.getLogger(__name__)


def provide_csv(files: KKBoxFiles, table: str) -> list[Path]:
    """Make sure that the CSV file exists, and return the files created for it."""
    csv = files.csv(table)
    if csv.is_file():
        return []
    packed = files.raw / f"{csv.name}.7z"
    created = []
    if not packed.is_file():
        bundle = find_bundle(files, packed.name)
        logger.info("    taking %s out of %s", packed.name, bundle.name)
        unpack_file(bundle, packed.name, packed)
        created.append(packed)
    logger.info("    unpacking %s", packed.name)
    unpack_file(packed, csv.name, csv)
    return [*created, csv]


def find_bundle(files: KKBoxFiles, name: str) -> Path:
    """Return the downloaded ZIP file that contains a file."""
    for bundle in sorted(files.raw.glob("*.zip")):
        if not zipfile.is_zipfile(bundle):
            raise ArchiveError(f"{bundle} is not complete. Is it still downloading?")
        with zipfile.ZipFile(bundle) as content:
            if any(member.split("/")[-1] == name for member in content.namelist()):
                return bundle
    raise FileNotFoundError(f"{name} is not in {files.raw}")


def main() -> int:
    """Import every table and return the exit code."""
    parser = argparse.ArgumentParser(description="Import the KKBox data.")
    parser.add_argument("--again", action="store_true", help="Replace imported tables")
    again = parser.parse_args().again
    config = load_config()
    setup_logging(config["logging"]["level"])
    files = kkbox_files(config)

    with connect(files, config["datasets"]["kkbox"]["memory_limit"]) as connection:
        for table in TABLES:
            if files.parquet(table).is_file() and not again:
                logger.info("%s is already imported", table)
                continue
            logger.info("Importing %s", table)
            start = time.perf_counter()
            try:
                created = provide_csv(files, table)
                rows = import_table(connection, files, table)
            except (ArchiveError, OSError, ValueError, duckdb.Error) as error:
                logger.error("Cannot import %s. %s", table, error)
                return 1
            for path in created:
                path.unlink()
            size = files.parquet(table).stat().st_size / 1e6
            seconds = time.perf_counter() - start
            logger.info("    %s rows, %.0f MB, %.0f s", f"{rows:,}", size, seconds)
    logger.info("Everything is in %s", files.processed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
