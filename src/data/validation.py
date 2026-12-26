"""Validation building blocks shared by the Telco and KKBox pipelines."""

import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one data check."""

    name: str
    passed: bool
    detail: str


def file_sha256(path: Path) -> str:
    """Return the file's SHA-256 fingerprint, read in chunks to save memory."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
