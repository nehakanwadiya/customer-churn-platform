"""Save and load versions of trained models. Shared by both datasets.

Each version has its own folder with the model and a readable description:

    models/telco/v1/model.joblib
    models/telco/v1/metadata.json

A version is never changed after saving, so it stays clear which model made which
prediction.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import sklearn

from src.data.validation import file_sha256

MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"


class ModelStoreError(RuntimeError):
    """Raised when a saved model is missing, damaged or cannot be used safely."""


@dataclass(frozen=True)
class SavedModel:
    """A trained model together with its description."""

    version: str
    artifact: Any
    metadata: dict[str, Any]


def list_versions(folder: Path) -> list[str]:
    """Return the complete versions in the folder, from old to new."""
    versions = [
        path.parent.name
        for path in folder.glob(f"v*/{METADATA_FILE}")
        if re.fullmatch(r"v\d+", path.parent.name)
    ]
    return sorted(versions, key=lambda version: int(version[1:]))


def read_metadata(folder: Path, version: str) -> dict[str, Any]:
    """Return the description of a version, without loading the model."""
    return json.loads((folder / version / METADATA_FILE).read_text(encoding="utf-8"))


def save_model(folder: Path, artifact: Any, metadata: dict[str, Any]) -> str:
    """Save the model as a new version and return the name of the version."""
    numbers = [
        int(path.name[1:]) for path in folder.glob("v*") if path.name[1:].isdigit()
    ]
    version = f"v{max(numbers, default=0) + 1}"
    target = folder / version
    target.mkdir(parents=True)

    joblib.dump(artifact, target / MODEL_FILE)
    description = {
        "version": version,
        "model_sha256": file_sha256(target / MODEL_FILE),
        "sklearn_version": sklearn.__version__,
        **metadata,
    }
    # Written last, so that a version without it is known to be incomplete
    (target / METADATA_FILE).write_text(
        json.dumps(description, indent=2), encoding="utf-8"
    )
    return version


def load_model(folder: Path, version: str = "latest") -> SavedModel:
    """Load a version, after checking that it can be used safely.

    Loading a joblib file can run code that is hidden in it. The checksum finds
    damaged files, but it cannot prove who made them. So only use model folders that
    come from your own training runs.
    """
    versions = list_versions(folder)
    if not versions:
        raise ModelStoreError(f"No saved model in {folder}")
    if version == "latest":
        version = versions[-1]
    elif version not in versions:
        raise ModelStoreError(f"Version {version} not found. Available: {versions}")

    metadata = read_metadata(folder, version)
    model_path = folder / version / MODEL_FILE
    if not model_path.is_file():
        raise ModelStoreError(f"Model file is missing: {model_path}")
    if file_sha256(model_path) != metadata["model_sha256"]:
        raise ModelStoreError(f"Model file is damaged or was changed: {model_path}")
    if metadata["sklearn_version"] != sklearn.__version__:
        raise ModelStoreError(
            f"Model {version} needs scikit-learn {metadata['sklearn_version']}, but "
            f"{sklearn.__version__} is installed"
        )
    return SavedModel(version, joblib.load(model_path), metadata)
