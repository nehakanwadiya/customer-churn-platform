"""Tests for saving and loading model versions."""

import json

import pytest

from src.models.model_store import (
    ModelStoreError,
    list_versions,
    load_model,
    save_model,
)


def test_saving_creates_new_versions_and_keeps_the_old_ones(tmp_path):
    assert save_model(tmp_path, {"weights": 1}, {"seed": 42}) == "v1"
    assert save_model(tmp_path, {"weights": 2}, {"seed": 43}) == "v2"

    latest, first = load_model(tmp_path), load_model(tmp_path, "v1")

    assert (latest.version, latest.artifact, latest.metadata["seed"]) == (
        "v2",
        {"weights": 2},
        43,
    )
    assert (first.version, first.artifact) == ("v1", {"weights": 1})


def test_versions_are_sorted_by_number(tmp_path):
    for _ in range(11):
        save_model(tmp_path, "model", {})
    assert list_versions(tmp_path)[-2:] == ["v10", "v11"]
    assert load_model(tmp_path).version == "v11"


def test_incomplete_version_is_skipped_and_never_reused(tmp_path):
    save_model(tmp_path, "good", {})
    (tmp_path / "v2").mkdir()  # For example after a crash while saving

    assert load_model(tmp_path).version == "v1"
    assert save_model(tmp_path, "next", {}) == "v3"


def test_changed_model_file_is_rejected(tmp_path):
    save_model(tmp_path, "good", {})
    (tmp_path / "v1" / "model.joblib").write_bytes(b"something else")
    with pytest.raises(ModelStoreError, match="damaged or was changed"):
        load_model(tmp_path)


def test_other_sklearn_version_is_rejected(tmp_path):
    save_model(tmp_path, "good", {})
    path = tmp_path / "v1" / "metadata.json"
    metadata = json.loads(path.read_text()) | {"sklearn_version": "0.1"}
    path.write_text(json.dumps(metadata))
    with pytest.raises(ModelStoreError, match=r"needs scikit-learn 0\.1"):
        load_model(tmp_path)


def test_missing_models_are_reported(tmp_path):
    with pytest.raises(ModelStoreError, match="No saved model"):
        load_model(tmp_path / "nothing")
    save_model(tmp_path, "good", {})
    with pytest.raises(ModelStoreError, match="Version v7 not found"):
        load_model(tmp_path, "v7")
