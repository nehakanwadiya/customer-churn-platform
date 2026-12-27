"""Run the real KKBox scripts one after another on made-up users."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts import (
    compare_kkbox_models,
    explain_kkbox_model,
    monitor_kkbox,
    predict_kkbox,
    prepare_kkbox,
    train_kkbox,
    tune_kkbox_models,
)
from src.data.kkbox import kkbox_files
from src.data.kkbox_months import kkbox_months, load_months
from src.models import kkbox_models
from src.models.kkbox_predictor import load_kkbox_predictor, predictions_path

SCRIPTS = (
    prepare_kkbox,
    compare_kkbox_models,
    tune_kkbox_models,
    train_kkbox,
    explain_kkbox_model,
)


@pytest.fixture
def config(kkbox_config, tmp_path, monkeypatch):
    """Send every file that the scripts write to a temporary folder."""
    kkbox = kkbox_config["datasets"]["kkbox"]
    tables = tmp_path / "tables"
    shutil.copytree(kkbox["processed_dir"], tables)
    kkbox |= {"processed_dir": str(tables), "tuning_trials": 2}
    (tmp_path / "metrics").mkdir()
    kkbox_config["paths"] |= {
        "metrics": str(tmp_path / "metrics"),
        "models": str(tmp_path / "models"),
    }
    kkbox_config["mlflow"] = {"database": str(tmp_path / "mlflow.db")}
    settings = tmp_path / "settings.yaml"
    monkeypatch.setattr(kkbox_models, "TUNED_SETTINGS_PATH", settings)
    monkeypatch.setattr(tune_kkbox_models, "TUNED_SETTINGS_PATH", settings)
    for script in (*SCRIPTS, predict_kkbox, monitor_kkbox):
        monkeypatch.setattr(script, "load_config", lambda: kkbox_config)
    return kkbox_config


def test_from_tables_to_a_saved_model(config, tmp_path):
    for script in SCRIPTS:
        assert script.main() == 0, script.__name__

    tuned = yaml.safe_load((tmp_path / "settings.yaml").read_text("utf-8"))
    assert kkbox_models.FINAL_MODEL in tuned
    predictor = load_kkbox_predictor(config, "latest")
    assert predictor.version == "v1"
    assert predictor.metadata["test_month"] == "2017-02"

    files, months = kkbox_files(config), kkbox_months(config)
    new_users = load_months(files, [months.new])
    scores = predictor.score(new_users)
    assert scores["churn_risk"].between(0, 1).all()
    np.testing.assert_array_equal(scores["contact"], scores["expected_benefit"] > 0)

    assert predict_kkbox.main([]) == 0
    saved = pd.read_parquet(predictions_path(files, months.new, "v1"))
    assert saved["expected_benefit"].is_monotonic_decreasing
    saved = saved.set_index("user_id")["churn_risk"]
    np.testing.assert_array_equal(saved[new_users["user_id"]], scores["churn_risk"])

    assert monitor_kkbox.main([]) == 0
    assert monitor_kkbox.main(["--month", "2017-02"]) in (0, 2)

    names = ("features", "model_comparison", "tuning", "final_model")
    names += ("explanations", "monitoring_2017-02", "monitoring_2017-03")
    reports = [Path(tmp_path / f"kkbox_{name}.md").read_text("utf-8") for name in names]
    users = load_months(files, months.all())["user_id"].astype(str)
    assert not any(user in report for report in reports for user in users.unique())


def test_scripts_explain_what_is_missing(config, caplog):
    assert compare_kkbox_models.main() == 1
    assert "prepare_kkbox" in caplog.text
    assert train_kkbox.main() == 1
    assert explain_kkbox_model.main() == 1
    assert predict_kkbox.main([]) == 1
    assert monitor_kkbox.main([]) == 1
