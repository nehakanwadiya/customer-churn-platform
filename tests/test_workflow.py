"""End-to-end tests: run the real scripts in order, on made-up customers.

Nothing here touches the real data, models or reports. Every script gets a config that
points to a temporary folder.
"""

import copy
import importlib
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import main as api_main
from src.data.telco import CATEGORIES, INTERNET_ADD_ONS
from src.utils.config import load_config

N_CUSTOMERS = 700


def make_customers(n_customers: int, seed: int) -> pd.DataFrame:
    """Make up a raw dataset in which short, monthly contracts churn more often."""
    random = np.random.default_rng(seed)
    data = pd.DataFrame(
        {
            column: random.choice(sorted(values), n_customers)
            for column, values in CATEGORIES.items()
        }
    )
    no_internet = data["InternetService"] == "No"
    data.loc[no_internet, "PhoneService"] = "Yes"  # Everyone has a service
    for column in INTERNET_ADD_ONS:
        choice = random.choice(["Yes", "No"], n_customers)
        data[column] = np.where(no_internet, "No internet service", choice)
    lines = random.choice(["Yes", "No"], n_customers)
    has_phone = data["PhoneService"] == "Yes"
    data["MultipleLines"] = np.where(has_phone, lines, "No phone service")

    tenure = random.integers(0, 73, n_customers)
    bill = random.uniform(20, 115, n_customers).round(2)
    total = (tenure * bill).round(2).astype(str)
    monthly = data["Contract"] == "Month-to-month"
    risk = 0.05 + 0.35 * monthly + 0.35 * (tenure < 12)
    letters = random.choice(list("ABCDEFGHIJ"), (n_customers, 5))
    return data.assign(
        customerID=[f"{i:04}-{''.join(row)}" for i, row in enumerate(letters)],
        tenure=tenure.astype(str),
        MonthlyCharges=bill.astype(str),
        TotalCharges=np.where(tenure == 0, " ", total),
        Churn=np.where(random.random(n_customers) < risk, "Yes", "No"),
    )


@pytest.fixture
def project(tmp_path, monkeypatch) -> dict[str, Any]:
    """A small project of its own, with raw data and empty folders."""
    config = copy.deepcopy(load_config())
    config["paths"] = {name: str(tmp_path / name) for name in config["paths"]}
    config["mlflow"]["database"] = str(tmp_path / "mlflow.db")
    config["monitoring"]["telco_database"] = str(tmp_path / "log.db")
    config["datasets"]["telco"] |= {
        "raw_dir": str(tmp_path),
        "raw_file": "raw.csv",
        "processed_dir": str(tmp_path),
        "expected_rows": N_CUSTOMERS,
        "tuning_trials": 2,
    }
    for folder in config["paths"].values():
        Path(folder).mkdir()
    make_customers(N_CUSTOMERS, seed=1).to_csv(tmp_path / "raw.csv", index=False)
    return config


@pytest.fixture
def run(project, monkeypatch):
    """Run a script like ``python -m scripts.<name>`` and expect it to succeed."""
    level = logging.getLogger().level

    def run_script(name: str, *arguments: Any) -> None:
        script = importlib.import_module(f"scripts.{name}")
        monkeypatch.setattr(script, "load_config", lambda: project)
        # Recording in MLflow has its own tests and would take most of the time
        for function in ("start_experiment", "log_final_model", "log_study"):
            monkeypatch.setattr(script, function, lambda *_: None, raising=False)
        monkeypatch.setattr(sys, "argv", [name, *map(str, arguments)])
        assert script.main() == 0, name

    yield run_script
    logging.getLogger().setLevel(level)


def test_from_raw_data_to_predictions_and_monitoring(
    project, run, tmp_path, monkeypatch
):
    reports = tmp_path / "reports"
    run("validate_telco")
    run("telco_eda")
    run("prepare_telco")
    run("train_telco")
    for name in ("data_validation", "eda", "preprocessing", "final_model"):
        assert (reports / f"telco_{name}.md").stat().st_size > 500, name

    # The splits contain every customer exactly once
    splits = [
        pd.read_parquet(tmp_path / f"{name}.parquet")["customerID"]
        for name in ("train", "validation", "test")
    ]
    assert pd.concat(splits).is_unique
    assert sum(map(len, splits)) == N_CUSTOMERS

    # The batch script and the service give the same predictions
    customers = make_customers(20, seed=2).drop(columns="Churn")
    customers.to_csv(tmp_path / "new.csv", index=False)
    run("predict_telco", tmp_path / "new.csv", "--output", tmp_path / "out.csv")
    batch = pd.read_csv(tmp_path / "out.csv").set_index("customerID")

    monkeypatch.setattr(api_main, "load_config", lambda: project)
    numbers = {"tenure": int, "MonthlyCharges": float, "SeniorCitizen": int}
    records = customers.astype(numbers).to_dict("records")
    for record in records:
        total = record["TotalCharges"].strip()
        record["TotalCharges"] = float(total) if total else None
    with TestClient(api_main.app) as client:
        response = client.post("/predict/batch", json={"customers": records})
    assert response.status_code == 200, response.text
    for answer in response.json()["predictions"]:
        expected = batch.loc[answer["customerID"]]
        assert answer["churn_risk"] == pytest.approx(expected["churn_risk"], abs=1e-4)
        assert answer["contact"] == expected["contact"]

    # The predictions of the service are there for monitoring
    run("monitor_telco")
    report = (reports / "telco_monitoring.md").read_text("utf-8")
    assert "20 customers scored" in report


def test_simulated_traffic_can_be_monitored(project, run, tmp_path, monkeypatch):
    run("prepare_telco")
    run("train_telco")
    simulation = importlib.import_module("scripts.simulate_telco_traffic")
    monkeypatch.setattr(simulation, "N_CUSTOMERS", 100)
    for scenario in ("normal", "changed"):
        run("simulate_telco_traffic", scenario)
        run(
            "monitor_telco",
            *("--database", tmp_path / f"telco_simulated_{scenario}.db"),
            *("--report", tmp_path / "reports" / f"{scenario}.md"),
        )
        report = (tmp_path / "reports" / f"{scenario}.md").read_text("utf-8")
        assert "The outcome is known for 100 customers" in report


def test_experiments(run, tmp_path, monkeypatch):
    # One round of cross-validation is enough to see that the scripts work
    for name in ("compare_telco_features", "compare_telco_models", "tune_telco_models"):
        script = importlib.import_module(f"scripts.{name}")
        monkeypatch.setattr(script, "N_REPEATS", 1)
    settings = tmp_path / "settings.yaml"
    monkeypatch.setattr(script, "TUNED_SETTINGS_PATH", settings)

    run("prepare_telco")
    run("compare_telco_features")
    run("compare_telco_models")
    run("tune_telco_models")
    run("evaluate_telco_models")
    run("explain_telco_model")

    assert settings.is_file()
    names = (
        "feature_engineering",
        "model_comparison",
        "tuning",
        "evaluation",
        "explanations",
    )
    for name in names:
        report = (tmp_path / "reports" / f"telco_{name}.md").read_text("utf-8")
        assert len(report) > 500, name
        assert "nan" not in report.lower().split(), name
    assert len(list((tmp_path / "metrics").glob("*.csv"))) == 4
