"""Tests for drift, stored predictions, the health check and retraining."""

import copy
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from monitoring.drift import build_reference, largest_shift, measure_drift
from monitoring.health import Status, judge, measure_performance
from monitoring.prediction_log import PredictionLog
from monitoring.telco import RISK_COLUMN, build_telco_reference, monitored_columns
from scripts import monitor_telco, retrain_telco
from src.data.telco_cleaning import clean_telco
from src.evaluation.metrics import brier_gain
from src.models.model_store import list_versions, load_model, save_model
from src.models.telco_predictor import load_telco_predictor
from src.models.telco_training import describe_training, train_final_model
from src.utils.config import load_config

NOW = datetime.now(UTC)


# Drift


@pytest.fixture
def population() -> pd.DataFrame:
    random = np.random.default_rng(1)
    return pd.DataFrame(
        {
            "bill": random.normal(70, 20, 5000),
            "plan": random.choice(["A", "B"], 5000, p=[0.7, 0.3]),
        }
    )


def test_customers_of_the_same_kind_show_no_drift(population):
    reference = build_reference(population.iloc[:4000])
    drift = measure_drift(reference, population.iloc[4000:])
    assert (drift < 0.1).all()


def test_only_the_changed_feature_shows_drift(population):
    reference = build_reference(population.iloc[:4000])
    changed = population.iloc[4000:].assign(bill=lambda data: data["bill"] + 20)
    drift = measure_drift(reference, changed)
    assert drift.index[0] == "bill"
    assert drift["bill"] > 0.2 > 0.1 > drift["plan"]


def test_index_matches_a_calculation_by_hand():
    reference = build_reference(pd.DataFrame({"plan": ["A"] * 5000 + ["B"] * 5000}))
    now = pd.DataFrame({"plan": ["A"] * 8000 + ["B"] * 2000})
    drift = measure_drift(reference, now)
    by_hand = 0.3 * np.log(0.8 / 0.5) - 0.3 * np.log(0.2 / 0.5)
    assert drift["plan"] == pytest.approx(by_hand, abs=0.001)


def test_values_that_are_new_or_gone_are_counted():
    reference = build_reference(pd.DataFrame({"plan": ["A"] * 500 + ["B"] * 500}))
    now = pd.DataFrame({"plan": ["A"] * 500 + ["C"] * 500})
    drift = measure_drift(reference, now)
    assert np.isfinite(drift["plan"]) and drift["plan"] > 1
    assert largest_shift(reference["plan"], now["plan"])[1:] in [(0.5, 0), (0, 0.5)]


def test_largest_shift_names_the_range():
    reference = build_reference(pd.DataFrame({"bill": np.arange(1000)}))
    shift = largest_shift(reference["bill"], pd.Series([950.0] * 100))
    assert shift == ("above 899.1", pytest.approx(0.1), 1)


def test_tiny_differences_between_equal_risks_are_no_drift(train):
    """Many customers can have almost the same risk, for example 3.31% and 3.32%."""
    before = np.linspace(0.0330, 0.0331, len(train))
    now = monitored_columns(train, before + 0.0002)
    drift = measure_drift(build_telco_reference(train, before), now)
    assert drift[RISK_COLUMN] < 0.01


def test_missing_column_is_reported(population):
    with pytest.raises(ValueError, match=r"Columns are missing: \['plan'\]"):
        measure_drift(build_reference(population), population[["bill"]])


# Stored predictions


@dataclass
class Scored:
    customer_id: str
    churn_risk: float
    contact: bool = True


@pytest.fixture
def log(tmp_path) -> PredictionLog:
    return PredictionLog(tmp_path / "new folder" / "log.db")


def add(log, name, risk, days_ago=0, version="v1"):
    customers = pd.DataFrame({"customerID": [name], "tenure": ["5"]})
    time = NOW - timedelta(days=days_ago)
    log.add_predictions(customers, [Scored(name, risk)], version, time)


def test_log_returns_the_last_recent_prediction_of_this_model(log):
    add(log, "twice", 0.1, days_ago=2)
    add(log, "twice", 0.9, days_ago=1)
    add(log, "long ago", 0.5, days_ago=40)
    add(log, "other model", 0.5, version="v2")

    customers, results = log.read(NOW - timedelta(days=30), "v1")

    assert customers.to_dict("records") == [{"customerID": "twice", "tenure": "5"}]
    assert results["churn_risk"].tolist() == [0.9]
    assert results["churned"].isna().all()


def test_outcome_counts_only_if_it_came_after_the_prediction(log):
    add(log, "left", 0.8, days_ago=10)
    add(log, "came back", 0.3, days_ago=1)
    log.add_outcomes({"left": True, "came back": True}, NOW - timedelta(days=5))

    _, results = log.read(NOW - timedelta(days=30), "v1")

    churned = results.set_index("customer_id")["churned"]
    assert churned["left"] == 1
    assert np.isnan(churned["came back"])


def test_empty_log_gives_empty_tables(log):
    customers, results = log.read(NOW, "v1")
    assert customers.empty and results.empty


# Health check


def results_with(actual_rate: float, predicted_rate: float, separation: float):
    """Make up 2,000 results with a known quality."""
    random = np.random.default_rng(1)
    churned = (np.arange(2000) < 2000 * actual_rate).astype(int)
    risks = random.normal(0, 0.1, 2000) + separation * (churned - churned.mean())
    risks = np.clip(risks - risks.mean() + predicted_rate, 0, 1)
    return pd.DataFrame({"churned": churned, "churn_risk": risks})


@pytest.mark.parametrize(
    ("results", "status", "reason"),
    [
        (results_with(0.3, 0.3, separation=0.2), Status.OK, "No large change"),
        (results_with(0.3, 0.3, separation=0.0), Status.RETRAIN, "less well"),
        (results_with(0.4, 0.3, separation=0.2), Status.RETRAIN, "40.0% really"),
    ],
)
def test_status_follows_from_the_results(results, status, reason):
    performance = measure_performance(results, expected_roc_auc=0.85, seed=1)
    decision, reasons = judge(None, performance)
    assert decision is status
    assert reason in " ".join(reasons)


def test_large_drift_alone_needs_a_closer_look_but_no_retraining():
    decision, reasons = judge(pd.Series({"bill": 0.3, "plan": 0.05}), None)
    assert decision is Status.INVESTIGATE
    assert reasons == ["Large change compared with training: bill"]


def test_too_few_outcomes_give_no_judgement():
    results = results_with(0.3, 0.3, 0.2)
    results["churned"] = results["churned"].where(results.index % 20 == 0)
    assert measure_performance(results, expected_roc_auc=0.85, seed=1) is None


def test_brier_gain():
    churned = np.array([1, 0] * 200)
    good, bad = np.where(churned, 0.8, 0.2), np.where(churned, 0.6, 0.4)
    noise = np.random.default_rng(1).normal(0, 0.01, 400)

    gain, low, high = brier_gain(churned, before=bad + noise, after=good)

    assert gain == pytest.approx(0.16 - 0.04, abs=0.002)
    assert 0 < low < gain < high
    assert brier_gain(churned, before=good, after=bad + noise)[2] < 0


# From an alarm to a new model


@pytest.fixture
def production(raw_customers, tmp_path, monkeypatch):
    """A small model in production that has scored 400 customers."""
    config = copy.deepcopy(load_config())
    config["paths"] = {name: str(tmp_path / name) for name in config["paths"]}
    config["datasets"]["telco"]["processed_dir"] = str(tmp_path)
    config["monitoring"]["telco_database"] = str(tmp_path / "log.db")
    for folder in config["paths"].values():
        (tmp_path / folder).mkdir()
    for script in (monitor_telco, retrain_telco):
        monkeypatch.setattr(script, "load_config", lambda: config)
    monkeypatch.setattr(retrain_telco, "start_experiment", lambda *_: None)
    monkeypatch.setattr(retrain_telco, "log_final_model", lambda *_: None)

    raw = pd.concat([raw_customers] * 5, ignore_index=True)
    raw["customerID"] = [f"{number:04}-TESTS" for number in raw.index]
    data = clean_telco(raw)
    data.to_parquet(tmp_path / "train.parquet")
    data.iloc[:0].to_parquet(tmp_path / "validation.parquet")
    trained = train_final_model(data, seed=1)
    reference = build_telco_reference(data, trained.typical_risks)
    artifact = {
        "model": trained.model,
        "explainer": trained.explainer,
        "reference": reference,
    }
    metadata = describe_training(trained, data, {"roc_auc": 0.9}, seed=1)
    save_model(tmp_path / "models" / "telco", artifact, metadata)

    predictor = load_telco_predictor(config, "latest")
    log = PredictionLog(tmp_path / "log.db")
    log.add_predictions(raw, predictor.predict(raw), "v1")
    return raw, tmp_path


def run(script, monkeypatch, *arguments) -> int:
    monkeypatch.setattr(sys, "argv", ["script", *map(str, arguments)])
    return script.main()


def write_outcomes(raw, folder, churned):
    path = folder / "outcomes.csv"
    outcomes = pd.DataFrame({"customerID": raw["customerID"], "Churn": churned})
    outcomes.to_csv(path, index=False)
    return path


def test_good_model_is_kept(production, monkeypatch):
    raw, folder = production
    outcomes = write_outcomes(raw, folder, raw["Churn"])

    assert run(monitor_telco, monkeypatch, "--outcomes", outcomes) == 0
    assert "**OK.**" in (folder / "reports" / "telco_monitoring.md").read_text("utf-8")
    assert (folder / "figures" / "telco_monitoring.png").is_file()

    assert run(retrain_telco, monkeypatch) == 0
    assert list_versions(folder / "models" / "telco") == ["v1"]


def test_outdated_model_raises_an_alarm_and_is_replaced(production, monkeypatch):
    """The customers behave the other way round: now the loyal ones leave."""
    raw, folder = production
    models = folder / "models" / "telco"
    churned = np.where(raw["Contract"] == "Month-to-month", "No", "Yes")
    outcomes = write_outcomes(raw, folder, churned)

    alarm = run(monitor_telco, monkeypatch, "--outcomes", outcomes)
    assert alarm == monitor_telco.RETRAIN_EXIT_CODE

    assert run(retrain_telco, monkeypatch, "--dry-run") == 0
    assert list_versions(models) == ["v1"]

    assert run(retrain_telco, monkeypatch) == 0
    assert list_versions(models) == ["v1", "v2"]
    assert load_model(models).metadata["replaces"] == "v1"


def test_monitoring_without_outcomes_still_checks_the_customers(
    production, monkeypatch
):
    _, folder = production
    assert run(monitor_telco, monkeypatch) == 0
    report = (folder / "reports" / "telco_monitoring.md").read_text("utf-8")
    assert "The outcome is known for 0 customers" in report


def test_retraining_needs_enough_outcomes(production, monkeypatch):
    assert run(retrain_telco, monkeypatch) == 1


@pytest.mark.parametrize("content", ["customerID\nA\n", "customerID,Churn\nA,maybe\n"])
def test_wrong_outcomes_file_is_rejected(production, monkeypatch, content):
    _, folder = production
    path = folder / "wrong.csv"
    path.write_text(content)
    assert run(monitor_telco, monkeypatch, "--outcomes", path) == 1
