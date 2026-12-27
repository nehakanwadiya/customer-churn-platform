"""Tests for the path from raw customers to decisions, and for the batch script."""

import copy
import sys

import numpy as np
import pandas as pd
import pytest

from scripts import predict_telco
from src.models.explanations import LinearExplainer
from src.models.model_store import save_model
from src.models.retention import RetentionOffer
from src.models.risk_levels import risk_level
from src.models.telco_models import FINAL_MODEL, build_tuned_model
from src.models.telco_predictor import (
    InvalidCustomerError,
    TelcoPredictor,
)
from src.utils.config import load_config

OFFER = RetentionOffer(cost=50, success_rate=0.3, months_kept=12)


@pytest.fixture
def model(train):
    return build_tuned_model(FINAL_MODEL, seed=1).fit(train, train["Churn"])


@pytest.fixture
def predictor(model, train) -> TelcoPredictor:
    return TelcoPredictor(model, LinearExplainer(model, train), OFFER)


def test_raw_customers_get_the_same_risk_as_prepared_ones(
    predictor, model, train, raw_customers
):
    predictions = predictor.predict(raw_customers)

    risks = [prediction.churn_risk for prediction in predictions]
    np.testing.assert_allclose(risks, model.predict_proba(train)[:, 1])
    ids = [prediction.customer_id for prediction in predictions]
    assert ids == raw_customers["customerID"].tolist()


def test_known_outcome_does_not_change_the_prediction(predictor, raw_customers):
    with_outcome = predictor.predict(raw_customers)
    without_outcome = predictor.predict(raw_customers.drop(columns="Churn"))
    assert with_outcome == without_outcome


def test_single_customer_gets_the_same_result_as_in_a_batch(predictor, raw_customers):
    batch = predictor.predict(raw_customers)
    alone = predictor.predict(raw_customers.iloc[[5]])
    assert alone[0].churn_risk == pytest.approx(batch[5].churn_risk)
    assert [r.feature for r in alone[0].reasons] == [
        r.feature for r in batch[5].reasons
    ]


def test_customers_are_contacted_only_when_it_pays_off(predictor, raw_customers):
    new, *_, loyal = predictor.predict(raw_customers, n_reasons=2)

    assert new.contact and not loyal.contact
    assert new.expected_benefit == pytest.approx(
        new.churn_risk * 0.3 * 12 * 50.5 - 50
    )
    assert (new.risk_level, loyal.risk_level) == ("High", "Low")
    assert len(new.reasons) == 2


@pytest.mark.parametrize(
    ("column", "bad_value", "problem"),
    [
        ("Contract", "Weekly", "Category values"),
        ("MonthlyCharges", "inf", "Numeric values"),
        ("MonthlyCharges", "nan", "Numeric values"),
        ("TotalCharges", " ", "Blank TotalCharges"),
        ("TechSupport", "No internet service", "Service consistency"),
    ],
)
def test_invalid_customer_is_rejected(
    predictor, raw_customers, column, bad_value, problem
):
    raw_customers.loc[3, column] = bad_value
    with pytest.raises(InvalidCustomerError, match=problem):
        predictor.predict(raw_customers)


def test_missing_column_is_rejected(predictor, raw_customers):
    with pytest.raises(InvalidCustomerError, match=r"Missing: \['Contract'\]"):
        predictor.predict(raw_customers.drop(columns="Contract"))


def test_no_customers_give_no_predictions(predictor, raw_customers):
    assert predictor.predict(raw_customers.iloc[:0]) == []


@pytest.mark.parametrize(
    ("risk", "level"),
    [(0, "Low"), (0.249, "Low"), (0.25, "Medium"), (0.5, "High"), (1, "High")],
)
def test_risk_level(risk, level):
    assert risk_level(risk) == level


@pytest.fixture
def run_batch(model, train, tmp_path, monkeypatch):
    """Run the batch script with a small model that is saved in a test folder."""
    config = copy.deepcopy(load_config())
    config["paths"]["models"] = str(tmp_path / "models")
    monkeypatch.setattr(predict_telco, "load_config", lambda: config)

    def run(customers: pd.DataFrame, with_model: bool = True):
        if with_model:
            artifact = {"model": model, "explainer": LinearExplainer(model, train)}
            save_model(tmp_path / "models" / "telco", artifact, {})
        source, output = tmp_path / "customers.csv", tmp_path / "predictions.csv"
        customers.to_csv(source, index=False)
        arguments = ["predict_telco", str(source), "--output", str(output)]
        monkeypatch.setattr(sys, "argv", arguments)
        return predict_telco.main(), output

    return run


def test_batch_script_scores_a_file(run_batch, raw_customers):
    exit_code, output = run_batch(raw_customers.drop(columns="Churn"))

    table = pd.read_csv(output)
    assert exit_code == 0
    assert set(table["customerID"]) == set(raw_customers["customerID"])
    assert table["expected_benefit"].is_monotonic_decreasing
    assert table["reason_1"].str.contains("raises|lowers").all()


def test_batch_script_reports_problems_without_writing(run_batch, raw_customers):
    raw_customers.loc[0, "Contract"] = "Weekly"
    exit_code, output = run_batch(raw_customers)
    assert exit_code == 1
    assert not output.exists()


def test_batch_script_needs_a_trained_model(run_batch, raw_customers):
    exit_code, output = run_batch(raw_customers, with_model=False)
    assert exit_code == 1
    assert not output.exists()
