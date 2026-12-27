"""Tests for the prediction service, with a small model instead of the real one."""

import copy
import json
import sqlite3
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from api import main
from api.schemas import EXAMPLE_CUSTOMER, Customer, to_raw_table
from monitoring.prediction_log import PredictionLog
from src.data.telco import CATEGORIES, EXPECTED_COLUMNS, TARGET_COLUMN
from src.models.explanations import LinearExplainer
from src.models.model_store import ModelStoreError, save_model
from src.models.telco_models import FINAL_MODEL, build_tuned_model
from src.models.telco_predictor import load_telco_predictor
from src.utils.config import load_config

METADATA = {
    "model": FINAL_MODEL,
    "trained_at": "2026-01-01T00:00:00+00:00",
    "training_rows": 80,
    "test_metrics": {"pr_auc": 0.6},
}


@pytest.fixture
def config(tmp_path, monkeypatch):
    """Let the service use an empty test folder for models and stored predictions."""
    config = copy.deepcopy(load_config())
    config["paths"]["models"] = str(tmp_path)
    config["monitoring"]["telco_database"] = str(tmp_path / "log.db")
    monkeypatch.setattr(main, "load_config", lambda: config)
    return config


@pytest.fixture
def client(config, train, tmp_path):
    model = build_tuned_model(FINAL_MODEL, seed=1).fit(train, train["Churn"])
    artifact = {"model": model, "explainer": LinearExplainer(model, train)}
    save_model(tmp_path / "telco", artifact, METADATA)
    with TestClient(main.app, raise_server_exceptions=False) as client:
        yield client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_version": "v1"}


def test_model_details(client):
    assert client.get("/model").json() == METADATA | {"version": "v1"}


def test_single_prediction(client):
    response = client.post("/predict", json=EXAMPLE_CUSTOMER)

    body = response.json()
    assert response.status_code == 200
    assert body["customerID"] == "0001-AAAAA"
    assert body["risk_level"] == "High"
    assert body["contact"] is True
    assert body["model_version"] == "v1"
    assert len(body["reasons"]) == 3
    tenure = next(r for r in body["reasons"] if r["feature"] == "tenure")
    assert (repr(tenure["value"]), tenure["direction"]) == ("2", "raises risk")


def test_service_and_batch_file_give_the_same_risk(client, config, raw_customers):
    """The text from the CSV file and the JSON request must mean the same."""
    raw = raw_customers.drop(columns="Churn")
    customers = [
        row
        | {
            "SeniorCitizen": int(row["SeniorCitizen"]),
            "tenure": int(row["tenure"]),
            "MonthlyCharges": float(row["MonthlyCharges"]),
            "TotalCharges": float(row["TotalCharges"]),
        }
        for row in raw.to_dict("records")
    ]

    response = client.post("/predict/batch", json={"customers": customers})

    from_file = load_telco_predictor(config, "latest").predict(raw)
    assert [
        (p["customerID"], p["churn_risk"]) for p in response.json()["predictions"]
    ] == [(p.customer_id, round(p.churn_risk, 4)) for p in from_file]


def test_new_customer_without_a_bill_is_accepted(client):
    customer = EXAMPLE_CUSTOMER | {"tenure": 0, "TotalCharges": None}
    assert client.post("/predict", json=customer).status_code == 200


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"Contract": "Weekly"}, "Contract"),
        ({"tenure": -1}, "tenure"),
        ({"tenure": 2.5}, "tenure"),
        ({"MonthlyCharges": "abc"}, "MonthlyCharges"),
        ({"Contrct": "One year"}, "Contrct"),  # Misspelled
        ({"TotalCharges": None}, "Blank TotalCharges"),  # Tenure is 2
        ({"InternetService": "No"}, "Service consistency"),
    ],
)
def test_invalid_customer_gets_an_explanation(client, change, problem):
    response = client.post("/predict", json=EXAMPLE_CUSTOMER | change)
    assert response.status_code == 422
    assert problem in response.text


@pytest.mark.parametrize("bill", ["Infinity", "NaN", "1e999"])
def test_impossible_number_is_rejected(client, bill):
    """Python reads these from JSON, but cannot write them back into a response."""
    body = json.dumps(EXAMPLE_CUSTOMER).replace("75.5", bill)
    response = client.post(
        "/predict", content=body, headers={"content-type": "application/json"}
    )
    assert response.status_code == 422
    assert [p["field"] for p in response.json()["detail"]] == ["MonthlyCharges"]


def test_broken_json_is_rejected(client):
    response = client.post(
        "/predict", content="{oops", headers={"content-type": "application/json"}
    )
    assert response.status_code == 422
    assert response.json()["detail"][0]["field"] == "body"


def test_rejection_does_not_repeat_customer_data(client):
    customer = EXAMPLE_CUSTOMER | {"customerID": "private" * 10, "Contract": "Weekly"}
    response = client.post("/predict", json=customer)
    assert response.status_code == 422
    assert "private" not in response.text
    assert "Weekly" not in response.text


def test_missing_field_is_rejected(client):
    customer = {k: v for k, v in EXAMPLE_CUSTOMER.items() if k != "Contract"}
    assert client.post("/predict", json=customer).status_code == 422


@pytest.mark.parametrize("size", [0, main.MAX_BATCH_SIZE + 1])
def test_batch_size_is_limited(client, size):
    customers = {"customers": [EXAMPLE_CUSTOMER] * size}
    assert client.post("/predict/batch", json=customers).status_code == 422


def test_unexpected_error_hides_the_details(client, monkeypatch, caplog):
    def fail(*args, **kwargs):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(main.app.state.predictor, "predict", fail)
    response = client.post("/predict", json=EXAMPLE_CUSTOMER)

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
    assert "secret detail" in caplog.text


def test_customer_data_is_not_logged(client, caplog):
    caplog.set_level("INFO")
    client.post("/predict", json=EXAMPLE_CUSTOMER)
    assert "POST /predict -> 200" in caplog.text
    assert "0001-AAAAA" not in caplog.text


def test_predictions_are_stored_for_monitoring(client, tmp_path):
    client.post("/predict/batch", json={"customers": [EXAMPLE_CUSTOMER] * 2})
    client.post("/predict", json=EXAMPLE_CUSTOMER | {"customerID": "other"})

    log = PredictionLog(tmp_path / "log.db")
    customers, results = log.read(datetime(2026, 1, 1, tzinfo=UTC), "v1")

    assert results["customer_id"].tolist() == ["0001-AAAAA", "other"]
    assert customers.loc[0].to_dict() == {
        name: str(value) for name, value in EXAMPLE_CUSTOMER.items()
    }


def test_service_works_even_if_storing_fails(client, monkeypatch, caplog):
    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("disk is full")

    monkeypatch.setattr(main.app.state.log, "add_predictions", fail)
    assert client.post("/predict", json=EXAMPLE_CUSTOMER).status_code == 200
    assert "Could not store 1 predictions" in caplog.text


def test_service_does_not_start_without_a_model(config):
    with pytest.raises(ModelStoreError, match="No saved model"):
        with TestClient(main.app):
            pass


def test_request_fields_match_the_dataset():
    assert set(Customer.model_fields) == EXPECTED_COLUMNS - {TARGET_COLUMN}
    raw = to_raw_table([Customer(**EXAMPLE_CUSTOMER)])
    for column, allowed in CATEGORIES.items():
        if column != TARGET_COLUMN:
            assert raw.loc[0, column] in allowed
