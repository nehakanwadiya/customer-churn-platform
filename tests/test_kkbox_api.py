"""Tests for the KKBox part of the prediction service."""

import copy
import json
from datetime import date

import pytest
from fastapi.testclient import TestClient

from api import main
from api.kkbox import EXAMPLE_USER, User
from kkbox_data import make_features
from src.models.explanations import LinearExplainer
from src.models.kkbox_models import build_model
from src.models.kkbox_models import FINAL_MODEL as KKBOX_MODEL
from src.models.model_store import save_model
from src.models.telco_models import FINAL_MODEL, build_tuned_model
from src.utils.config import load_config

METADATA = {
    "trained_at": "2026-01-01T00:00:00+00:00",
    "training_rows": 80,
    "test_metrics": {"pr_auc": 0.6},
}


@pytest.fixture
def start_service(train, tmp_path, monkeypatch):
    """Return a function that starts the service with the models in a test folder."""
    config = copy.deepcopy(load_config())
    config["paths"]["models"] = str(tmp_path)
    config["monitoring"]["telco_database"] = str(tmp_path / "log.db")
    monkeypatch.setattr(main, "load_config", lambda: config)
    model = build_tuned_model(FINAL_MODEL, seed=1).fit(train, train["Churn"])
    artifact = {"model": model, "explainer": LinearExplainer(model, train)}
    save_model(tmp_path / "telco", artifact, METADATA | {"model": FINAL_MODEL})
    return lambda: TestClient(main.app, raise_server_exceptions=False)


@pytest.fixture
def client(start_service, tmp_path):
    model = build_model(KKBOX_MODEL, seed=1).fit(*make_features())
    metadata = METADATA | {"model": KKBOX_MODEL}
    save_model(tmp_path / "kkbox", {"model": model, "reference": {}}, metadata)
    with start_service() as client:
        yield client


def test_prediction_for_one_user(client):
    response = client.post("/kkbox/predict", json=EXAMPLE_USER)
    body = response.json()
    assert response.status_code == 200
    assert body["user_id"] == "example"
    assert 0 <= body["churn_risk"] <= 1
    assert body["contact"] is (body["expected_benefit"] > 0)
    assert len(body["reasons"]) == 3

    predictor = main.app.state.kkbox
    history = User.model_validate(EXAMPLE_USER).to_history()
    expected = predictor.predict_user(history, date(2017, 2, 28))
    assert body["churn_risk"] == round(expected.churn_risk, 4)


def test_unknown_values_are_empty_in_the_answer(client, monkeypatch):
    """Without listening there is no share of finished songs. JSON knows no NaN."""
    predictor = main.app.state.kkbox
    explain = predictor.explain
    monkeypatch.setattr(predictor, "explain", lambda data, _: explain(data, 33))
    silent = EXAMPLE_USER | {"listening": [], "member": None}
    response = client.post("/kkbox/predict", json=silent)
    assert response.status_code == 200
    values = {row["feature"]: row["value"] for row in response.json()["reasons"]}
    assert values["finished_percent"] is None
    assert values["days_30"] == 0


def test_model_details(client):
    assert client.get("/kkbox/model").json()["model"] == KKBOX_MODEL
    assert client.get("/model").json()["model"] == FINAL_MODEL


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"as_of": "2016-01-01"}, "no transaction until"),
        ({"as_of": "2017-06-01"}, "membership ends on 2017-03-14"),
        ({"transactions": []}, "transactions"),
        ({"listening": EXAMPLE_USER["listening"] * 2}, "one entry per day"),
        ({"member": EXAMPLE_USER["member"] | {"gender": "x"}}, "member.gender"),
        ({"member": EXAMPLE_USER["member"] | {"city": 40_000}}, "member.city"),
        ({"age": 30}, "age"),
    ],
)
def test_invalid_user_gets_an_explanation(client, change, problem):
    response = client.post("/kkbox/predict", json=EXAMPLE_USER | change)
    assert response.status_code == 422
    assert problem in response.text


def test_impossible_number_is_rejected(client):
    body = json.dumps(EXAMPLE_USER).replace("5400.0", "NaN")
    response = client.post(
        "/kkbox/predict", content=body, headers={"content-type": "application/json"}
    )
    assert response.status_code == 422


def test_telco_works_without_a_kkbox_model(start_service, caplog):
    with start_service() as client:
        assert client.get("/health").status_code == 200
        response = client.post("/kkbox/predict", json=EXAMPLE_USER)
    assert response.status_code == 503
    assert "no KKBox model" in response.text
    assert "/kkbox is not available" in caplog.text
