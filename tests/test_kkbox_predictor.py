"""Tests for the predictions of the KKBox model."""

import copy

import numpy as np
import pytest

from kkbox_data import make_features
from src.models.kkbox_models import FINAL_MODEL, build_model
from src.models.kkbox_predictor import KKBoxPredictor, load_kkbox_predictor
from src.models.model_store import save_model
from src.models.retention import RetentionOffer
from src.utils.config import load_config

OFFER = RetentionOffer(cost=50, success_rate=0.3, months_kept=6)


@pytest.fixture(scope="module")
def users():
    data, _ = make_features()
    return data


@pytest.fixture(scope="module")
def model():
    return build_model(FINAL_MODEL, seed=1).fit(*make_features())


@pytest.fixture(scope="module")
def predictor(model) -> KKBoxPredictor:
    return KKBoxPredictor(model, OFFER, usual_price=149)


def test_score_gives_risk_level_and_decision(predictor, users):
    scores = predictor.score(users)
    risks = scores["churn_risk"]
    assert set(scores["risk_level"][risks >= 0.5]) == {"High"}
    assert set(scores["risk_level"][risks < 0.25]) == {"Low"}
    benefit = risks * 0.3 * 6 * predictor.monthly_price(users) - 50
    np.testing.assert_allclose(scores["expected_benefit"], benefit)
    assert (scores["contact"] == (benefit > 0)).all()


def test_monthly_price(predictor, users):
    """Free users would pay the usual price. Very short plans are limited."""
    three = users.head(3).assign(paid_per_day=[0, 3.3, 100])
    assert predictor.monthly_price(three).tolist() == pytest.approx([149, 99, 298])


def test_contributions_add_up_to_the_prediction(predictor, users):
    """SHAP values and the average prediction must give the risk in log-odds."""
    risks = predictor.score(users)["churn_risk"]
    log_odds = np.log(risks / (1 - risks))
    average = log_odds - predictor.contributions(users).sum(axis=1)
    np.testing.assert_allclose(average, average.iloc[0], atol=1e-6)


def test_reasons_are_the_strongest_contributions(predictor, users):
    user = users[(users["auto_renew"] == 0) & (users["days_30"] < 10)].head(1)
    reasons = predictor.explain(user, n_reasons=2)[0]
    assert {reason.feature for reason in reasons} == {"auto_renew", "days_30"}
    assert all(reason.effect > 0 for reason in reasons)


def test_saved_model_gives_the_same_predictions(model, predictor, users, tmp_path):
    config = copy.deepcopy(load_config())
    config["paths"]["models"] = str(tmp_path)
    save_model(tmp_path / "kkbox", {"model": model, "reference": {}}, {"model": "x"})
    loaded = load_kkbox_predictor(config, "latest")
    assert loaded.version == "v1"
    np.testing.assert_array_equal(
        loaded.score(users)["churn_risk"], predictor.score(users)["churn_risk"]
    )
