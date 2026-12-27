"""Tests for the model definitions and the churn metrics."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from src.data.telco_cleaning import clean_telco
from src.evaluation.metrics import churn_metrics
from src.models.telco_models import BASELINE, MODEL_NAMES, build_model


@pytest.fixture
def train(raw) -> pd.DataFrame:
    """80 customers. The newer half has a monthly contract and mostly churned."""
    data = pd.concat([raw] * 40, ignore_index=True)
    data["tenure"] = [str(month) for month in range(1, 81)]
    data["TotalCharges"] = "100"
    is_new = data.index < 40
    data.loc[is_new, "Contract"] = "Month-to-month"
    data.loc[is_new & (data.index % 8 != 0), "Churn"] = "Yes"
    return clean_telco(data)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_model_learns_an_obvious_pattern(train, name):
    model = build_model(name, seed=1).fit(train, train["Churn"])

    probability = model.predict_proba(train)

    assert probability.shape == (80, 2)
    assert probability.sum(axis=1) == pytest.approx(1)
    assert probability[:40, 1].mean() > probability[40:, 1].mean() + 0.3


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_churn_weight_raises_the_predicted_risk(train, name):
    """Checks that each library's own weight setting has the intended effect."""
    # Only tenure varies, and 25% churn at both values, so there is no pattern and
    # models can only learn the churn rate
    same = pd.concat([train.iloc[[0]]] * 80, ignore_index=True)
    same["tenure"] = [1, 2] * 40
    churned = pd.Series([1, 1, 0, 0, 0, 0, 0, 0] * 10)

    plain = build_model(name, seed=1).fit(same, churned)
    weighted = build_model(name, seed=1, churn_weight=3).fit(same, churned)

    assert plain.predict_proba(same)[0, 1] == pytest.approx(0.25, abs=0.06)
    assert weighted.predict_proba(same)[0, 1] == pytest.approx(0.5, abs=0.06)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_models_can_be_copied_and_repeated(train, name):
    """Cross-validation copies models, and the seed must give the same result."""
    model = build_model(name, seed=1, churn_weight=2)
    first = clone(model).fit(train, train["Churn"]).predict_proba(train)
    second = clone(model).fit(train, train["Churn"]).predict_proba(train)
    np.testing.assert_array_equal(first, second)


def test_baseline_predicts_the_churn_rate_for_everyone(train):
    model = build_model(BASELINE, seed=1).fit(train, train["Churn"])
    assert model.predict_proba(train)[:, 1] == pytest.approx(train["Churn"].mean())


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="Unknown model: Magic"):
        build_model("Magic", seed=1)


def test_churn_metrics():
    churned = np.array([1, 1, 0, 0])
    probability = np.array([0.9, 0.4, 0.5, 0.1])

    metrics = churn_metrics(churned, probability)

    # At 0.5, the first and third customers are predicted to churn
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5
    assert metrics["accuracy"] == 0.5
    assert metrics["roc_auc"] == 0.75  # 3 of the 4 pairs are ranked correctly
    assert metrics["brier"] == pytest.approx((0.01 + 0.36 + 0.25 + 0.01) / 4)
    assert churn_metrics(churned, probability, threshold=0.3)["recall"] == 1
