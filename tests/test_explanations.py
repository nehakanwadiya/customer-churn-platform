"""Tests for the explanations of predictions."""

import numpy as np
import pandas as pd
import pytest
import shap

from src.models.explanations import (
    LinearExplainer,
    effects_by_value,
    original_features,
)
from src.models.telco_models import FINAL_MODEL, build_tuned_model


@pytest.fixture
def model(train):
    return build_tuned_model(FINAL_MODEL, seed=1).fit(train, train["Churn"])


def test_contributions_match_the_shap_library(model, train):
    encoded = model.named_steps["preprocessor"].transform(train)
    background = shap.maskers.Independent(encoded, max_samples=len(encoded))
    library = shap.LinearExplainer(model.named_steps["classifier"], background)
    expected = pd.DataFrame(library(encoded).values, columns=encoded.columns)
    contract = [name for name in encoded if name.startswith("Contract_")]

    ours = LinearExplainer(model, train).contributions(train)

    np.testing.assert_allclose(ours["tenure"], expected["tenure"], atol=1e-9)
    np.testing.assert_allclose(
        ours["Contract"], expected[contract].sum(axis=1), atol=1e-9
    )
    np.testing.assert_allclose(ours.sum(axis=1), expected.sum(axis=1), atol=1e-9)


def test_contributions_add_up_to_the_prediction(model, train):
    contributions = LinearExplainer(model, train).contributions(train).sum(axis=1)
    log_odds = model.decision_function(train)
    np.testing.assert_allclose(contributions, log_odds - log_odds.mean(), atol=1e-9)


def test_top_reasons_belong_to_the_right_customer(model, train):
    """The new customer has a monthly contract, and the other one has a contract."""
    customers = train.iloc[[0, 79]]
    new, loyal = LinearExplainer(model, train).top_reasons(customers, n_reasons=2)

    assert {reason.feature for reason in new} == {"tenure", "Contract"}
    assert {reason.value for reason in new} == {1, "Month-to-month"}
    assert all(reason.effect > 0 for reason in new)
    assert {reason.value for reason in loyal} == {80, "One year"}
    assert all(reason.effect < 0 for reason in loyal)


def test_original_features():
    encoded = pd.Index(["tenure", "Contract_One year", "Contract_type_A"])
    original = pd.Index(["tenure", "Contract", "Contract_type"])
    assert original_features(encoded, original) == [
        "tenure",
        "Contract",
        "Contract_type",
    ]
    with pytest.raises(ValueError, match="No original feature found for column: age"):
        original_features(pd.Index(["age"]), original)


def test_effects_by_value_keeps_the_order():
    values = pd.Series([1.0, 0.0, 1.0, np.nan, 0.0])
    effects = pd.Series([2.0, -1.0, 4.0, 0.5, -3.0])
    result = effects_by_value(values, effects)
    assert result.to_dict() == {"0": -2.0, "1": 3.0, "missing": 0.5}
    assert list(result.index) == ["0", "1", "missing"]


def test_effects_of_many_values_are_grouped():
    values = pd.Series(range(100), dtype="float32")
    result = effects_by_value(values, values / 100, n_groups=4)
    assert len(result) == 4
    assert result.is_monotonic_increasing
    assert result.notna().all()
    assert result.index[0].startswith("0 to")
