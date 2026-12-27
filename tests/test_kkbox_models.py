"""Tests for the KKBox models and their comparison."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from kkbox_data import make_features
from scripts.tune_kkbox_models import choose_settings, describe_decision
from src.evaluation.metrics import _weighted_pr_auc, compare_pr_auc
from src.models.kkbox_models import (
    LOGISTIC_REGRESSION,
    MODEL_NAMES,
    SIMPLE_RULE,
    build_model,
)


@pytest.fixture(scope="module")
def users() -> tuple[pd.DataFrame, pd.Series]:
    return make_features()


# The simple rule needs at least 1000 users in every group
@pytest.mark.parametrize("name", [name for name in MODEL_NAMES if name != SIMPLE_RULE])
def test_models_learn_and_repeat(name, users):
    data, churned = users
    train, test = slice(0, 2000), slice(2000, None)
    model = build_model(name, seed=1).fit(data[train], churned[train])
    risks = model.predict_proba(data[test])[:, 1]
    assert average_precision_score(churned[test], risks) > churned.mean() + 0.1
    again = build_model(name, seed=1).fit(data[train], churned[train])
    np.testing.assert_allclose(risks, again.predict_proba(data[test])[:, 1], rtol=1e-6)


def test_unknown_codes_do_not_stop_the_model(users):
    data, churned = users
    model = build_model(LOGISTIC_REGRESSION, seed=1).fit(data, churned)
    new = data.head(1).assign(payment_method=999.0, city=999.0)
    assert 0 <= model.predict_proba(new)[0, 1] <= 1


def test_weighted_pr_auc_equals_repeated_customers():
    random = np.random.default_rng(3)
    churned = (random.random(500) < 0.2).astype(float)
    risk = np.round(random.random(500), 1)  # Many customers share a risk
    weights = random.poisson(1, 500)
    order = np.argsort(-risk, kind="stable")
    last = np.append(np.flatnonzero(np.diff(risk[order])), 499)
    expected = average_precision_score(
        np.repeat(churned, weights), np.repeat(risk, weights)
    )
    result = _weighted_pr_auc(weights[order], churned[order], last)
    assert result == pytest.approx(expected)


def test_comparison_finds_the_better_model():
    random = np.random.default_rng(3)
    churned = random.random(3000) < 0.2
    noise = random.random(3000)
    risks = {"good": noise + churned, "copy": noise + churned, "bad": noise}
    table = compare_pr_auc(churned, risks, reference="good", seed=1)
    assert table.loc["bad", "gain_high"] < 0
    assert (table.loc["copy", ["gain", "gain_low", "gain_high"]] == 0).all()
    assert (table["low"] <= table["pr_auc"]).all()
    assert (table["pr_auc"] <= table["high"]).all()


def test_tuned_settings_must_be_better_on_all_rows():
    names = ["LightGBM", "LightGBM, tuned", "CatBoost", "CatBoost, tuned"]
    scores = pd.DataFrame({"pr_auc": [0.5, 0.4, 0.5, 0.6]}, index=names)
    scores["training_seconds"] = [10, 10, 50, 50]
    settings = {"LightGBM": {"num_leaves": 9}, "CatBoost": {"depth": 4}}
    chosen = choose_settings(settings, scores)
    assert chosen == {"LightGBM": {}, "CatBoost": {"depth": 4}}
    text = "\n".join(describe_decision(chosen, scores))
    assert "LightGBM: the starting settings are better" in text
    assert "The final model is **LightGBM**." in text
    assert "takes 5 times as long" in text
