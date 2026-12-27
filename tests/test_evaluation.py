"""Tests for the retention decision, the diagnostics and out-of-fold predictions."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from src.evaluation.cross_validation import out_of_fold_probabilities
from src.evaluation.diagnostics import (
    calibration_table,
    segment_table,
    share_of_churners_found,
)
from src.models.retention import RetentionOffer
from src.models.telco_models import (
    LOGISTIC_REGRESSION,
    build_model,
    build_tuned_model,
)

OFFER = RetentionOffer(cost=50, success_rate=0.5, months_kept=10)


def test_expected_benefit_is_revenue_kept_minus_cost():
    # 0.4 x 0.5 x 10 months x 100 dollars = 200 dollars kept
    assert OFFER.expected_benefit(0.4, 100) == pytest.approx(150)


def test_break_even_customer_has_no_benefit():
    probability = OFFER.break_even_probability(80)
    assert probability == pytest.approx(0.125)
    assert OFFER.expected_benefit(probability, 80) == pytest.approx(0)


def test_realized_benefit_counts_only_contacted_customers():
    benefit = OFFER.realized_benefit(
        contacted=np.array([True, True, False, False]),
        churned=np.array([1, 0, 1, 0]),
        monthly_charges=np.array([100, 100, 100, 100]),
    )
    # A churner reached, an unneeded offer, a missed churner and a loyal customer
    assert benefit.tolist() == [450, -50, 0, 0]


@pytest.mark.parametrize(
    "changes", [{"cost": 0}, {"success_rate": 0}, {"success_rate": 30}]
)
def test_impossible_offer_is_rejected(changes):
    settings = {"cost": 50, "success_rate": 0.3, "months_kept": 12}
    with pytest.raises(ValueError, match="must be above 0"):
        RetentionOffer(**(settings | changes))


def test_calibration_table_groups_customers_by_risk():
    probability = np.array([0.9, 0.1, 0.7, 0.3])
    churned = np.array([1, 0, 1, 0])

    table = calibration_table(churned, probability, n_groups=2)

    assert table["predicted"].tolist() == pytest.approx([0.2, 0.8])
    assert table["actual"].tolist() == [0, 1]
    assert table["customers"].tolist() == [2, 2]


def test_share_of_churners_found():
    churned = np.array([0, 1, 0, 1, 0, 0, 0, 0, 0, 0])
    probability = np.array([0.8, 0.9, 0.1, 0.5, 0, 0, 0, 0, 0, 0])
    assert share_of_churners_found(churned, probability, 0.1) == 0.5
    assert share_of_churners_found(churned, probability, 0.2) == 0.5
    assert share_of_churners_found(churned, probability, 0.3) == 1


def test_segment_table_keeps_groups_apart():
    data = pd.DataFrame({"plan": ["A", "A", "B", "B"]}, index=[7, 3, 9, 1])

    table = segment_table(
        data,
        ["plan"],
        churned=np.array([1, 1, 1, 0]),
        probability=np.array([0.8, 0.6, 0.4, 0.2]),
        contacted=np.array([True, False, False, True]),
    ).set_index("value")

    assert table.loc["A", ["customers", "churners"]].tolist() == [2, 2]
    assert table["churn_rate"].tolist() == [1, 0.5]
    assert table["predicted_rate"].tolist() == pytest.approx([0.7, 0.3])
    assert table["churners_contacted"].tolist() == [0.5, 0]


def test_out_of_fold_predictions_never_come_from_a_model_that_saw_the_customer(train):
    """A full-depth tree is always sure about customers that it has seen."""
    random_target = pd.Series(np.random.default_rng(1).integers(0, 2, len(train)))
    model = build_model("Decision Tree", seed=1)
    folds = StratifiedKFold(5, shuffle=True, random_state=1)

    seen = model.fit(train, random_target).predict_proba(train)[:, 1]
    unseen = out_of_fold_probabilities(model, train, random_target, folds)

    assert ((seen >= 0.5) == random_target).mean() == 1
    assert ((unseen >= 0.5) == random_target).mean() < 0.75


def test_tuned_model_uses_the_saved_settings():
    model = build_tuned_model(LOGISTIC_REGRESSION, seed=1)
    assert model.named_steps["classifier"].solver == "saga"


def test_model_without_tuned_settings_is_rejected():
    with pytest.raises(ValueError, match="No tuned settings for model: XGBoost"):
        build_tuned_model("XGBoost", seed=1)
