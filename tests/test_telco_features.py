"""Tests for the candidate features and for comparing cross-validation scores."""

import numpy as np
import pandas as pd
import pytest

from src.data.telco_cleaning import clean_telco
from src.evaluation.comparison import paired_gain
from src.features import telco_candidates as candidates


@pytest.fixture
def customers(raw) -> pd.DataFrame:
    """A one-year DSL customer with tenure 12, and a new monthly fiber customer."""
    raw.loc[1, ["Contract", "InternetService"]] = ["Month-to-month", "Fiber optic"]
    raw.loc[1, "PaymentMethod"] = "Credit card (automatic)"
    return clean_telco(raw)


@pytest.mark.parametrize(
    ("build", "expected"),
    [
        (candidates.new_customer, {"NewCustomer": [0, 1]}),
        (candidates.contract_months, {"ContractMonths": [12, 1]}),
        (candidates.contract_and_tenure, {"MonthlyContractTenure": [0, 0]}),
        (candidates.monthly_fiber, {"MonthlyContractFiber": [0, 1]}),
        (
            candidates.internet_and_charge,
            {"FiberCharge": [0, 50.5], "DslCharge": [50.5, 0]},
        ),
        (candidates.add_on_count, {"AddOnCount": [1, 1]}),
        # Phone, internet and online backup: 50.5 / 3
        (candidates.charge_per_service, {"ChargePerService": [50.5 / 3] * 2}),
        # 606 over 12 months is exactly 50.5; the new customer was never billed
        (candidates.charge_change, {"ChargeChange": [0, 0]}),
        (candidates.automatic_payment, {"AutomaticPayment": [0, 1]}),
    ],
)
def test_candidate_values(customers, build, expected):
    pd.testing.assert_frame_equal(
        build(customers), pd.DataFrame(expected), check_dtype=False
    )


def test_contract_and_tenure_uses_log_tenure_on_monthly_contracts(customers):
    customers["Contract"] = "Month-to-month"
    values = candidates.contract_and_tenure(customers)["MonthlyContractTenure"]
    assert values.tolist() == pytest.approx([np.log(13), 0])


def test_charge_change_is_positive_after_a_price_rise(customers):
    customers.loc[0, "MonthlyCharges"] = 60.5
    assert candidates.charge_change(customers)["ChargeChange"][0] == pytest.approx(10)


@pytest.mark.parametrize(
    "candidate", candidates.CANDIDATES, ids=lambda candidate: candidate.name
)
def test_candidates_use_only_the_customer_and_never_the_target(customers, candidate):
    """The value must not depend on other customers or on the churn outcome."""
    together = candidate.build(customers)
    alone = candidate.build(customers.iloc[[1]].drop(columns="Churn"))
    pd.testing.assert_frame_equal(together.iloc[[1]], alone, check_dtype=False)
    assert together.notna().all(axis=None)


def test_paired_gain():
    gain = paired_gain(np.array([0.5, 0.6, 0.7]), np.array([0.6, 0.7, 0.7]), n_splits=5)
    assert gain.mean == pytest.approx(0.2 / 3)
    assert gain.share_improved == pytest.approx(2 / 3)
    # Variance of the gains (1/300), times 1/3 folds plus the 1/4 correction
    assert gain.standard_error == pytest.approx((1 / 300 * (1 / 3 + 1 / 4)) ** 0.5)


def test_paired_gain_needs_the_same_folds():
    with pytest.raises(ValueError, match="same folds"):
        paired_gain(np.array([0.5]), np.array([0.5, 0.6]), n_splits=5)
