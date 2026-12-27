"""Tests for the customer that visitors describe on the start page."""

import pytest

from dashboard.example import CONTRACTS, EXTRAS, INTERNET, PRESETS, make_customer
from dashboard.example import monthly_bill as bill_of
from src.data.telco import CATEGORIES, EXPECTED_COLUMNS, TARGET_COLUMN, check_customers


def test_choices_match_the_dataset():
    assert tuple(CONTRACTS) == CATEGORIES["Contract"]
    assert set(INTERNET) == set(CATEGORIES["InternetService"])
    assert set(EXTRAS.values()) <= set(CATEGORIES)


@pytest.mark.parametrize("name", PRESETS)
@pytest.mark.parametrize("internet", INTERNET)
@pytest.mark.parametrize("months", [0, 72])
def test_every_description_is_a_valid_customer(name, internet, months):
    example = PRESETS[name]._replace(internet=internet, months=months)
    customer = make_customer(example)
    assert set(customer) == EXPECTED_COLUMNS - {TARGET_COLUMN}
    assert all(check.passed for check in check_customers(customer))


def test_bill_follows_the_services():
    example = PRESETS["Just joined"]._replace(internet="DSL", extras=())
    assert bill_of(example) == 45
    assert bill_of(example._replace(extras=("Tech support", "Streaming TV"))) == 60
    # Extras need internet
    assert bill_of(example._replace(internet="No", extras=("Streaming TV",))) == 20
