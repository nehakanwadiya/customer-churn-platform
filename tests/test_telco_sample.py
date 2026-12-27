"""Tests for the made-up Telco customers."""

import pandas as pd

from src.data.telco import CATEGORIES, EXPECTED_COLUMNS, TARGET_COLUMN
from src.data.telco_cleaning import clean_telco
from src.data.telco_sample import make_sample_customers


def test_sample_has_the_format_of_the_dataset():
    sample = make_sample_customers()
    assert set(sample) == EXPECTED_COLUMNS - {TARGET_COLUMN}
    assert sample["customerID"].is_unique
    for column in set(CATEGORIES) & set(sample):
        # Every value occurs, and no unknown one
        assert set(sample[column]) == set(CATEGORIES[column]), column


def test_sample_makes_sense():
    sample = make_sample_customers()
    clean = clean_telco(sample)
    assert clean["MonthlyCharges"].between(18, 120).all()
    assert clean["tenure"].between(0, 72).all()
    offline = sample["InternetService"] == "No"
    assert (sample.loc[offline, "TechSupport"] == "No internet service").all()
    assert (sample.loc[offline, "PhoneService"] == "Yes").all()
    no_phone = sample["PhoneService"] == "No"
    assert (sample.loc[no_phone, "MultipleLines"] == "No phone service").all()


def test_sample_is_always_the_same():
    pd.testing.assert_frame_equal(make_sample_customers(), make_sample_customers())
