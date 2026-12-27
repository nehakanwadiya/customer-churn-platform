"""Tests for cleaning, splitting and preprocessing, including leakage checks."""

import pandas as pd
import pytest

from src.data.splitting import stratified_split
from src.data.telco_cleaning import clean_telco
from src.features.telco_preprocessor import build_preprocessor


def test_cleaning_fills_total_charges_only_for_unbilled_customers(raw):
    raw.loc[0, "TotalCharges"] = " "  # This customer has tenure 12
    cleaned = clean_telco(raw)
    assert pd.isna(cleaned.loc[0, "TotalCharges"])
    assert cleaned.loc[1, "TotalCharges"] == 0


def test_cleaning_simplifies_labels(raw):
    raw.loc[0, ["SeniorCitizen", "Churn"]] = ["1", "Yes"]
    raw.loc[0, ["MultipleLines", "TechSupport"]] = [
        "No phone service",
        "No internet service",
    ]

    cleaned = clean_telco(raw)

    assert cleaned["SeniorCitizen"].tolist() == ["Yes", "No"]
    assert cleaned["Churn"].tolist() == [1, 0]
    assert cleaned["MultipleLines"].tolist() == ["No", "No"]
    assert cleaned["TechSupport"].tolist() == ["No", "No"]
    assert cleaned["OnlineBackup"].tolist() == ["Yes", "Yes"]


def test_one_customer_without_target_is_cleaned_like_the_full_data(raw):
    """Prediction requests have no Churn column and may hold a single customer."""
    alone = clean_telco(raw.iloc[[1]].drop(columns="Churn"))
    together = clean_telco(raw).iloc[[1]].drop(columns="Churn")
    pd.testing.assert_frame_equal(alone, together, check_dtype=False)


@pytest.fixture
def population() -> pd.DataFrame:
    return pd.DataFrame({"id": range(1000), "churned": [1, 0, 0, 0] * 250})


def split(data: pd.DataFrame, seed: int = 42) -> dict[str, pd.DataFrame]:
    return stratified_split(
        data, "churned", validation_size=0.2, test_size=0.2, seed=seed
    )


def test_splits_do_not_overlap_and_cover_everyone(population):
    splits = split(population)
    ids = pd.concat([part["id"] for part in splits.values()])
    assert ids.is_unique
    assert set(ids) == set(population["id"])


def test_splits_have_the_requested_size_and_churn_rate(population):
    splits = split(population)
    assert {name: len(part) for name, part in splits.items()} == {
        "train": 600,
        "validation": 200,
        "test": 200,
    }
    assert all(part["churned"].mean() == 0.25 for part in splits.values())


def test_splits_depend_only_on_the_seed(population):
    first = split(population)["test"]["id"].tolist()
    assert split(population)["test"]["id"].tolist() == first
    assert split(population, seed=1)["test"]["id"].tolist() != first


def test_preprocessor_scales_with_training_statistics_only(raw):
    train = clean_telco(raw)
    train["MonthlyCharges"] = [20.0, 40.0]  # Mean 30, standard deviation 10
    new_data = train.assign(MonthlyCharges=100.0)

    preprocessor = build_preprocessor(for_linear_model=True).fit(train)

    assert preprocessor.transform(new_data)["MonthlyCharges"].tolist() == [7, 7]


def test_linear_preprocessor_uses_log_tenure_without_total_charges(raw):
    raw["tenure"] = ["0", "2"]
    train = clean_telco(raw)

    preprocessor = build_preprocessor(for_linear_model=True).fit(train)

    # log(0 + 1) and log(2 + 1) are scaled to -1 and 1, so log(8 + 1) becomes 3
    encoded = preprocessor.transform(train.assign(tenure=8))
    assert encoded["tenure"].tolist() == pytest.approx([3, 3])
    assert "TotalCharges" not in encoded


def test_tree_preprocessor_output(raw):
    train = clean_telco(raw)
    encoded = build_preprocessor(for_linear_model=False).fit_transform(train)

    assert "customerID" not in encoded and "Churn" not in encoded
    assert encoded["tenure"].tolist() == [12, 0]
    assert encoded["TotalCharges"].tolist() == [606, 0]
    assert encoded["Partner_Yes"].tolist() == [1, 1]
    # Present even though no training customer has this contract
    assert encoded["Contract_Two year"].tolist() == [0, 0]


def test_preprocessor_rejects_unknown_categories(raw):
    train = clean_telco(raw)
    preprocessor = build_preprocessor(for_linear_model=True).fit(train)
    with pytest.raises(ValueError, match="unknown categories"):
        preprocessor.transform(train.assign(Contract="Weekly"))
