"""Tests for the exploratory statistics, using data with known answers."""

import pandas as pd
import pytest

from src.data.eda import (
    churn_summary,
    count_iqr_outliers,
    cramers_v,
    rank_categories,
    summarize_numbers,
)
from src.data.telco import convert_telco_types


def test_churn_summary():
    groups = pd.Series(["a", "a", "a", "b"])
    churned = pd.Series([True, False, False, True])

    summary = churn_summary(groups, churned)

    assert summary.loc["a", "customers"] == 3
    assert summary.loc["a", "churn_rate"] == pytest.approx(1 / 3)
    assert summary.loc["a", "share_of_customers"] == 0.75
    assert summary.loc["a", "share_of_churners"] == 0.5
    assert summary.loc["b", "churn_rate"] == 1


@pytest.mark.parametrize(
    ("second", "expected"),
    [
        (["x", "x", "y", "y"], 1),  # The first column determines the second
        (["x", "y", "x", "y"], 0),  # Unrelated
        (["x", "x", "x", "x"], 0),  # Constant
    ],
)
def test_cramers_v(second, expected):
    first = pd.Series(["a", "a", "b", "b"])
    strength, _ = cramers_v(first, pd.Series(second))
    assert strength == pytest.approx(expected)


def test_rank_categories_puts_the_strongest_first():
    data = pd.DataFrame({"weak": list("abab"), "strong": list("aabb")})
    churned = pd.Series([True, True, False, False])
    ranking = rank_categories(data, ["weak", "strong"], churned)
    assert list(ranking.index) == ["strong", "weak"]


def test_count_iqr_outliers():
    assert count_iqr_outliers(pd.Series([1, 2, 3, 4, 5])) == 0
    assert count_iqr_outliers(pd.Series([1, 2, 3, 4, 100])) == 1


def test_summarize_numbers_ignores_missing_values():
    data = pd.DataFrame({"tenure": [1, 2, 10, 20, None]})
    churned = pd.Series([True, True, False, False, True])

    row = summarize_numbers(data, ["tenure"], churned).loc["tenure"]

    assert row["missing"] == 1
    assert row["median_churned"] == 1.5
    assert row["median_stayed"] == 15
    assert row["auc"] == 0  # Every churner has a lower value than everyone who stayed


def test_convert_telco_types():
    raw = pd.DataFrame(
        {
            "tenure": ["0", "5"],
            "MonthlyCharges": ["20", "30.5"],
            "TotalCharges": [" ", "152.5"],
        }
    )

    data = convert_telco_types(raw)

    assert data["tenure"].tolist() == [0, 5]
    assert data["MonthlyCharges"].tolist() == [20, 30.5]
    assert pd.isna(data["TotalCharges"][0])
    assert data["TotalCharges"][1] == 152.5
    assert raw["TotalCharges"][0] == " "  # The input is left unchanged


def test_convert_telco_types_rejects_text():
    raw = pd.DataFrame(
        {"tenure": ["abc"], "MonthlyCharges": ["1"], "TotalCharges": ["1"]}
    )
    with pytest.raises(ValueError):
        convert_telco_types(raw)
