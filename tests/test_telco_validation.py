"""Tests for Telco validation. They use made-up rows, so no dataset is needed."""

import pandas as pd
import pytest

from src.data.telco import load_raw_telco, validate_telco

CUSTOMER = {
    "customerID": "0001-AAAAA",
    "gender": "Female",
    "SeniorCitizen": "0",
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": "12",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "One year",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Mailed check",
    "MonthlyCharges": "50.5",
    "TotalCharges": "606",
    "Churn": "No",
}


@pytest.fixture
def raw() -> pd.DataFrame:
    """Two valid customers. The second is new and has not been billed yet."""
    new_customer = CUSTOMER | {
        "customerID": "0002-BBBBB",
        "tenure": "0",
        "TotalCharges": " ",
    }
    return pd.DataFrame([CUSTOMER, new_customer])


def failed_checks(raw: pd.DataFrame, expected_rows: int = 2) -> list[str]:
    return [r.name for r in validate_telco(raw, expected_rows) if not r.passed]


def test_valid_data_passes(raw):
    assert failed_checks(raw) == []


@pytest.mark.parametrize(
    ("column", "bad_value", "expected_failure"),
    [
        ("customerID", "0002-BBBBB", "Customer IDs"),  # Same ID as the second row
        ("customerID", "12-abc", "Customer IDs"),
        ("Contract", "Weekly", "Category values"),
        ("Churn", "", "Category values"),
        ("MonthlyCharges", "abc", "Numeric values"),
        ("MonthlyCharges", "", "Numeric values"),
        ("MonthlyCharges", "-5", "Numeric values"),
        ("TotalCharges", " ", "Blank TotalCharges"),  # This customer has tenure 12
        ("TechSupport", "No internet service", "Service consistency"),
        ("PhoneService", "No", "Service consistency"),
    ],
)
def test_bad_value_fails_only_its_own_check(raw, column, bad_value, expected_failure):
    raw.loc[0, column] = bad_value
    assert failed_checks(raw) == [expected_failure]


def test_wrong_row_count_fails(raw):
    assert failed_checks(raw, expected_rows=3) == ["Row count"]


def test_missing_column_stops_the_other_checks(raw):
    results = validate_telco(raw.drop(columns="Churn"), expected_rows=2)
    assert [(r.name, r.passed) for r in results] == [("Columns", False)]


def test_loading_keeps_raw_text(raw, tmp_path):
    path = tmp_path / "telco.csv"
    raw.to_csv(path, index=False)
    pd.testing.assert_frame_equal(load_raw_telco(path), raw, check_dtype=False)


def test_loading_a_missing_file_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="Telco dataset not found"):
        load_raw_telco(tmp_path / "missing.csv")
