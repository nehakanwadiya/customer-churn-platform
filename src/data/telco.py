"""Schema, loading and validation of the IBM Telco Customer Churn dataset."""

import math
from pathlib import Path
from typing import IO

import pandas as pd

from src.data.validation import CheckResult

ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"
NUMERIC_COLUMNS = ("tenure", "MonthlyCharges", "TotalCharges")

YES_NO = ("Yes", "No")
INTERNET_ADD_ONS = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)

# Every value that each categorical column may contain, including the target.
CATEGORIES = {
    "gender": ("Female", "Male"),
    "SeniorCitizen": ("0", "1"),
    "Partner": YES_NO,
    "Dependents": YES_NO,
    "PhoneService": YES_NO,
    "MultipleLines": (*YES_NO, "No phone service"),
    "InternetService": ("DSL", "Fiber optic", "No"),
    **{column: (*YES_NO, "No internet service") for column in INTERNET_ADD_ONS},
    "Contract": ("Month-to-month", "One year", "Two year"),
    "PaperlessBilling": YES_NO,
    "PaymentMethod": (
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ),
    TARGET_COLUMN: YES_NO,
}

EXPECTED_COLUMNS = {ID_COLUMN, *NUMERIC_COLUMNS, *CATEGORIES}


def load_raw_telco(path: Path) -> pd.DataFrame:
    """Load the raw CSV file."""
    if not path.is_file():
        raise FileNotFoundError(f"Telco dataset not found: {path}")
    return read_raw_telco(path)


def read_raw_telco(source: Path | IO[bytes]) -> pd.DataFrame:
    """Read raw customers with every value kept as text.

    Letting pandas guess the types would hide problems before we can check them.
    """
    return pd.read_csv(source, dtype=str, keep_default_na=False)


def load_test_customers(raw_file: Path, test_file: Path) -> pd.DataFrame:
    """Return the raw rows of the test set, which the model did not learn from."""
    raw = load_raw_telco(raw_file)
    test = pd.read_parquet(test_file, columns=[ID_COLUMN])
    return raw[raw[ID_COLUMN].isin(test[ID_COLUMN])].reset_index(drop=True)


def convert_telco_types(raw: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with real numbers. Blank values become NaN.

    Anything else that is not a number raises an error, so run validate_telco first.
    """
    data = raw.copy()
    for column in NUMERIC_COLUMNS:
        text = data[column].str.strip()
        data[column] = pd.to_numeric(text.where(text != ""))
    return data


def validate_telco(raw: pd.DataFrame, expected_rows: int) -> list[CheckResult]:
    """Run every check on the raw text data and return all of the results."""
    columns = _check_columns(raw)
    if not columns.passed:
        return [columns]  # The other checks need the right columns to exist

    return [
        columns,
        _check_row_count(raw, expected_rows),
        _check_customer_ids(raw),
        _check_categories(raw),
        _check_numbers(raw),
        _check_blank_total_charges(raw),
        _check_service_consistency(raw),
    ]


def check_customers(raw: pd.DataFrame) -> list[CheckResult]:
    """Check customers that need a prediction, with the same rules as in training.

    Extra columns, such as a known outcome, do not matter.
    """
    missing = sorted(EXPECTED_COLUMNS - {TARGET_COLUMN} - set(raw.columns))
    if missing:
        return [CheckResult("Columns", False, f"Missing: {missing}")]

    customers = raw.drop(columns=TARGET_COLUMN, errors="ignore")
    return [
        _check_categories(customers),
        _check_numbers(customers),
        _check_blank_total_charges(customers),
        _check_service_consistency(customers),
    ]


def load_valid_telco(path: Path, expected_rows: int) -> pd.DataFrame:
    """Load the raw data and raise an error if any check fails."""
    raw = load_raw_telco(path)
    failed = [r for r in validate_telco(raw, expected_rows) if not r.passed]
    if failed:
        problems = "; ".join(f"{result.name}: {result.detail}" for result in failed)
        raise ValueError(f"Telco dataset is not valid. {problems}")
    return raw


def _check_columns(raw: pd.DataFrame) -> CheckResult:
    missing = sorted(EXPECTED_COLUMNS - set(raw.columns))
    unexpected = sorted(set(raw.columns) - EXPECTED_COLUMNS)
    passed = not missing and not unexpected
    detail = (
        f"All {len(EXPECTED_COLUMNS)} expected columns are present"
        if passed
        else f"Missing: {missing}; unexpected: {unexpected}"
    )
    return CheckResult("Columns", passed, detail)


def _check_row_count(raw: pd.DataFrame, expected_rows: int) -> CheckResult:
    return CheckResult(
        "Row count",
        len(raw) == expected_rows,
        f"{len(raw):,} rows found, {expected_rows:,} expected",
    )


def _check_customer_ids(raw: pd.DataFrame) -> CheckResult:
    ids = raw[ID_COLUMN]
    duplicated = int(ids.duplicated().sum())
    malformed = int((~ids.str.fullmatch(r"\d{4}-[A-Z]{5}")).sum())
    return CheckResult(
        "Customer IDs",
        duplicated == 0 and malformed == 0,
        f"{duplicated} duplicated, {malformed} malformed",
    )


def _check_categories(raw: pd.DataFrame) -> CheckResult:
    invalid = {}
    columns = [column for column in CATEGORIES if column in raw]
    for column in columns:
        allowed = CATEGORIES[column]
        unknown = sorted(set(raw[column]) - set(allowed))
        if unknown:
            invalid[column] = unknown
    detail = (
        f"Unknown values: {invalid}"
        if invalid
        else f"All {len(columns)} columns contain only known values"
    )
    return CheckResult("Category values", not invalid, detail)


def _check_numbers(raw: pd.DataFrame) -> CheckResult:
    """Every number must parse and be zero or more. Blanks have their own check."""
    invalid = {}
    for column in NUMERIC_COLUMNS:
        text = raw[column].str.strip()
        if column == "TotalCharges":
            text = text[text != ""]
        numbers = pd.to_numeric(text, errors="coerce")
        valid = (numbers >= 0) & (numbers < math.inf)  # False if unparseable
        if not valid.all():
            invalid[column] = int((~valid).sum())
    detail = (
        f"Invalid values per column: {invalid}"
        if invalid
        else "All values are valid numbers of zero or more"
    )
    return CheckResult("Numeric values", not invalid, detail)


def _check_blank_total_charges(raw: pd.DataFrame) -> CheckResult:
    """TotalCharges may be blank only for customers who were never billed."""
    blank = raw["TotalCharges"].str.strip() == ""
    never_billed = pd.to_numeric(raw["tenure"], errors="coerce") == 0
    unexplained = int((blank & ~never_billed).sum())
    return CheckResult(
        "Blank TotalCharges",
        unexplained == 0,
        f"{int(blank.sum())} blank, {unexplained} of them with tenure above 0",
    )


def _check_service_consistency(raw: pd.DataFrame) -> CheckResult:
    """Add-on columns must agree with the main phone and internet columns."""
    no_phone = raw["PhoneService"] == "No"
    conflicts = (raw["MultipleLines"] == "No phone service") != no_phone

    no_internet = raw["InternetService"] == "No"
    for column in INTERNET_ADD_ONS:
        conflicts |= (raw[column] == "No internet service") != no_internet

    return CheckResult(
        "Service consistency",
        not conflicts.any(),
        f"{int(conflicts.sum())} customers with contradictory service columns",
    )
