"""Cleaning rules for the Telco dataset.

Each rule looks at one customer at a time and learns nothing from the rest of the
data. That makes it safe to clean before splitting, and it means the API can clean
a single customer in exactly the same way.
"""

import pandas as pd

from src.data.telco import (
    CATEGORIES,
    INTERNET_ADD_ONS,
    TARGET_COLUMN,
    YES_NO,
    convert_telco_types,
)

# "No internet service" and "No phone service" only repeat what InternetService and
# PhoneService already say, so they become a plain "No".
SERVICE_COLUMNS = ("MultipleLines", *INTERNET_ADD_ONS)
REPEATED_LABELS = {"No phone service": "No", "No internet service": "No"}

# The categorical features and their possible values after cleaning.
CLEAN_CATEGORIES = {
    column: YES_NO if column in (*SERVICE_COLUMNS, "SeniorCitizen") else values
    for column, values in CATEGORIES.items()
    if column != TARGET_COLUMN
}


def clean_telco(raw: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of raw Telco data, with or without the target."""
    data = convert_telco_types(raw)

    never_billed = data["tenure"].eq(0) & data["TotalCharges"].isna()
    data.loc[never_billed, "TotalCharges"] = 0.0

    data["SeniorCitizen"] = data["SeniorCitizen"].map({"0": "No", "1": "Yes"})
    for column in SERVICE_COLUMNS:
        data[column] = data[column].replace(REPEATED_LABELS)

    if TARGET_COLUMN in data:
        data[TARGET_COLUMN] = data[TARGET_COLUMN].eq("Yes").astype(int)
    return data
