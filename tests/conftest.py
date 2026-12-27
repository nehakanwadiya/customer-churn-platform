"""Made-up Telco customers shared by the tests, so that no dataset is needed."""

import pandas as pd
import pytest

from src.data.telco_cleaning import clean_telco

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


@pytest.fixture
def raw_customers(raw) -> pd.DataFrame:
    """80 customers. The newer half has a monthly contract and mostly churned."""
    data = pd.concat([raw] * 40, ignore_index=True)
    data["tenure"] = [str(month) for month in range(1, 81)]
    data["TotalCharges"] = "100"
    is_new = data.index < 40
    data.loc[is_new, "Contract"] = "Month-to-month"
    data.loc[is_new & (data.index % 8 != 0), "Churn"] = "Yes"
    data["customerID"] = [f"{number:04}-TESTS" for number in data.index]
    return data


@pytest.fixture
def train(raw_customers) -> pd.DataFrame:
    """The same 80 customers after cleaning."""
    return clean_telco(raw_customers)
