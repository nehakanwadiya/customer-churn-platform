"""Made-up Telco customers shared by the tests, so that no dataset is needed."""

import pandas as pd
import pytest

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
