"""Made-up customers shared by the tests, so that no dataset is needed."""

import copy

import pandas as pd
import pytest

from kkbox_data import write_kkbox_csv_files
from src.data.kkbox import TABLES, connect, import_table, kkbox_files
from src.data.telco_cleaning import clean_telco
from src.utils.config import load_config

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


@pytest.fixture(scope="session")
def imported_kkbox(tmp_path_factory):
    """A folder with all KKBox tables. Shared, so no test may change its files."""
    folder = tmp_path_factory.mktemp("kkbox")
    write_kkbox_csv_files(folder)
    config = copy.deepcopy(load_config())
    kkbox = config["datasets"]["kkbox"]
    kkbox |= {"raw_dir": str(folder), "processed_dir": str(folder)}
    kkbox["memory_limit"] = "500MB"
    files = kkbox_files(config)
    with connect(files, "500MB") as connection:
        for table in TABLES:
            import_table(connection, files, table)
    return config


@pytest.fixture
def kkbox_config(imported_kkbox, tmp_path):
    """The config for the made-up KKBox tables, with empty report folders."""
    config = copy.deepcopy(imported_kkbox)
    (tmp_path / "figures").mkdir()
    config["paths"] |= {"reports": str(tmp_path), "figures": str(tmp_path / "figures")}
    return config
