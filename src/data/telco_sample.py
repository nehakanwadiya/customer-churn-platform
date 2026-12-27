"""Made-up Telco customers, to show the dashboard without the dataset.

The values are drawn at random, from roughly the same shares and prices as in the
dataset. No row is a copy of a real one.
"""

import numpy as np
import pandas as pd

from src.data.telco import ID_COLUMN

SERVICES = {  # Share of internet customers who have it, and the price per month
    "OnlineSecurity": (0.36, 5),
    "OnlineBackup": (0.44, 5),
    "DeviceProtection": (0.44, 5),
    "TechSupport": (0.37, 5),
    "StreamingTV": (0.49, 10),
    "StreamingMovies": (0.49, 10),
}
PHONE_PRICE = 20
SECOND_LINE_PRICE = 5
INTERNET_PRICES = {"DSL": 25, "Fiber optic": 50, "No": 0}
# Shortest and longest usual time as a customer, in months
TENURE = {"Month-to-month": (0, 45), "One year": (10, 72), "Two year": (24, 72)}


def make_sample_customers(count: int = 500, seed: int = 42) -> pd.DataFrame:
    """Return customers in the format of the raw CSV file, without an outcome."""
    random = np.random.default_rng(seed)

    def yes(share: float) -> np.ndarray:
        return random.random(count) < share

    def answer(is_yes: np.ndarray) -> np.ndarray:
        return np.where(is_yes, "Yes", "No")

    contract = random.choice(list(TENURE), count, p=[0.55, 0.21, 0.24])
    shortest, longest = np.array([TENURE[name] for name in contract]).T
    tenure = shortest + (longest - shortest) * random.beta(0.9, 1.3, count)
    tenure = tenure.astype(int)
    internet = random.choice(list(INTERNET_PRICES), count, p=[0.34, 0.44, 0.22])
    online = internet != "No"
    phone = yes(0.72) | (internet != "DSL")  # Everyone has at least one service
    several_lines = phone & yes(0.45)

    price = PHONE_PRICE * phone + SECOND_LINE_PRICE * several_lines
    price = price + np.array([INTERNET_PRICES[name] for name in internet])
    services = {}
    for name, (share, cost) in SERVICES.items():
        booked = online & yes(share)
        price = price + cost * booked
        services[name] = np.where(online, answer(booked), "No internet service")
    price = np.round(price + random.uniform(-1, 1, count), 2)
    total = np.round(price * tenure * random.uniform(0.97, 1.03, count), 2)
    partner = yes(0.48)

    return pd.DataFrame(
        {
            ID_COLUMN: [f"DEMO-{number:04}" for number in range(1, count + 1)],
            "gender": np.where(yes(0.5), "Female", "Male"),
            "SeniorCitizen": np.where(yes(0.16), "1", "0"),
            "Partner": answer(partner),
            "Dependents": answer(yes(0.5) & partner | yes(0.08)),
            "tenure": tenure.astype(str),
            "PhoneService": answer(phone),
            "MultipleLines": np.where(phone, answer(several_lines), "No phone service"),
            "InternetService": internet,
            **services,
            "Contract": contract,
            "PaperlessBilling": answer(yes(0.59)),
            "PaymentMethod": random.choice(
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
                count,
                p=[0.34, 0.23, 0.22, 0.21],
            ),
            "MonthlyCharges": price.astype(str),
            # New customers have not been billed yet. The dataset leaves this empty
            "TotalCharges": np.where(tenure > 0, total.astype(str), " "),
        }
    )
