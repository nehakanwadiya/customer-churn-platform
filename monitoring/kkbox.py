"""What to monitor for the KKBox model."""

import numpy as np
import pandas as pd

from monitoring.drift import Reference, build_reference
from src.features.kkbox_features import CATEGORICAL_FEATURES, FEATURES

RISK_COLUMN = "Predicted risk"
# About 4% of the users churn, so 1 percentage point is already a large mistake
CHURN_RATE_TOLERANCE = 0.01
# Most risks are close to 0, so the ranges are narrower there
RISK_EDGES = [0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 0.75]


def monitored_columns(users: pd.DataFrame, risks: np.ndarray) -> pd.DataFrame:
    """Return the features together with the predicted risk."""
    data = users[list(FEATURES)].assign(**{RISK_COLUMN: np.asarray(risks)})
    # Codes have no order, so each one is counted by itself
    return data.astype({name: "Int16" for name in CATEGORICAL_FEATURES}).astype(
        {name: "str" for name in CATEGORICAL_FEATURES}
    )


def build_kkbox_reference(users: pd.DataFrame, risks: np.ndarray) -> Reference:
    """Summarize the training users, to compare later users with them."""
    columns = monitored_columns(users, risks)
    return build_reference(columns, fixed_edges={RISK_COLUMN: RISK_EDGES})
