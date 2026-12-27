"""What to monitor for the Telco model."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from monitoring.drift import Reference, build_reference
from src.data.telco import NUMERIC_COLUMNS
from src.data.telco_cleaning import CLEAN_CATEGORIES
from src.utils.config import resolve_path

RISK_COLUMN = "Predicted risk"
# A model can give many customers almost the same risk. Ranges that depend on the
# training customers would then split them by differences that mean nothing.
RISK_EDGES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def monitored_columns(customers: pd.DataFrame, risks: np.ndarray) -> pd.DataFrame:
    """Return the features of cleaned customers together with their predicted risk."""
    features = customers[[*NUMERIC_COLUMNS, *CLEAN_CATEGORIES]]
    return features.assign(**{RISK_COLUMN: np.asarray(risks)})


def build_telco_reference(customers: pd.DataFrame, risks: np.ndarray) -> Reference:
    """Summarize the training customers, to compare later customers with them."""
    columns = monitored_columns(customers, risks)
    return build_reference(columns, fixed_edges={RISK_COLUMN: RISK_EDGES})


def telco_log_path(config: dict[str, Any]) -> Path:
    """Return the database with the predictions of the Telco model."""
    return resolve_path(config["monitoring"]["telco_database"])
