"""Turn cleaned Telco data into the numeric table that models need.

The choices for the numeric columns come from reports/telco_feature_engineering.md.
"""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.data.telco_cleaning import CLEAN_CATEGORIES


def build_preprocessor(for_linear_model: bool) -> ColumnTransformer:
    """Return a new, unfitted preprocessor.

    Put it in a Pipeline with the model, so that it is only ever fitted on training
    data. Linear models get the log of tenure, because churn falls quickly in the
    first months and slowly later. They do not get TotalCharges, which is almost
    tenure times MonthlyCharges. Tree-based models need neither change.

    Columns that are not listed here, such as the customer ID and the target, are
    dropped. A category outside the schema raises an error.
    """
    if for_linear_model:
        log = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
        tenure = make_pipeline(log, StandardScaler())
        monthly_charges, total_charges = StandardScaler(), "drop"
    else:
        tenure = monthly_charges = total_charges = "passthrough"

    encoder = OneHotEncoder(
        # Fixed lists keep the output columns the same for every training set.
        # Sorting puts "No" first, so Yes/No columns are encoded as "<name>_Yes".
        categories=[sorted(values) for values in CLEAN_CATEGORIES.values()],
        drop="if_binary",
        sparse_output=False,
    )
    return ColumnTransformer(
        [
            ("tenure", tenure, ["tenure"]),
            ("monthly_charges", monthly_charges, ["MonthlyCharges"]),
            ("total_charges", total_charges, ["TotalCharges"]),
            ("categories", encoder, list(CLEAN_CATEGORIES)),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
