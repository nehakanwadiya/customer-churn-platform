"""Turn cleaned Telco data into the numeric table that models need."""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.telco import NUMERIC_COLUMNS
from src.data.telco_cleaning import CLEAN_CATEGORIES


def build_preprocessor(scale_numbers: bool) -> ColumnTransformer:
    """Return a new, unfitted preprocessor.

    Put it in a Pipeline with the model, so that it is only ever fitted on training
    data. Scale the numbers for linear models. Tree-based models do not need it.

    Columns that are not listed here, such as the customer ID and the target, are
    dropped. A category outside the schema raises an error.
    """
    encoder = OneHotEncoder(
        # Fixed lists keep the output columns the same for every training set.
        # Sorting puts "No" first, so Yes/No columns are encoded as "<name>_Yes".
        categories=[sorted(values) for values in CLEAN_CATEGORIES.values()],
        drop="if_binary",
        sparse_output=False,
    )
    return ColumnTransformer(
        [
            (
                "numbers",
                StandardScaler() if scale_numbers else "passthrough",
                list(NUMERIC_COLUMNS),
            ),
            ("categories", encoder, list(CLEAN_CATEGORIES)),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
