"""Cross-validate churn models, shared by both datasets."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import (
    BaseCrossValidator,
    cross_val_predict,
    cross_validate,
)

# Folds trained at the same time. With five folds, none has to wait for another.
PARALLEL_FOLDS = 5
SCORING = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "recall": "recall",
    "brier": "neg_brier_score",
}


def score_folds(
    model: BaseEstimator,
    data: pd.DataFrame,
    target: pd.Series,
    folds: BaseCrossValidator,
) -> pd.DataFrame:
    """Return one row per fold, with scores on new data and on training data.

    New data is in the columns ``test_*`` and training data in ``train_*``. Brier is
    an error, so scikit-learn returns it as a negative number.
    """
    scores = cross_validate(
        model,
        data,
        target,
        cv=folds,
        scoring=SCORING,
        return_train_score=True,
        n_jobs=PARALLEL_FOLDS,
        error_score="raise",
    )
    return pd.DataFrame(scores)


def out_of_fold_probabilities(
    model: BaseEstimator,
    data: pd.DataFrame,
    target: pd.Series,
    folds: BaseCrossValidator,
    fit_options: dict[str, Any] | None = None,
) -> np.ndarray:
    """Return each customer's churn probability from a model that never saw them."""
    probabilities = cross_val_predict(
        model,
        data,
        target,
        cv=folds,
        method="predict_proba",
        params=fit_options,
        n_jobs=PARALLEL_FOLDS,
    )
    return probabilities[:, 1]
