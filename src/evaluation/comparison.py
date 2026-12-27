"""Compare two models that were scored on the same cross-validation folds."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PairedGain:
    """How much a change improved the score, fold by fold."""

    mean: float
    standard_error: float
    share_improved: float


def paired_gain(
    reference: np.ndarray, changed: np.ndarray, n_splits: int
) -> PairedGain:
    """Summarize the gain of ``changed`` over ``reference``.

    Both arrays hold one score per fold, in the same order. The folds share most of
    their training data, so the usual standard error would be far too small. This
    uses the Nadeau-Bengio correction for repeated ``n_splits``-fold validation.
    """
    if len(reference) != len(changed):
        raise ValueError("Both models must be scored on the same folds")
    gains = np.asarray(changed) - np.asarray(reference)
    test_to_train = 1 / (n_splits - 1)
    variance = gains.var(ddof=1) * (1 / len(gains) + test_to_train)
    return PairedGain(
        mean=float(gains.mean()),
        standard_error=math.sqrt(variance),
        share_improved=float((gains > 0).mean()),
    )
