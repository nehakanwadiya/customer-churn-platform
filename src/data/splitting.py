"""Split data into training, validation and test sets."""

import pandas as pd
from sklearn.model_selection import train_test_split


def stratified_split(
    data: pd.DataFrame,
    target: str,
    validation_size: float,
    test_size: float,
    seed: int,
) -> dict[str, pd.DataFrame]:
    """Split at random, keeping the same share of churners in every set.

    Sizes are fractions of the whole dataset. Use this only for data without dates:
    a random split of dated records would let a model learn from the future.
    """
    remaining, test = train_test_split(
        data, test_size=test_size, stratify=data[target], random_state=seed
    )
    train, validation = train_test_split(
        remaining,
        test_size=validation_size / (1 - test_size),
        stratify=remaining[target],
        random_state=seed,
    )
    return {"train": train, "validation": validation, "test": test}
