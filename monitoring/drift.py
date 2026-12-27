"""Find out whether new customers differ from the training data. For both datasets.

The population stability index (PSI) compares how customers spread over the values of
a feature, now and in training. 0 means no difference. The usual limits are 0.1 for a
noticeable and 0.2 for a large change.
"""

from typing import Any

import numpy as np
import pandas as pd

NOTICEABLE = 0.1
LARGE = 0.2
# With fewer customers, chance alone can push the index above the limit
MIN_CUSTOMERS = 300
MISSING = "missing"  # The group of customers without a value

# For each feature, the share of training customers per value or range of values
Reference = dict[str, dict[str, Any]]


def build_reference(
    data: pd.DataFrame,
    fixed_edges: dict[str, list[float]] | None = None,
    n_ranges: int = 10,
) -> Reference:
    """Summarize the training data, without keeping any single customer.

    ``fixed_edges`` gives the limits between the ranges for some of the features. The
    others get ranges with about the same number of training customers.
    """
    reference = {}
    for column in data:
        values = data[column]
        edges = (fixed_edges or {}).get(column)
        if edges is None and pd.api.types.is_numeric_dtype(values):
            # Very common values give the same limit twice, which is merged
            inner = np.linspace(0, 1, n_ranges + 1)[1:-1]
            edges = np.unique(values.quantile(inner)).tolist()
        counts = _count(values, edges)
        reference[column] = {
            "edges": edges,
            "counts": {str(value): int(count) for value, count in counts.items()},
        }
    return reference


def measure_drift(reference: Reference, data: pd.DataFrame) -> pd.Series:
    """Return the PSI of every feature in the reference, the largest first."""
    missing = sorted(set(reference) - set(data.columns))
    if missing:
        raise ValueError(f"Columns are missing: {missing}")
    index = {}
    for column, profile in reference.items():
        before = pd.Series(profile["counts"])
        now = _count(data[column], profile["edges"])
        now.index = now.index.astype(str)
        # Values that are new or gone count as 0 customers on the other side
        before, now = before.align(now, fill_value=0)
        index[column] = _stability_index(before.to_numpy(), now.to_numpy())
    return pd.Series(index, dtype=float).sort_values(ascending=False)


def largest_shift(
    profile: dict[str, Any], values: pd.Series
) -> tuple[str, float, float]:
    """Return the value whose share changed the most, with its share before and now."""
    before = pd.Series(profile["counts"], dtype=float)
    now = _count(values, profile["edges"]).astype(float)
    now.index = now.index.astype(str)
    before, now = before.align(now, fill_value=0)
    before, now = before / before.sum(), now / now.sum()
    group = (now - before).abs().idxmax()
    return _name(group, profile["edges"]), float(before[group]), float(now[group])


def describe_drift(index: float) -> str:
    """Name the size of a change."""
    if index >= LARGE:
        return "Large"
    return "Noticeable" if index >= NOTICEABLE else "Small"


def _count(values: pd.Series, edges: list[float] | None) -> pd.Series:
    if edges is None:
        return values.value_counts()
    known = values.dropna()
    ranges = np.searchsorted(edges, known.to_numpy(), side="left")
    counts = pd.Series(ranges).value_counts()
    counts = counts.reindex(range(len(edges) + 1), fill_value=0)
    if len(known) < len(values):
        counts[MISSING] = len(values) - len(known)
    return counts


def _name(group: str, edges: list[float] | None) -> str:
    """Write a range of numbers as text, and leave other values as they are."""
    if edges is None or group == MISSING:
        return group
    position = int(group)
    if position == 0:
        return f"up to {edges[0]:,.4g}"
    if position == len(edges):
        return f"above {edges[-1]:,.4g}"
    return f"above {edges[position - 1]:,.4g} up to {edges[position]:,.4g}"


def _stability_index(before: np.ndarray, now: np.ndarray) -> float:
    # Adding half a customer everywhere avoids dividing by zero
    before = (before + 0.5) / (before + 0.5).sum()
    now = (now + 0.5) / (now + 0.5).sum()
    return float(((now - before) * np.log(now / before)).sum())
