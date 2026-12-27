"""Statistics for exploratory analysis, shared by the Telco and KKBox pipelines.

``churned`` is always a boolean Series on the same index as the data.
"""

import math

import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import roc_auc_score


def churn_summary(
    groups: pd.Series | list[pd.Series], churned: pd.Series
) -> pd.DataFrame:
    """Return the size and churn of each group, and its share of all churners."""
    grouped = churned.groupby(groups, observed=True)
    summary = grouped.agg(customers="size", churn_rate="mean")
    summary["share_of_customers"] = summary["customers"] / len(churned)
    summary["share_of_churners"] = grouped.sum() / churned.sum()
    return summary


def rate_table(
    data: pd.DataFrame, churned: pd.Series, row: str, column: str, min_size: int
) -> pd.DataFrame:
    """Return churn rates by two columns, leaving out groups that are too small."""
    summary = churn_summary([data[row], data[column]], churned)
    return summary["churn_rate"].where(summary["customers"] >= min_size).unstack()


def cramers_v(first: pd.Series, second: pd.Series) -> tuple[float, float]:
    """Measure how strongly two categorical columns are related.

    Returns Cramer's V (0 = unrelated, 1 = one determines the other) and the
    p-value of the chi-squared test it is based on.
    """
    table = pd.crosstab(first, second)
    if min(table.shape) < 2:
        return 0.0, 1.0  # A constant column cannot be related to anything
    test = chi2_contingency(table, correction=False)
    strength = math.sqrt(test.statistic / len(first) / (min(table.shape) - 1))
    return strength, test.pvalue


def rank_categories(
    data: pd.DataFrame, columns: list[str], churned: pd.Series
) -> pd.DataFrame:
    """Rank categorical columns by the strength of their relation to churn."""
    rows = {column: cramers_v(data[column], churned) for column in columns}
    ranking = pd.DataFrame.from_dict(
        rows, orient="index", columns=["cramers_v", "p_value"]
    )
    return ranking.sort_values("cramers_v", ascending=False)


def association_matrix(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Return Cramer's V for every pair of categorical columns."""
    return pd.DataFrame(
        {a: {b: cramers_v(data[a], data[b])[0] for b in columns} for a in columns}
    )


def count_iqr_outliers(values: pd.Series) -> int:
    """Count values more than 1.5 interquartile ranges outside the middle half."""
    q1, q3 = values.quantile([0.25, 0.75])
    margin = 1.5 * (q3 - q1)
    return int(((values < q1 - margin) | (values > q3 + margin)).sum())


def summarize_numbers(
    data: pd.DataFrame, columns: list[str], churned: pd.Series
) -> pd.DataFrame:
    """Compare each numeric column between customers who stayed and churned.

    ``auc`` is the chance that a random churner has a higher value than a random
    customer who stayed. 0.5 means the column does not separate them at all.
    """
    rows = {}
    for column in columns:
        values = data[column].dropna()
        target = churned[values.index]
        rows[column] = {
            "missing": int(data[column].isna().sum()),
            "outliers": count_iqr_outliers(values),
            "skewness": values.skew(),
            "median_stayed": values[~target].median(),
            "median_churned": values[target].median(),
            "auc": roc_auc_score(target, values),
        }
    return pd.DataFrame.from_dict(rows, orient="index")
