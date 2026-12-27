"""Charts for the Telco exploratory analysis."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.data.eda import association_matrix, churn_summary
from src.data.telco import CATEGORIES, INTERNET_ADD_ONS, NUMERIC_COLUMNS, TARGET_COLUMN
from src.utils.plotting import (
    CHURNED_COLOR,
    MUTED_INK,
    draw_category_counts,
    draw_churn_rates,
    draw_heatmap,
    draw_histogram,
    save_figure,
)

CATEGORY_COLUMNS = [column for column in CATEGORIES if column != TARGET_COLUMN]
MIN_GROUP_SIZE = 30  # Churn rates of smaller groups are too noisy to show


def add_groups(data: pd.DataFrame) -> pd.DataFrame:
    """Add grouped columns that are used only in this analysis."""
    return data.assign(
        tenure_group=pd.cut(
            data["tenure"],
            bins=[-1, 6, 12, 24, 48, 72],
            labels=["0-6", "7-12", "13-24", "25-48", "49-72"],
        ),
        charge_band=pd.cut(
            data["MonthlyCharges"],
            bins=[0, 30, 50, 70, 90, 120],
            labels=["Up to 30", "30-50", "50-70", "70-90", "Over 90"],
        ),
        add_ons=(data[list(INTERNET_ADD_ONS)] == "Yes").sum(axis=1),
    )


def rate_table(
    data: pd.DataFrame, churned: pd.Series, row: str, column: str
) -> pd.DataFrame:
    """Return churn rates by two columns, leaving out groups that are too small."""
    summary = churn_summary([data[row], data[column]], churned)
    large_enough = summary["customers"] >= MIN_GROUP_SIZE
    return summary["churn_rate"].where(large_enough).unstack()


def plot_numeric_distributions(
    data: pd.DataFrame, churned: pd.Series, folder: Path
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    panels = {
        # The same six-month steps as tenure_group: 0-6, 7-12, ..., 67-72
        "tenure": ("Months as a customer", [-0.5, *(m + 0.5 for m in range(6, 73, 6))]),
        "MonthlyCharges": ("Monthly charge", list(range(15, 126, 5))),
        "TotalCharges": ("Total charged so far", list(range(0, 9001, 500))),
    }
    for ax, (column, (label, bins)) in zip(axes, panels.items(), strict=True):
        draw_histogram(ax, data[column], churned, bins)
        ax.set(title=column, xlabel=label)
    axes[0].set_ylabel("Customers")
    axes[2].legend()
    save_figure(
        fig,
        "Churn is concentrated among new customers",
        folder / "telco_numeric_distributions.png",
    )


def plot_category_distributions(
    data: pd.DataFrame, churned: pd.Series, folder: Path
) -> None:
    fig, axes = plt.subplots(4, 4, figsize=(17, 10), sharex=True)
    for ax, column in zip(axes.flat, CATEGORY_COLUMNS, strict=True):
        draw_category_counts(ax, data[column], churned, list(CATEGORIES[column]))
        ax.set_title(column)
    for ax in axes[-1]:
        ax.set_xlabel("Customers")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower right", ncols=2)
    save_figure(
        fig,
        "Customers in each category, by churn outcome",
        folder / "telco_category_distributions.png",
    )


def plot_category_ranking(ranking: pd.DataFrame, folder: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    bars = ax.barh(
        ranking.index, ranking["cramers_v"], height=0.6, color=CHURNED_COLOR
    )
    ax.bar_label(bars, fmt="{:.2f}", padding=4)
    ax.invert_yaxis()
    ax.set_xlabel("Cramér's V (0 = no relation to churn, 1 = determines churn)")
    save_figure(
        fig,
        "Contract type has the strongest link to churn",
        folder / "telco_category_ranking.png",
    )


def plot_churn_rates(
    data: pd.DataFrame, churned: pd.Series, folder: Path
) -> None:
    panels = {
        "Contract": "Contract",
        "tenure_group": "Tenure (months)",
        "InternetService": "Internet service",
        "PaymentMethod": "Payment method",
        "OnlineSecurity": "Online security",
        "TechSupport": "Tech support",
    }
    fig, axes = plt.subplots(2, 3, figsize=(15, 6), sharex=True)
    for ax, (column, title) in zip(axes.flat, panels.items(), strict=True):
        rates = churn_summary(data[column], churned)["churn_rate"]
        draw_churn_rates(ax, rates, churned.mean())
        ax.set_title(title)
    axes[0, 0].set_xlim(0, 0.6)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower right")
    save_figure(
        fig,
        "Churn rate for the strongest features",
        folder / "telco_churn_rates.png",
    )


def plot_interactions(
    data: pd.DataFrame, churned: pd.Series, folder: Path
) -> None:
    panels = [
        ("Contract", "tenure_group", "Contract and tenure (months)"),
        ("Contract", "InternetService", "Contract and internet service"),
        ("InternetService", "charge_band", "Internet service and monthly charge"),
        ("InternetService", "add_ons", "Internet service and number of add-ons"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 6.5))
    for ax, (row, column, title) in zip(axes.flat, panels, strict=True):
        draw_heatmap(ax, rate_table(data, churned, row, column), ".0%", vmax=0.65)
        ax.set(title=title, xlabel="", ylabel="")
    fig.supxlabel(
        f"Each cell is a churn rate. Gray: fewer than {MIN_GROUP_SIZE} customers.",
        color=MUTED_INK,
        fontsize=10,
    )
    save_figure(
        fig,
        "Churn rate for combinations of features",
        folder / "telco_interactions.png",
    )


def plot_correlations(data: pd.DataFrame, folder: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.5), width_ratios=[1, 3])
    correlations = data[list(NUMERIC_COLUMNS)].corr(method="spearman")
    draw_heatmap(axes[0], correlations, ".2f", vmax=1)
    axes[0].set_title("Numeric columns (Spearman)")
    axes[0].set_box_aspect(1)
    draw_heatmap(axes[1], association_matrix(data, CATEGORY_COLUMNS), ".2f", vmax=1)
    axes[1].set_title("Categorical columns (Cramér's V)")
    save_figure(
        fig,
        "Several features repeat the same information",
        folder / "telco_correlations.png",
    )
