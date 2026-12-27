"""Charts for the KKBox exploratory analysis."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from src.data.eda import churn_summary, rate_table
from src.utils.plotting import (
    BLUES,
    INK,
    MUTED_INK,
    draw_churn_rates,
    draw_heatmap,
    draw_histogram,
    save_figure,
)

MIN_GROUP_SIZE = 500  # Smaller groups are too noisy, and could describe single users
AGE_RANGE = (10, 90)  # Other values are typing errors or were never filled in

CATEGORY_COLUMNS = [
    "Automatic renewal",
    "Last plan",
    "Transactions so far",
    "Payment method",
    "Registration channel",
    "Age",
    "Gender",
    "City",
    "Last action",
    "Days listened",
    "Change in listening",
]


def add_groups(data: pd.DataFrame) -> pd.DataFrame:
    """Return the snapshot in readable groups, used only in this analysis."""
    no_row = ~data["has_member_row"]
    ages = pd.cut(
        data["bd"],
        bins=[AGE_RANGE[0] - 1, 19, 29, 39, 49, AGE_RANGE[1]],
        labels=["10-19", "20-29", "30-39", "40-49", "50-90"],
    ).astype("object")
    return pd.DataFrame(
        {
            "Automatic renewal": data["auto_renew"].map({1: "On", 0: "Off"}),
            "Last action": data["cancelled"].map({1: "Cancelled", 0: "Paid"}),
            "Last plan": pd.cut(
                data["plan_days"],
                bins=[-1, 10, 31, 100, 200, 1000],
                labels=["1-10 days", "1 month", "To 100", "To 200", "Longer"],
            ),
            "Transactions so far": pd.cut(
                data["transactions"],
                bins=[0, 1, 3, 6, 12, 18, 1000],
                labels=["1", "2-3", "4-6", "7-12", "13-18", "19 or more"],
            ),
            "Payment method": _most_common(data["payment_method"], 7),
            "Registration channel": _most_common(data["registered_via"], 4),
            "City": _most_common(data["city"], 5),
            "Gender": data["gender"].fillna("Not given").mask(no_row, "No member row"),
            "Age": ages.fillna("Not given").mask(no_row, "No member row"),
            "Days listened": pd.cut(
                data["days_listened"],
                bins=[-1, 0, 5, 10, 20, 25, 30],
                labels=["0", "1-5", "6-10", "11-20", "21-25", "26-30"],
            ),
            "Change in listening": pd.cut(
                data["days_listened"] - data["days_listened_before"],
                bins=[-31, -11, -4, 3, 10, 30],
                labels=["-11 or less", "-10 to -4", "-3 to 3", "4 to 10", "11 or more"],
            ),
        }
    )


def _most_common(codes: pd.Series, n: int) -> pd.Series:
    """Keep the most common codes and call the rest "Other"."""
    top = codes.value_counts().index[:n]
    names = codes.map({code: f"No. {code:.0f}" for code in top})
    return names.fillna("Other").mask(codes.isna(), "No member row")


def plot_churn_by_month(months: pd.DataFrame, folder: Path) -> None:
    """Draw the churn rate and the number of users over time."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, height_ratios=[2, 1])
    lines = {False: ("Automatic renewal off", BLUES(1.0)), True: ("On", BLUES(0.5))}
    for auto_renew, (label, color) in lines.items():
        part = months[months["auto_renew"] == auto_renew]
        days = pd.to_datetime(part["cohort"])
        for ax, column in zip(axes, ("churn_rate", "users"), strict=True):
            ax.plot(days, part[column], color=color, linewidth=2, marker="o")
            ax.annotate(
                label,
                xy=(days.iloc[-1], part[column].iloc[-1]),
                xytext=(10, 0),
                textcoords="offset points",
                va="center",
                color=INK,
            )
    axes[0].set_title("Churn rate")
    axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axes[1].set_title("Users whose membership ends")
    axes[1].yaxis.set_major_formatter("{x:,.0f}")
    for ax in axes:
        ax.set_ylim(bottom=0)
        ax.grid(axis="y")
        ax.margins(x=0.02)
    save_figure(
        fig,
        "Users without automatic renewal leave far more often, in every month",
        folder / "kkbox_churn_by_month.png",
    )


def plot_churn_rates(
    groups: pd.DataFrame, churned: pd.Series, folder: Path
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    for ax, column in zip(axes.flat, CATEGORY_COLUMNS, strict=False):
        summary = churn_summary(groups[column], churned)
        rates = summary["churn_rate"][summary["customers"] >= MIN_GROUP_SIZE]
        if column in ("Payment method", "Registration channel"):
            rates = rates.sort_values(ascending=False)  # The codes have no order
        draw_churn_rates(ax, rates, churned.mean(), decimals=1)
        ax.set_title(column)
        ax.set_xlim(0, max(rates.max(), churned.mean()) * 1.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower right")
    save_figure(
        fig,
        "Churn rate by payment and member details",
        folder / "kkbox_churn_rates.png",
    )


def plot_listening(
    groups: pd.DataFrame, churned: pd.Series, folder: Path
) -> None:
    """Draw churn by listening, separately with and without automatic renewal."""
    titles = {
        "Days listened": "days listened in the last 30 days",
        "Change in listening": "change from the 30 days before, in days",
    }
    fig, axes = plt.subplots(2, 2, figsize=(14, 7), sharex="row")
    for row, renewal in zip(axes, ("Off", "On"), strict=True):
        part = groups["Automatic renewal"] == renewal
        for ax, (column, title) in zip(row, titles.items(), strict=True):
            summary = churn_summary(groups.loc[part, column], churned[part])
            rates = summary["churn_rate"][summary["customers"] >= MIN_GROUP_SIZE]
            draw_churn_rates(ax, rates, churned[part].mean(), decimals=1)
            ax.set_title(f"Automatic renewal {renewal.lower()}: {title}")
            ax.margins(x=0.15)
    fig.supxlabel(
        "Dashed: average of users with the same renewal setting. The scales differ.",
        color=MUTED_INK,
        fontsize=10,
    )
    save_figure(fig, "Churn rate by listening", folder / "kkbox_listening.png")


def plot_interactions(
    groups: pd.DataFrame, churned: pd.Series, folder: Path
) -> None:
    pairs = [
        ("Automatic renewal", "Transactions so far"),
        ("Automatic renewal", "Registration channel"),
        ("Automatic renewal", "Age"),
        ("Last plan", "Transactions so far"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15, 6.5), height_ratios=[1, 1.4])
    for ax, (row, column) in zip(axes.flat, pairs, strict=True):
        rates = rate_table(groups, churned, row, column, MIN_GROUP_SIZE)
        draw_heatmap(ax, rates, ".1%", vmax=0.6)
        ax.set(title=f"{row} and {column.lower()}", xlabel="", ylabel="")
    note = f"Each cell is a churn rate. Gray: fewer than {MIN_GROUP_SIZE} users."
    fig.supxlabel(note, color=MUTED_INK, fontsize=10)
    save_figure(
        fig,
        "Without automatic renewal, a longer history lowers the risk",
        folder / "kkbox_interactions.png",
    )


def plot_numeric_distributions(
    data: pd.DataFrame, churned: pd.Series, folder: Path
) -> None:
    panels = {
        "transactions": ("Transactions so far", list(range(0, 41, 2))),
        "days_since_payment": ("Days since the last payment", list(range(0, 61, 3))),
        "days_registered": ("Days since registration", list(range(0, 4801, 200))),
        "bd": ("Age, where it is plausible", list(range(10, 91, 5))),
    }
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    for ax, (column, (label, bins)) in zip(axes, panels.items(), strict=True):
        draw_histogram(ax, data[column], churned, bins)
        ax.set(title=label)
    axes[0].set_ylabel("Users")
    axes[-1].legend()
    save_figure(
        fig,
        "Most users pay every month and have a long history",
        folder / "kkbox_numeric_distributions.png",
    )
