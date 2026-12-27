"""Chart style and chart types shared by the Telco and KKBox analyses."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

# This pair stays distinguishable for color-blind readers.
STAYED_COLOR = "#257de0"
CHURNED_COLOR = "#f47230"

INK = "#191919"
MUTED_INK = "#666666"
GRID_COLOR = "#e7e7e7"
AXIS_COLOR = "#c2c2c2"
NO_DATA_COLOR = "#efefef"

OUTLINE_WIDTH = 0.4  # Thicker white outlines would hide very small groups

# One hue from light to dark, so darker always means more.
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)


def apply_chart_style() -> None:
    """Set the shared look. Call once, before drawing."""
    plt.switch_backend("Agg")  # Draw straight to files, without opening windows
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    plt.rcParams.update(
        {
            "figure.constrained_layout.use": True,
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
            "font.size": 10,
            "text.color": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelcolor": MUTED_INK,
            "axes.edgecolor": AXIS_COLOR,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "grid.color": GRID_COLOR,
            "xtick.color": MUTED_INK,
            "ytick.color": MUTED_INK,
            "legend.frameon": False,
        }
    )


def save_figure(fig: Figure, title: str, path: Path) -> None:
    """Add the main title, write the figure to disk and free its memory."""
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw_histogram(
    ax: Axes, values: pd.Series, churned: pd.Series, bins: list[float] | int
) -> None:
    """Draw a histogram with churned customers stacked on those who stayed."""
    ax.hist(
        [values[~churned].dropna(), values[churned].dropna()],
        bins=bins,
        stacked=True,
        color=[STAYED_COLOR, CHURNED_COLOR],
        label=["Stayed", "Churned"],
        edgecolor="white",
        linewidth=OUTLINE_WIDTH,
    )
    ax.grid(axis="y")
    ax.xaxis.set_major_formatter("{x:,.0f}")
    ax.yaxis.set_major_formatter("{x:,.0f}")


def draw_category_counts(
    ax: Axes, values: pd.Series, churned: pd.Series, order: list[str]
) -> None:
    """Draw customers per category, split into stayed and churned."""
    counts = pd.crosstab(values, churned).reindex(order)
    options = {"height": 0.6, "edgecolor": "white", "linewidth": OUTLINE_WIDTH}
    ax.barh(order, counts[False], color=STAYED_COLOR, label="Stayed", **options)
    ax.barh(
        order,
        counts[True],
        left=counts[False],
        color=CHURNED_COLOR,
        label="Churned",
        **options,
    )
    ax.invert_yaxis()
    ax.grid(axis="x")
    ax.xaxis.set_major_formatter("{x:,.0f}")


def draw_churn_rates(ax: Axes, rates: pd.Series, overall: float) -> None:
    """Draw one bar per group, with a dashed line at the overall churn rate."""
    bars = ax.barh(rates.index.astype(str), rates, height=0.6, color=CHURNED_COLOR)
    ax.bar_label(bars, fmt="{:.0%}", padding=4, color=INK)
    ax.axvline(
        overall,
        color=MUTED_INK,
        linewidth=1.5,
        linestyle=(0, (4, 3)),
        label=f"Overall churn rate ({overall:.1%})",
    )
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))


def draw_score_gaps(
    ax: Axes, seen: pd.Series, unseen: pd.Series, baseline: float
) -> None:
    """Draw each model's score on data it has seen and on new data, best at the top."""
    unseen = unseen.sort_values()
    seen = seen[unseen.index]
    ax.hlines(unseen.index, unseen, seen, color=AXIS_COLOR, linewidth=2, zorder=1)
    ax.scatter(seen, seen.index, s=70, color=AXIS_COLOR, label="Training data")
    ax.scatter(unseen, unseen.index, s=70, color=STAYED_COLOR, label="New data")
    for name, score in unseen.items():
        ax.annotate(
            f"{score:.2f}",
            xy=(score, name),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
        )
    ax.axvline(
        baseline,
        color=MUTED_INK,
        linewidth=1.5,
        linestyle=(0, (4, 3)),
        label=f"No model ({baseline:.2f})",
    )
    ax.margins(y=0.12)
    ax.grid(axis="x")


def draw_heatmap(ax: Axes, values: pd.DataFrame, fmt: str, vmax: float) -> None:
    """Draw a labeled heatmap that starts at zero. Missing cells are gray."""
    sns.heatmap(
        values,
        ax=ax,
        cmap=BLUES,
        vmin=0,
        vmax=vmax,
        annot=True,
        fmt=fmt,
        linewidths=2,
        linecolor="white",
        cbar=False,
    )
    # seaborn labels the non-missing cells row by row, in the same order as this.
    shown = values.to_numpy()[values.notna().to_numpy()]
    for label, value in zip(ax.texts, shown, strict=True):
        label.set_color("white" if value > 0.6 * vmax else INK)
    ax.set_facecolor(NO_DATA_COLOR)
    ax.tick_params(length=0)
    ax.tick_params(axis="y", rotation=0)
