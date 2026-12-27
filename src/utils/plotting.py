"""Chart style and chart types shared by the Telco and KKBox analyses."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from src.utils.colors import CHURNED_COLOR, STAYED_COLOR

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


def draw_churn_rates(
    ax: Axes, rates: pd.Series, overall: float, decimals: int = 0
) -> None:
    """Draw one bar per group, with a dashed line at the overall churn rate."""
    bars = ax.barh(rates.index.astype(str), rates, height=0.6, color=CHURNED_COLOR)
    # The white background keeps the dashed line from crossing the numbers
    background = {"facecolor": "white", "edgecolor": "none", "pad": 1}
    ax.bar_label(
        bars, fmt=f"{{:.{decimals}%}}", padding=5, color=INK, bbox=background
    )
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
    ax: Axes, before: pd.Series, after: pd.Series, labels: tuple[str, str]
) -> None:
    """Draw two scores per model, joined by a line, with the best ``after`` on top."""
    after = after.sort_values()
    before = before[after.index]
    ax.hlines(after.index, before, after, color=AXIS_COLOR, linewidth=2, zorder=1)
    ax.scatter(before, before.index, s=70, color=AXIS_COLOR, label=labels[0])
    ax.scatter(after, after.index, s=70, color=STAYED_COLOR, label=labels[1])
    for name, score in after.items():
        ax.annotate(
            f"{score:.3f}",
            xy=(score, name),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
        )
    ax.margins(y=0.15)
    ax.grid(axis="x")


def draw_ranges(ax: Axes, table: pd.DataFrame) -> None:
    """Draw a score per row with its 95% range, the best on top.

    ``table`` needs the columns ``score``, ``low`` and ``high``.
    """
    table = table.sort_values("score")
    ax.hlines(table.index, table["low"], table["high"], color=AXIS_COLOR, linewidth=3)
    ax.scatter(table["score"], table.index, s=70, color=STAYED_COLOR, zorder=3)
    for name, score in table["score"].items():
        ax.annotate(
            f"{score:.3f}",
            xy=(score, name),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
        )
    ax.margins(y=0.15)
    ax.grid(axis="x")


def draw_calibration(ax: Axes, table: pd.DataFrame) -> None:
    """Draw predicted against real churn. Realistic predictions lie on the line."""
    ax.plot(
        [0, 1],
        [0, 1],
        color=MUTED_INK,
        linewidth=1.5,
        linestyle=(0, (4, 3)),
        label="Perfect match",
    )
    ax.scatter(
        table["predicted"],
        table["actual"],
        s=50,
        color=STAYED_COLOR,
        zorder=2,
        clip_on=False,  # Show the dots near 0% in full
        label=f"{table['customers'].iloc[0]:,} customers each",
    )
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid()


def draw_benefit_curve(ax: Axes, benefit: np.ndarray, chosen_share: float) -> None:
    """Draw the total benefit after contacting more and more customers.

    ``benefit`` holds the running total. A straight line to its last value shows what
    contacting customers in random order would bring.
    """
    benefit = np.concatenate([[0], benefit])
    share = np.linspace(0, 1, len(benefit))
    chosen = np.interp(chosen_share, share, benefit)
    ax.plot(share, benefit, color=STAYED_COLOR, linewidth=2, label="Chosen by model")
    ax.plot(
        [0, 1],
        [0, benefit[-1]],
        color=MUTED_INK,
        linewidth=1.5,
        linestyle=(0, (4, 3)),
        label="Chosen at random",
    )
    ax.scatter([chosen_share], [chosen], s=70, color=STAYED_COLOR, zorder=3)
    ax.annotate(
        f"Our rule: contact {chosen_share:.0%}, gain {chosen:,.0f}",
        xy=(chosen_share, chosen),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
    )
    ax.annotate(
        f"Contact everyone: {benefit[-1]:,.0f}",
        xy=(1, benefit[-1]),
        xytext=(-4, -40),  # Below the dashed line
        textcoords="offset points",
        ha="right",
    )
    ax.set_xlim(0, 1)
    ax.margins(y=0.12)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.yaxis.set_major_formatter("{x:,.0f}")
    ax.grid(axis="y")


def draw_importance(ax: Axes, importance: pd.Series) -> None:
    """Draw one bar per feature. Gray, because importance has no direction."""
    bars = ax.barh(importance.index, importance, height=0.6, color=MUTED_INK)
    ax.bar_label(bars, fmt="{:.2f}", padding=4, color=INK)
    ax.margins(x=0.1)
    ax.invert_yaxis()
    ax.grid(axis="x")


def draw_drift(ax: Axes, drift: pd.Series, noticeable: float, large: float) -> None:
    """Draw the change of each feature, with lines at the limits."""
    draw_importance(ax, drift)
    for value in ax.texts:
        # Keep the values readable where a line passes behind them
        value.set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    # The labels point away from each other, because the lines can be close together
    for limit, style, label, side in (
        (noticeable, (0, (4, 3)), "Noticeable", "right"),
        (large, "solid", "Large", "left"),
    ):
        ax.axvline(limit, color=CHURNED_COLOR, linewidth=1.5, ls=style, zorder=0.9)
        ax.text(
            limit,
            1.01,
            f"{label} ({limit})",
            transform=ax.get_xaxis_transform(),
            ha=side,
            va="bottom",
            color=INK,
        )


def draw_effects(ax: Axes, effects: pd.Series) -> None:
    """Draw one bar per effect, colored by whether it raises or lowers the risk."""
    for raises, color, label in (
        (True, CHURNED_COLOR, "Raises the risk"),
        (False, STAYED_COLOR, "Lowers the risk"),
    ):
        # Keep a place for every effect, so that both groups share one order
        group = effects.where((effects > 0) == raises)
        if group.notna().any():
            bars = ax.barh(group.index, group, height=0.6, color=color, label=label)
            texts = ["" if np.isnan(value) else f"{value:+.2f}" for value in group]
            ax.bar_label(bars, texts, padding=4, color=INK)
    ax.axvline(0, color=AXIS_COLOR, linewidth=1)
    ax.margins(x=0.1)
    ax.invert_yaxis()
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
