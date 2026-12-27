"""KKBox: exploratory analysis of the users whose membership is about to end.

Run from the project root with the virtual environment active, after
scripts.validate_kkbox:

    python -m scripts.kkbox_eda

Writes charts to reports/figures/ and the findings to reports/kkbox_eda.md. The
competition rules do not allow sharing the data, so both contain only totals.
"""

import logging
import sys
from datetime import date

import pandas as pd

from src.data import kkbox_charts as charts
from src.data.eda import churn_summary, rank_categories, summarize_numbers
from src.data.kkbox import TABLES, connect, kkbox_files
from src.data.kkbox_eda import (
    churn_by_month,
    compare_with_official,
    load_snapshot,
    official_churn_of_renewals,
)
from src.data.kkbox_labels import combine_transactions, cutoff_of
from src.utils.config import load_config, resolve_path
from src.utils.logger import setup_logging
from src.utils.markdown import markdown_table
from src.utils.plotting import apply_chart_style

logger = logging.getLogger(__name__)

# The details come from January, because February is kept for the final test
COHORT = date(2017, 1, 1)
MONTHS = [day.date() for day in pd.date_range("2016-01-01", "2017-02-01", freq="MS")]
OFFICIAL = {"train": date(2017, 2, 1), "train_v2": date(2017, 3, 1)}
NUMBERS = {
    "plan_days": "Days of the last plan",
    "paid": "Last payment",
    "transactions": "Transactions so far",
    "cancellations": "Cancellations so far",
    "days_since_payment": "Days since the last payment",
    "days_left": "Days until the membership ends",
    "days_registered": "Days since registration",
    "days_listened": "Days listened in the last 30 days",
    "days_listened_before": "Days listened in the 30 days before",
    "hours_listened": "Hours listened in the last 30 days",
    "percent_finished": "Percent of songs played to the end",
}


def label_section(comparisons: dict[str, dict], renewals: pd.DataFrame) -> list[str]:
    """Explain why the labels are calculated instead of taken from KKBox."""
    long = renewals[renewals["long_renewal"]].set_index("table")["official_rate"]
    return [
        "## Labels",
        "",
        "KKBox published labels for two months, and the program with its rules: a user "
        "churned if no new subscription follows within 30 days after the membership "
        "ended. We apply the same rules to the transactions ourselves:",
        "",
        *markdown_table(
            [
                "File",
                "Month",
                "KKBox's users",
                "Also ours",
                "Our churn rate",
                "KKBox's churn rate",
                "Same label",
                "KKBox's churners who bought again within 30 days",
            ],
            [
                [
                    table,
                    f"{OFFICIAL[table]:%Y-%m}",
                    f"{row['official_users']:,}",
                    f"{row['shared_users'] / row['official_users']:.1%}",
                    f"{row['our_rate']:.1%}",
                    f"{row['official_rate']:.1%}",
                    f"{row['same_label']:.1%}",
                    f"{row['bought_again'] / row['official_churners']:.1%}",
                ]
                for table, row in comparisons.items()
            ],
        ),
        "",
        "- **Who is included:** KKBox selected everyone with any membership end in the "
        "month, even if the user had renewed before the prediction. We only take users "
        "whose membership, as known on that day, ends in the month.",
        "- **Wrong outcomes:** among users who bought again within 30 days and gained "
        f"90 days or more, KKBox marks {long['train']:.1%} as churned in February and "
        f"{long['train_v2']:.1%} in March. By its own rules it should be 0%.",
        "- **Decision:** we use our own labels. They follow one rule in every month. "
        "KKBox's labels serve only as a second opinion in the final test.",
        "- **March 2017** cannot be labeled completely, because the transactions end "
        "on March 31 and users have 30 days to renew.",
    ]


def build_report(
    data: pd.DataFrame,
    groups: pd.DataFrame,
    months: pd.DataFrame,
    labels: list[str],
) -> str:
    """Write up the findings. Every number is calculated from the data."""
    churned = data["is_churn"] == 1

    def rate(condition: pd.Series) -> str:
        return f"{churned[condition].mean():.1%}"

    off = data["auto_renew"] == 0
    first = data["transactions"] == 1
    trial = (data["paid"] == 0) & (data["plan_days"] <= 10)
    no_row = ~data["has_member_row"]
    young, older = data["bd"].between(10, 19), data["bd"].between(30, 90)
    cancelled = data["cancelled"] == 1
    silent, regular = data["days_listened"] == 0, data["days_listened"] > 20
    totals = months.assign(churners=months["users"] * months["churn_rate"])
    totals = totals.groupby("cohort")[["users", "churners"]].sum()
    monthly = totals["churners"] / totals["users"]
    ranking = rank_categories(groups, charts.CATEGORY_COLUMNS, churned)
    numbers = summarize_numbers(data, list(NUMBERS), churned)
    segments = churn_summary(
        [groups["Automatic renewal"], groups["Last plan"]], churned
    ).query(f"customers >= {charts.MIN_GROUP_SIZE}")

    return "\n".join(
        [
            "# KKBox exploratory data analysis",
            "",
            "Generated by `python -m scripts.kkbox_eda`. Do not edit by hand.",
            "",
            "The competition rules do not allow sharing the data, so this report "
            "contains only totals.",
            "",
            f"It describes the {len(data):,} users whose membership ends in "
            f"{COHORT:%B %Y}, with what was known on {cutoff_of(COHORT)}. "
            f"{churned.sum():,} of them churned ({churned.mean():.1%}).",
            "",
            "## Main findings",
            "",
            f"1. **Automatic renewal matters most.** {rate(off)} of the users without "
            f"it churned, but only {rate(~off)} of the others. They are "
            f"{off.mean():.0%} of the users and {off[churned].mean():.0%} of the "
            "churners.",
            f"2. **The first renewal is the hardest.** {rate(first)} churned after "
            f"their first transaction, and {rate(data['transactions'] >= 19)} after 19 "
            "or more.",
            f"3. **A cancellation is a clear signal, but rare.** {rate(cancelled)} of "
            f"the {cancelled.sum():,} users whose last action was a cancellation "
            "churned.",
            f"4. **Free trials nearly always end.** {rate(trial)} of the "
            f"{trial.sum():,} users on a free trial of up to 10 days churned. There "
            "were many more of them in November and December 2016, which explains "
            "most of the higher churn in those months. In December, payments that are "
            "missing in the data add to it, see [Features](kkbox_features.md).",
            "5. **Age is misleading.** Overall, the youngest users churn most: "
            f"{rate(young)} from 10 to 19 against {rate(older)} from 30 on. Without "
            f"automatic renewal it is the other way round ({rate(off & young)} and "
            f"{rate(off & older)}). Young users just use automatic renewal less "
            "often (Simpson's paradox).",
            "6. **Listening matters mostly without automatic renewal.** There, "
            f"{rate(off & silent)} of the users without any listening in the last 30 "
            f"days churned, against {rate(off & regular)} of those who listened on "
            "more than 20 days. With automatic renewal it is "
            f"{rate(~off & silent)} against {rate(~off & regular)}.",
            f"7. **Many users pay without listening.** {silent[~off].mean():.0%} of "
            "the users with automatic renewal did not listen in the last 30 days, and "
            "nearly all of them stayed. Over all users this hides the effect of "
            "listening.",
            f"8. **Churn changes over time.** It was between {monthly.min():.1%} and "
            f"{monthly.max():.1%} in these months. Models must be tested on a later "
            "month than they were trained on.",
            "",
            "![Churn by month](figures/kkbox_churn_by_month.png)",
            "![Churn rates](figures/kkbox_churn_rates.png)",
            "![Listening](figures/kkbox_listening.png)",
            "![Combinations](figures/kkbox_interactions.png)",
            "![Distributions](figures/kkbox_numeric_distributions.png)",
            "",
            *labels,
            "",
            "## Segments",
            "",
            *markdown_table(
                [
                    "Automatic renewal",
                    "Last plan",
                    "Users",
                    "Churn rate",
                    "Share of churners",
                ],
                [
                    [
                        *names,
                        f"{row.customers:,.0f}",
                        f"{row.churn_rate:.1%}",
                        f"{row.share_of_churners:.1%}",
                    ]
                    for names, row in segments.iterrows()
                ],
            ),
            "",
            "## Numeric columns",
            "",
            *markdown_table(
                ["Column", "Missing", "Median, stayed", "Median, churned", "AUC"],
                [
                    [
                        NUMBERS[name],
                        f"{row.missing:,.0f}",
                        f"{row.median_stayed:,.0f}",
                        f"{row.median_churned:,.0f}",
                        f"{row.auc:.2f}",
                    ]
                    for name, row in numbers.iterrows()
                ],
            ),
            "",
            "AUC is the chance that a random churner has a higher value than a random "
            "user who stayed. 0.5 means no separation.",
            "",
            "## Categorical columns",
            "",
            "Cramér's V is 0 without any relation to churn, and 1 if the column "
            "determines it.",
            "",
            *markdown_table(
                ["Column", "Cramér's V"],
                [[name, f"{row.cramers_v:.2f}"] for name, row in ranking.iterrows()],
            ),
            "",
            "## Data quality",
            "",
            f"- **No member row:** {no_row.sum():,} users ({no_row.mean():.1%}). "
            f"Without automatic renewal, {rate(no_row & off)} of them churned, against "
            f"{rate(~no_row & off)} of the users with a row. The member file was made "
            "after the outcome was known, so the missing row itself gives it away.",
            f"- **Age:** {(~data['bd'].between(*charts.AGE_RANGE)).mean():.0%} have no "
            f"plausible value. The values go from {data['bd'].min():.0f} to "
            f"{data['bd'].max():.0f}, and 0 stands for unknown.",
            f"- **Gender:** {data['gender'].isna().mean():.0%} missing.",
            f"- **Registered after the cutoff:** {(data['days_registered'] < 0).sum()} "
            "users.",
            "",
            "## What this means for the next steps",
            "",
            "- Train on earlier months, choose models on a later one, and test on "
            "February 2017.",
            "- Treat users without a member row exactly like users who left the fields "
            "empty. The models must not see the difference.",
            "- Replace impossible ages with unknown.",
            "- Try features for automatic renewal, cancellations, the number of "
            "transactions, the plan and earlier gaps between memberships.",
            "- Let the models combine listening with automatic renewal. Trees do this "
            "by themselves, linear models need a separate feature.",
            "- Judge models by PR-AUC. Always predicting that a user stays is already "
            f"{1 - churned.mean():.1%} accurate.",
            "",
            "## Limits",
            "",
            "- These are associations, not causes. Turning on automatic renewal for "
            "someone who wants to leave may not keep them.",
            "- The transactions begin in January 2015, so older histories are cut off.",
            "- The meaning of the payment methods, channels and cities is not public.",
        ]
    ) + "\n"


def main() -> int:
    """Run the analysis and return the exit code."""
    config = load_config()
    setup_logging(config["logging"]["level"])
    files = kkbox_files(config)
    missing = [table for table in TABLES if not files.parquet(table).is_file()]
    if missing:
        logger.error("%s missing. Run scripts.import_kkbox first.", ", ".join(missing))
        return 1

    with connect(files, config["datasets"]["kkbox"]["memory_limit"]) as connection:
        logger.info("Combining the transactions")
        combine_transactions(connection)
        logger.info("Comparing the labels with KKBox's")
        comparisons, renewals = {}, []
        for table, cohort in OFFICIAL.items():
            comparisons[table] = compare_with_official(connection, cohort, table)
            result = official_churn_of_renewals(connection, cohort, table)
            renewals.append(result.assign(table=table))
        logger.info("Calculating churn for %d months", len(MONTHS))
        months = churn_by_month(connection, MONTHS)
        logger.info("Describing the users of %s", f"{COHORT:%B %Y}")
        data = load_snapshot(connection, COHORT)

    groups = charts.add_groups(data)
    churned = data["is_churn"] == 1
    apply_chart_style()
    figures = resolve_path(config["paths"]["figures"])
    charts.plot_churn_by_month(months, figures)
    charts.plot_churn_rates(groups, churned, figures)
    charts.plot_interactions(groups, churned, figures)
    charts.plot_listening(groups, churned, figures)
    charts.plot_numeric_distributions(data, churned, figures)
    logger.info("Charts saved to %s", figures)

    labels = label_section(comparisons, pd.concat(renewals))
    report_path = resolve_path(config["paths"]["reports"]) / "kkbox_eda.md"
    report_path.write_text(
        build_report(data, groups, months, labels), encoding="utf-8"
    )
    logger.info("Report saved to %s", report_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
