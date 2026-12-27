"""Phase 9: explain the predictions of the final Telco model with SHAP values.

Run from the project root with the virtual environment active, after
scripts.tune_telco_models:

    python -m scripts.explain_telco_model

The model learns from the training set and explains its predictions for the validation
set. CatBoost serves as a second opinion. The test set is not used. Writes
reports/telco_explanations.md, three charts and a CSV file. Takes less than a minute.
"""

import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from src.data.telco import TARGET_COLUMN
from src.data.telco_cleaning import CLEAN_CATEGORIES
from src.models.explanations import LinearExplainer, original_features
from src.models.telco_models import FINAL_MODEL, build_tuned_model
from src.utils.config import load_config, resolve_path
from src.utils.logger import setup_logging
from src.utils.markdown import markdown_table
from src.utils.plotting import (
    BLUES,
    apply_chart_style,
    draw_effects,
    draw_importance,
    save_figure,
)

logger = logging.getLogger(__name__)

SECOND_OPINION = "CatBoost"
NUMERIC_EXAMPLES = {"tenure": [1, 12, 36, 72], "MonthlyCharges": [20, 70, 110]}
EXAMPLE_RISKS = {"High risk": 0.8, "Medium risk": 0.4, "Low risk": 0.05}


def describe(feature: str, value: Any) -> str:
    """Write a feature and its value with the right unit."""
    unit = {"tenure": " months", "MonthlyCharges": " dollars"}.get(feature, "")
    if feature == "tenure" and value == 1:
        unit = " month"
    return f"{feature}: {value}{unit}"


def tree_contributions(model: Pipeline, data: pd.DataFrame) -> pd.DataFrame:
    """Return SHAP values of a tree-based model, per original feature."""
    encoded = model.named_steps["preprocessor"].transform(data)
    values = shap.TreeExplainer(model.named_steps["classifier"]).shap_values(encoded)
    effects = pd.DataFrame(values, index=data.index, columns=encoded.columns)
    features = original_features(encoded.columns, data.columns)
    return effects.T.groupby(features, sort=False).sum().T


def compare_models(ours: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """Compare which features two models rely on and whether they pull the same way."""
    table = pd.DataFrame(
        {
            "importance": ours.abs().mean(),
            "second_importance": other.abs().mean(),
        }
    )
    # A feature without any effect has no direction to compare
    active = [name for name in ours if ours[name].std() > 0 and name in other]
    table["agreement"] = ours[active].corrwith(other[active])
    return table.sort_values("importance", ascending=False)


def effects_of_values(explainer: LinearExplainer, customer: pd.DataFrame) -> pd.Series:
    """Return the effect of each value of each feature.

    In a linear model, the effect of a feature depends only on its own value. So it
    is enough to change one feature of one customer at a time.
    """
    effects = {}
    for feature, values in {**NUMERIC_EXAMPLES, **CLEAN_CATEGORIES}.items():
        customers = pd.concat([customer] * len(values), ignore_index=True)
        customers[feature] = list(values)
        contributions = explainer.contributions(customers)[feature]
        for value, effect in zip(values, contributions, strict=True):
            effects[describe(feature, value)] = effect
    return pd.Series(effects)


def plot_importance(importance: pd.Series, folder: Path) -> None:
    """Show the most important features."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    draw_importance(ax, importance.head(10))
    ax.set_xlabel("Average size of the effect on the churn risk (log-odds)")
    save_figure(
        fig,
        "Tenure, contract and internet service matter most",
        folder / "telco_feature_importance.png",
    )


def plot_summary(
    explainer: LinearExplainer, data: pd.DataFrame, folder: Path
) -> None:
    """Draw the SHAP summary plot, with one dot per customer and column."""
    encoded, effects = explainer.encoded_contributions(data)
    explanation = shap.Explanation(
        values=effects.to_numpy(),
        data=encoded.to_numpy(),
        feature_names=[name.replace("_", ": ") for name in encoded.columns],
    )
    fig, ax = plt.subplots()
    shap.plots.beeswarm(
        explanation,
        ax=ax,
        max_display=13,
        color=BLUES,
        group_remaining_features=False,
        plot_size=None,
        show=False,
    )
    fig.set_size_inches(9, 6)
    ax.set_xlabel("Effect compared with the average customer (log-odds)")
    save_figure(fig, "How each customer is affected", folder / "telco_shap_summary.png")


def plot_effects(effects: pd.Series, folder: Path) -> None:
    """Show what raises and what lowers the risk."""
    strongest = effects[effects.abs().nlargest(18).index].sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 6.5))
    draw_effects(ax, strongest)
    ax.set_xlabel("Effect compared with the average customer (log-odds)")
    ax.legend(loc="lower right")
    save_figure(
        fig,
        "What raises and lowers the churn risk",
        folder / "telco_feature_effects.png",
    )


def example_customers(
    explainer: LinearExplainer, model: Pipeline, data: pd.DataFrame
) -> list[list[str]]:
    """Explain one customer with a high, a medium and a low risk."""
    risk = model.predict_proba(data)[:, 1]
    rows = []
    for label, target in EXAMPLE_RISKS.items():
        customer = data.iloc[[np.abs(risk - target).argmin()]]
        reasons = explainer.top_reasons(customer, n_reasons=4)[0]
        rows.append(
            [
                label,
                f"{model.predict_proba(customer)[0, 1]:.0%}",
                *(
                    ", ".join(
                        describe(reason.feature, reason.value)
                        for reason in reasons
                        if (reason.effect > 0) == raises
                    )
                    or "-"
                    for raises in (True, False)
                ),
            ]
        )
    return rows


def build_report(
    comparison: pd.DataFrame, effects: pd.Series, examples: list[list[str]]
) -> str:
    """Write up what drives the predictions."""
    unused = comparison.index[comparison["importance"] < 0.005]
    agreement = comparison["agreement"].dropna()
    return "\n".join(
        [
            "# Why the Telco model predicts churn",
            "",
            "Generated by `python -m scripts.explain_telco_model`. Do not edit by "
            "hand.",
            "",
            "## How to read this",
            "",
            "SHAP values split each prediction into one part per feature. A part above "
            "0 raises the churn risk compared with the average customer, and a part "
            "below 0 lowers it. The parts are in log-odds: +0.7 about doubles the "
            "odds of churning, and -0.7 about halves them. The model learned from the "
            "training set, and the results are for the customers in the validation "
            "set.",
            "",
            "**These are reasons for the prediction, not causes of churn.** The model "
            "only knows which customers left, not why.",
            "",
            "## Most important features",
            "",
            "![Importance](figures/telco_feature_importance.png)",
            "",
            *markdown_table(
                [
                    "Feature",
                    f"Average effect, {FINAL_MODEL.lower()}",
                    f"Average effect, {SECOND_OPINION}",
                    "Agreement between the two",
                ],
                [
                    [
                        str(feature),
                        "-" if np.isnan(row.importance) else f"{row.importance:.2f}",
                        f"{row.second_importance:.2f}",
                        "-" if np.isnan(row.agreement) else f"{row.agreement:.2f}",
                    ]
                    for feature, row in comparison.iterrows()
                ],
            ),
            "",
            "Agreement is the correlation between the effects in both models: 1 means "
            "that they raise and lower the risk for the same customers. It is above "
            f"0.9 for {(agreement > 0.9).sum()} of the {len(agreement)} features that "
            "can be compared, although the models work very differently. That makes "
            "these explanations more trustworthy.",
            "",
            "The final model makes almost no use of "
            f"{' and '.join(f'`{name}`' for name in unused)}, and it does not receive "
            "`TotalCharges`.",
            "",
            "## What raises and lowers the risk",
            "",
            "![Effects](figures/telco_feature_effects.png)",
            "",
            "In the summary plot, every dot is a customer. Dark dots have a high "
            "value or belong to the named group. Dots on the right have a raised risk "
            "because of this feature.",
            "",
            "![Summary](figures/telco_shap_summary.png)",
            "",
            "## Three example customers",
            "",
            *markdown_table(
                ["Customer", "Predicted risk", "Raises the risk", "Lowers the risk"],
                examples,
            ),
            "",
            "Only the four strongest reasons per customer are shown.",
            "",
            "## Ideas for keeping customers",
            "",
            "- **Look after new customers.** The first month adds "
            f"{effects['tenure: 1 month']:+.2f}, more than anything else.",
            "- **Offer longer contracts.** A monthly contract adds "
            f"{effects['Contract: Month-to-month']:+.2f}, and a two-year contract "
            f"{effects['Contract: Two year']:+.2f}.",
            "- **Find out why fiber customers leave.** They have the highest risk of "
            "the three internet types. The data cannot tell whether price, quality or "
            "something else is behind it.",
            "- **Try security and support add-ons.** Customers who have them leave "
            "less often.",
            "",
            "Each idea needs a test with a control group. Customers who choose a "
            "two-year contract may simply be the ones who planned to stay.",
            "",
            "## Limits",
            "",
            "- **The bill and the services overlap.** `MonthlyCharges` follows almost "
            "completely from the services a customer has. How the model splits the "
            "effect between them is partly arbitrary, so read them together.",
            "- **Every customer without phone service has DSL.** So the effect of "
            "`PhoneService: No` only says something about DSL customers. Those without "
            "a phone churn more often than those with one.",
            "- **Reasons are relative.** They compare a customer with the average "
            "customer, not with the same customer in the past.",
        ]
    ) + "\n"


def main() -> int:
    """Explain the model, save the results and return the exit code."""
    config = load_config()
    setup_logging(config["logging"]["level"])
    seed = config["random_seed"]

    folder = resolve_path(config["datasets"]["telco"]["processed_dir"])
    try:
        train = pd.read_parquet(folder / "train.parquet")
        validation = pd.read_parquet(folder / "validation.parquet")
    except FileNotFoundError as error:
        logger.error("%s. Run scripts.prepare_telco first.", error)
        return 1

    logger.info("Training both models")
    model = build_tuned_model(FINAL_MODEL, seed).fit(train, train[TARGET_COLUMN])
    second = build_tuned_model(SECOND_OPINION, seed).fit(train, train[TARGET_COLUMN])

    logger.info("Computing SHAP values")
    explainer = LinearExplainer(model, train)
    comparison = compare_models(
        explainer.contributions(validation), tree_contributions(second, validation)
    )
    effects = effects_of_values(explainer, train.iloc[[0]])
    comparison.round(4).to_csv(
        resolve_path(config["paths"]["metrics"]) / "telco_feature_importance.csv",
        index_label="feature",
    )

    apply_chart_style()
    figures = resolve_path(config["paths"]["figures"])
    plot_importance(comparison["importance"], figures)
    plot_effects(effects, figures)
    plot_summary(explainer, validation, figures)

    report_path = resolve_path(config["paths"]["reports"]) / "telco_explanations.md"
    report_path.write_text(
        build_report(
            comparison, effects, example_customers(explainer, model, validation)
        ),
        encoding="utf-8",
    )
    logger.info("Report saved to %s", report_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
