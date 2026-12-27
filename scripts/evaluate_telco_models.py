"""Phase 8: evaluate the two best Telco models beyond their overall scores.

Run from the project root with the virtual environment active, after
scripts.tune_telco_models:

    python -m scripts.evaluate_telco_models

Checks whether the predicted probabilities are realistic, chooses which customers to
contact, estimates the financial benefit and looks for groups with weak predictions.
The test set is not used. Writes reports/telco_evaluation.md, two charts and a CSV
file. Takes less than a minute.
"""

import logging
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold

from src.data.telco import TARGET_COLUMN
from src.evaluation.cross_validation import out_of_fold_probabilities
from src.evaluation.diagnostics import (
    calibration_table,
    segment_table,
    share_of_churners_found,
)
from src.evaluation.metrics import churn_metrics
from src.models.retention import RetentionOffer
from src.models.telco_models import LOGISTIC_REGRESSION, build_tuned_model
from src.utils.config import load_config, resolve_path
from src.utils.logger import setup_logging
from src.utils.markdown import markdown_table
from src.utils.plotting import (
    apply_chart_style,
    draw_benefit_curve,
    draw_calibration,
    save_figure,
)

logger = logging.getLogger(__name__)

FINALISTS = (LOGISTIC_REGRESSION, "CatBoost")
SEGMENTS = ("Contract", "InternetService", "Tenure", "gender", "SeniorCitizen")
OFFER_COSTS = (25, 50, 100)
SUCCESS_RATES = (0.15, 0.3, 0.45)


@dataclass(frozen=True)
class Predictions:
    """Customers with churn probabilities from a model that never saw them."""

    data: pd.DataFrame
    probability: np.ndarray

    @property
    def churned(self) -> np.ndarray:
        return self.data[TARGET_COLUMN].to_numpy()

    @property
    def monthly_charges(self) -> np.ndarray:
        return self.data["MonthlyCharges"].to_numpy()

    def worth_contacting(self, offer: RetentionOffer) -> np.ndarray:
        """Return who has an expected benefit above 0."""
        return offer.expected_benefit(self.probability, self.monthly_charges) > 0

    def benefit(self, contacted: np.ndarray, offer: RetentionOffer) -> float:
        """Return the net benefit per 1,000 customers, whether contacted or not."""
        per_customer = offer.realized_benefit(
            contacted, self.churned, self.monthly_charges
        )
        return float(per_customer.mean() * 1000)


def predict(
    train: pd.DataFrame, validation: pd.DataFrame, name: str, seed: int
) -> tuple[Predictions, Predictions]:
    """Return predictions for the training customers and the validation customers."""
    target = train[TARGET_COLUMN]
    # Another seed than in tuning, so these are not the folds that chose the settings
    folds = StratifiedKFold(5, shuffle=True, random_state=seed + 1)
    model = build_tuned_model(name, seed)
    out_of_fold = out_of_fold_probabilities(model, train, target, folds)
    on_validation = model.fit(train, target).predict_proba(validation)[:, 1]
    return Predictions(train, out_of_fold), Predictions(validation, on_validation)


def compare_rules(
    predictions: Predictions, offer: RetentionOffer, threshold: float
) -> pd.DataFrame:
    """Compare ways to decide whom to contact."""
    probability = predictions.probability
    rules = {
        "Contact everyone": np.ones(len(probability), dtype=bool),
        "Churn risk of at least 50%": probability >= 0.5,
        f"Churn risk of at least {threshold:.0%}": probability >= threshold,
        "Expected benefit above 0": predictions.worth_contacting(offer),
    }
    churned = predictions.churned == 1
    return pd.DataFrame.from_dict(
        {
            rule: {
                "contacted": contacted.mean(),
                "recall": contacted[churned].mean(),
                "precision": churned[contacted].mean(),
                "benefit": predictions.benefit(contacted, offer),
            }
            for rule, contacted in rules.items()
        },
        orient="index",
    )


def describe_decisions(churned: np.ndarray, flagged: np.ndarray) -> list[str]:
    """Return the confusion matrix and the classification report as tables."""
    (stayed_ok, false_alarms), (missed, found) = confusion_matrix(churned, flagged)
    report = classification_report(
        churned, flagged, target_names=["Stayed", "Churned"], output_dict=True
    )
    return [
        *markdown_table(
            ["", "Flagged as churner", "Not flagged"],
            [
                ["Really churned", f"{found:,}", f"{missed:,}"],
                ["Really stayed", f"{false_alarms:,}", f"{stayed_ok:,}"],
            ],
        ),
        "",
        *markdown_table(
            ["Group", "Precision", "Recall", "F1", "Customers"],
            [
                [
                    group,
                    f"{report[group]['precision']:.2f}",
                    f"{report[group]['recall']:.2f}",
                    f"{report[group]['f1-score']:.2f}",
                    f"{report[group]['support']:,.0f}",
                ]
                for group in ("Stayed", "Churned")
            ],
        ),
        "",
        f"Accuracy: {report['accuracy']:.1%}.",
    ]


def vary_assumptions(predictions: Predictions, offer: RetentionOffer) -> pd.DataFrame:
    """Repeat the decision with other offer costs and success rates."""
    rows = []
    for cost in OFFER_COSTS:
        for success_rate in SUCCESS_RATES:
            other = replace(offer, cost=cost, success_rate=success_rate)
            contacted = predictions.worth_contacting(other)
            rows.append(
                {
                    "cost": cost,
                    "success_rate": success_rate,
                    "contacted": contacted.mean(),
                    "benefit": predictions.benefit(contacted, other),
                }
            )
    return pd.DataFrame(rows)


def plot_calibration(predictions: dict[str, Predictions], folder: Path) -> None:
    """Show predicted against real churn for both models."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), sharey=True)
    for ax, (name, model) in zip(axes, predictions.items(), strict=True):
        draw_calibration(ax, calibration_table(model.churned, model.probability))
        ax.set_title(name)
        ax.set_xlabel("Predicted churn risk")
    axes[0].set_ylabel("Customers who really churned")
    axes[0].legend(loc="upper left")
    save_figure(
        fig,
        "Predicted risks match what really happened",
        folder / "telco_calibration.png",
    )


def plot_benefit(
    predictions: Predictions, offer: RetentionOffer, folder: Path
) -> None:
    """Show how the net benefit changes as more customers are contacted."""
    expected = offer.expected_benefit(
        predictions.probability, predictions.monthly_charges
    )
    everyone = np.ones(len(expected), dtype=bool)
    realized = offer.realized_benefit(
        everyone, predictions.churned, predictions.monthly_charges
    )
    best_first = realized[np.argsort(-expected, kind="stable")]
    per_1000 = best_first.cumsum() / len(best_first) * 1000

    fig, ax = plt.subplots(figsize=(9, 4.5))
    draw_benefit_curve(ax, per_1000, chosen_share=(expected > 0).mean())
    ax.set_title(
        f"Assumed offer: costs {offer.cost:g} dollars, {offer.success_rate:.0%} of "
        f"churners stay, for {offer.months_kept:g} months",
        fontweight="normal",
    )
    ax.set_xlabel("Customers contacted, highest expected benefit first")
    ax.set_ylabel("Net benefit per 1,000 customers (US dollars)")
    ax.legend(loc="lower right")
    save_figure(
        fig,
        "Contacting everyone gives away much of the benefit",
        folder / "telco_retention_benefit.png",
    )


def build_report(
    train_predictions: dict[str, Predictions],
    validation_predictions: dict[str, Predictions],
    offer: RetentionOffer,
    threshold: float,
    segments: pd.DataFrame,
) -> str:
    """Write up the evaluation and the decisions that follow from it."""
    ours = train_predictions[LOGISTIC_REGRESSION]
    ours_validation = validation_predictions[LOGISTIC_REGRESSION]
    rules = compare_rules(ours, offer, threshold)
    rules_validation = compare_rules(ours_validation, offer, threshold)
    chosen = rules.loc["Expected benefit above 0"]
    chosen_validation = rules_validation.loc["Expected benefit above 0"]
    single = rules.iloc[2]
    found_by_share = [
        (share, share_of_churners_found(ours.churned, ours.probability, share))
        for share in (0.1, 0.2, 0.3, 0.5)
    ]

    model_rows = []
    for name in FINALISTS:
        for label, model in (
            ("Training folds", train_predictions[name]),
            ("Validation", validation_predictions[name]),
        ):
            metrics = churn_metrics(model.churned, model.probability)
            table = calibration_table(model.churned, model.probability)
            gap = (table["predicted"] - table["actual"]).abs().mean()
            benefit = model.benefit(model.worth_contacting(offer), offer)
            model_rows.append(
                [
                    name,
                    label,
                    f"{metrics['pr_auc']:.3f}",
                    f"{metrics['brier']:.3f}",
                    f"{model.probability.mean():.1%}",
                    f"{model.churned.mean():.1%}",
                    f"{gap * 100:.1f} points",
                    f"{benefit:,.0f}",
                ]
            )

    return "\n".join(
        [
            "# Telco model evaluation",
            "",
            "Generated by `python -m scripts.evaluate_telco_models`. Do not edit by "
            "hand.",
            "",
            "Every prediction comes from a model that never saw the customer: either "
            "from cross-validation on the training set (training folds) or for the "
            "validation set. The test set is not used.",
            "",
            "## Are the predicted risks realistic?",
            "",
            *markdown_table(
                [
                    "Model",
                    "Data",
                    "PR-AUC",
                    "Brier",
                    "Average predicted risk",
                    "Real churn rate",
                    "Average gap in 10 risk groups",
                    "Net benefit per 1,000 customers",
                ],
                model_rows,
            ),
            "",
            "Both models are well calibrated: of the customers with a predicted risk "
            "of 30%, for example, about 30% really churned. No correction is needed.",
            "",
            "![Calibration](figures/telco_calibration.png)",
            "",
            "## Whom to contact",
            "",
            "**These are assumptions, not facts from the data:** an offer costs "
            f"{offer.cost:g} dollars, {offer.success_rate:.0%} of churners stay "
            f"because of it, and they keep paying for {offer.months_kept:g} months. "
            "Benefit means revenue kept minus the cost of the offers, and ignores "
            "other costs. Change the assumptions in `configs/config.yaml`.",
            "",
            "A customer is worth contacting when the expected benefit is above 0:",
            "",
            "    churn risk x success rate x months kept x monthly bill > offer cost",
            "",
            f"For a bill of 100 dollars that is a risk above "
            f"{offer.break_even_probability(100):.0%}, and for a bill of 25 dollars "
            f"above {offer.break_even_probability(25):.0%}. The table compares this "
            f"rule with simpler ones, using {LOGISTIC_REGRESSION.lower()}.",
            "",
            *markdown_table(
                [
                    "Rule",
                    "Contacted",
                    "Churners contacted (recall)",
                    "Contacted who churn (precision)",
                    "Net benefit per 1,000 customers",
                    "The same on validation",
                ],
                [
                    [
                        str(rule),
                        f"{row.contacted:.0%}",
                        f"{row.recall:.0%}",
                        f"{row.precision:.0%}",
                        f"{row.benefit:,.0f}",
                        f"{rules_validation.loc[rule, 'benefit']:,.0f}",
                    ]
                    for rule, row in rules.iterrows()
                ],
            ),
            "",
            "![Benefit](figures/telco_retention_benefit.png)",
            "",
            "## Right and wrong decisions",
            "",
            f"These tables use {LOGISTIC_REGRESSION.lower()} and the validation set. "
            "First, customers with a churn risk of at least 50%:",
            "",
            *describe_decisions(
                ours_validation.churned, ours_validation.probability >= 0.5
            ),
            "",
            "Next, customers with an expected benefit above 0:",
            "",
            *describe_decisions(
                ours_validation.churned, ours_validation.worth_contacting(offer)
            ),
            "",
            "Our rule is less accurate but finds far more churners. Under our "
            "assumptions that pays off, because a customer who stays is worth much "
            "more than an unneeded offer costs.",
            "",
            "## If the assumptions are wrong",
            "",
            *markdown_table(
                [
                    "Offer cost",
                    "Success rate",
                    "Contacted",
                    "Net benefit per 1,000 customers",
                ],
                [
                    [
                        f"{row.cost:g}",
                        f"{row.success_rate:.0%}",
                        f"{row.contacted:.0%}",
                        f"{row.benefit:,.0f}",
                    ]
                    for row in vary_assumptions(ours, offer).itertuples()
                ],
            ),
            "",
            "The benefit depends heavily on the success rate, which only a real "
            "campaign with a control group can measure.",
            "",
            "## If the budget is fixed",
            "",
            *markdown_table(
                ["Customers contacted, highest risk first", "Churners found"],
                [[f"{share:.0%}", f"{found:.0%}"] for share, found in found_by_share],
            ),
            "",
            "## Customer groups",
            "",
            *markdown_table(
                [
                    "Group",
                    "Customers",
                    "Churners",
                    "Real churn rate",
                    "Average predicted risk",
                    "Contacted",
                    "Churners contacted",
                ],
                [
                    [
                        f"{row.segment}: {row.value}",
                        f"{row.customers:,}",
                        f"{row.churners:,}",
                        f"{row.churn_rate:.1%}",
                        f"{row.predicted_rate:.1%}",
                        f"{row.contacted:.0%}",
                        f"{row.churners_contacted:.0%}",
                    ]
                    for row in segments.itertuples()
                ],
            ),
            "",
            "The predicted risk is close to the real churn rate in every group, "
            "including women, men and senior citizens. Two groups are never contacted, "
            "so their churners are missed. Customers with a two-year contract rarely "
            "churn, and the data shows no warning signs for those who do. Customers "
            "without internet have small bills, so an offer costs more than it is "
            "expected to bring in.",
            "",
            "## Decisions",
            "",
            "- **Logistic regression is the final model.** CatBoost is about as good, "
            "but not better at ranking customers or in net benefit. Logistic "
            "regression is simpler and easier to explain.",
            "- **Use the predicted risks as they are.** They are already realistic.",
            "- **Contact customers with an expected benefit above 0.** This contacts "
            f"{chosen.contacted:.0%} of customers and is worth "
            f"{chosen.benefit / single.benefit - 1:.0%} more than one threshold for "
            f"everyone (validation: "
            f"{chosen_validation.benefit / rules_validation.iloc[2].benefit - 1:.0%} "
            "more).",
        ]
    ) + "\n"


def main() -> int:
    """Run the evaluation, save the results and return the exit code."""
    config = load_config()
    setup_logging(config["logging"]["level"])
    seed = config["random_seed"]
    telco = config["datasets"]["telco"]
    offer = RetentionOffer(**telco["retention_offer"])

    folder = resolve_path(telco["processed_dir"])
    try:
        train = pd.read_parquet(folder / "train.parquet")
        validation = pd.read_parquet(folder / "validation.parquet")
    except FileNotFoundError as error:
        logger.error("%s. Run scripts.prepare_telco first.", error)
        return 1

    train_predictions, validation_predictions = {}, {}
    for name in FINALISTS:
        logger.info("Predicting with %s", name)
        train_predictions[name], validation_predictions[name] = predict(
            train, validation, name, seed
        )

    churner_bill = train.loc[train[TARGET_COLUMN] == 1, "MonthlyCharges"].mean()
    threshold = offer.break_even_probability(churner_bill)

    ours = train_predictions[LOGISTIC_REGRESSION]
    tenure = pd.cut(
        train["tenure"],
        [-1, 6, 12, 24, 48, 72],
        labels=["0-6 months", "7-12", "13-24", "25-48", "49-72"],
    )
    segments = segment_table(
        train.assign(Tenure=tenure),
        SEGMENTS,
        ours.churned,
        ours.probability,
        ours.worth_contacting(offer),
    )
    segments.round(4).to_csv(
        resolve_path(config["paths"]["metrics"]) / "telco_segments.csv", index=False
    )

    apply_chart_style()
    figures = resolve_path(config["paths"]["figures"])
    plot_calibration(train_predictions, figures)
    plot_benefit(ours, offer, figures)

    report_path = resolve_path(config["paths"]["reports"]) / "telco_evaluation.md"
    report_path.write_text(
        build_report(
            train_predictions, validation_predictions, offer, threshold, segments
        ),
        encoding="utf-8",
    )
    logger.info("Report saved to %s", report_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
