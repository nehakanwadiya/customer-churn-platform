"""KKBox: train the final model, test it once and save a new version.

Run from the project root with the virtual environment active, after
scripts.tune_kkbox_models:

    python -m scripts.train_kkbox

This is the only script that uses the test month. Saves the model to models/kkbox/,
records the run in MLflow and writes reports/kkbox_final_model.md. Takes about 5
minutes.
"""

import logging
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from monitoring.kkbox import build_kkbox_reference
from src.data.kkbox import TARGET_COLUMN, USER_ID, kkbox_files
from src.data.kkbox_months import KKBoxMonths, kkbox_months, load_months
from src.evaluation.diagnostics import calibration_table, share_of_churners_found
from src.evaluation.metrics import churn_metrics, compare_pr_auc
from src.features.kkbox_features import FEATURES
from src.models.kkbox_models import FINAL_MODEL, build_tuned_model
from src.models.kkbox_predictor import (
    KKBoxPredictor,
    kkbox_model_folder,
    load_kkbox_predictor,
)
from src.models.model_store import list_versions, read_metadata, save_model
from src.models.retention import RetentionOffer
from src.models.risk_levels import RISK_LEVELS
from src.models.telco_training import current_commit
from src.utils.config import load_config, resolve_path
from src.utils.logger import setup_logging
from src.utils.markdown import markdown_table
from src.utils.plotting import apply_chart_style, draw_calibration, save_figure
from src.utils.tracking import log_final_model, start_experiment

logger = logging.getLogger(__name__)

METRIC_NAMES = {
    "pr_auc": "PR-AUC",
    "roc_auc": "ROC-AUC",
    "brier": "Brier",
    "precision": "Precision",
    "recall": "Recall",
}
CONTACTED_SHARES = (0.01, 0.05, 0.1)
EXPLAINED_USERS = 50_000  # Enough for stable averages


def compare_with_official_labels(
    test: pd.DataFrame, risks: np.ndarray, official: pd.DataFrame
) -> dict[str, float]:
    """Score the same predictions against the labels that KKBox published."""
    shared = test[[USER_ID, TARGET_COLUMN]].assign(risk=risks)
    shared = shared.merge(official, on=USER_ID, suffixes=("", "_official"))
    theirs = shared[f"{TARGET_COLUMN}_official"]
    # Users whom KKBox marks as churned although they bought again within 30 days
    correct = ~((theirs == 1) & (shared[TARGET_COLUMN] == 0))
    return {
        "users": len(shared),
        "ours": churn_metrics(shared[TARGET_COLUMN], shared["risk"])["pr_auc"],
        "official": churn_metrics(theirs, shared["risk"])["pr_auc"],
        "official_corrected": churn_metrics(theirs[correct], shared["risk"][correct])[
            "pr_auc"
        ],
    }


def risk_level_results(
    scores: pd.DataFrame, churned: pd.Series
) -> list[dict[str, Any]]:
    """Return how many users in each risk level really churned."""
    results = []
    for name, _ in RISK_LEVELS:
        chosen = (scores["risk_level"] == name).to_numpy()
        results.append(
            {
                "level": name,
                "customers": int(chosen.sum()),
                "churn_rate": round(float(churned[chosen].mean()), 4),
                "share_of_churners": round(
                    float(churned[chosen].sum() / churned.sum()), 4
                ),
            }
        )
    return results


def benefits_per_1000(
    predictor: KKBoxPredictor,
    offer: RetentionOffer,
    test: pd.DataFrame,
    contact: pd.Series,
) -> dict[str, float]:
    """Return the net benefit of our decisions, and of contacting everyone."""
    price = predictor.monthly_price(test).to_numpy()
    churned = test[TARGET_COLUMN].to_numpy()
    choices = {"ours": contact.to_numpy(), "everyone": np.ones(len(test), dtype=bool)}
    return {
        name: float(offer.realized_benefit(chosen, churned, price).mean() * 1000)
        for name, chosen in choices.items()
    }


def plot_calibration(calibration: pd.DataFrame, path: Path) -> None:
    """Draw how realistic the predicted risks are."""
    fig, ax = plt.subplots(figsize=(6, 6))
    draw_calibration(ax, calibration)
    ax.set(xlabel="Predicted risk", ylabel="Really churned")
    ax.legend(loc="upper left")
    save_figure(fig, "Predicted and real churn in the test month", path)


def describe_level(level: str) -> str:
    """Return a risk level with its limit, for example 'High (50% or more)'."""
    minimum = dict(RISK_LEVELS)[level]
    if minimum > 0:
        return f"{level} ({minimum:.0%} or more)"
    return f"{level} (below {RISK_LEVELS[-2][1]:.0%})"


def describe_earlier_tests(earlier: list[dict[str, Any]]) -> list[str]:
    """Be open about it if the test month was already used for other versions."""
    if not earlier:
        return []
    return [
        "",
        "## Earlier versions on the same test month",
        "",
        *markdown_table(
            ["Version", "Training rows", "Churn in training", "PR-AUC", "ROC-AUC"],
            [
                [
                    version["version"],
                    f"{version['training_rows']:,}",
                    f"{version['training_churn_rate']:.1%}",
                    f"{version['test_metrics']['pr_auc']:.3f}",
                    f"{version['test_metrics']['roc_auc']:.3f}",
                ]
                for version in earlier
            ],
        ),
        "",
        "So this is not the first look at the test month. If an earlier result led to "
        "a change, the new result can be slightly too good. The reasons for a new "
        "version are in `docs/kkbox.md`.",
    ]


def build_report(
    metadata: dict[str, Any],
    expected: pd.Series,
    test: pd.DataFrame,
    scores: pd.DataFrame,
    official: dict[str, float],
    benefits: dict[str, float],
    months: KKBoxMonths,
    earlier: list[dict[str, Any]],
) -> str:
    """Write up the final test."""
    churned = test[TARGET_COLUMN]
    risks = scores["churn_risk"]
    low, high = metadata["test_ranges"]["pr_auc"]
    manual = test["auto_renew"] == 0
    contact = scores["contact"]
    learned = " to ".join(
        f"{month:%B %Y}"
        for month in (months.final_training[0], months.final_training[-1])
    )

    return "\n".join(
        [
            "# Final KKBox model",
            "",
            "Generated by `python -m scripts.train_kkbox`. Do not edit by hand.",
            "",
            f"{metadata['model']}, trained on {metadata['training_rows']:,} rows from "
            f"{learned} and tested on the {len(test):,} users of "
            f"{months.test:%B %Y}. No model learned from this month, and it was not "
            "used to choose the algorithm or its settings.",
            "",
            "## Test results",
            "",
            *markdown_table(
                ["Metric", f"{months.validation:%B %Y}", f"Test, {months.test:%B %Y}"],
                [
                    [
                        label,
                        f"{expected[name]:.3f}",
                        f"{metadata['test_metrics'][name]:.3f}",
                    ]
                    for name, label in METRIC_NAMES.items()
                ],
            ),
            "",
            f"The 95% range of the PR-AUC is {low:.3f} to {high:.3f}. Guessing would "
            f"reach {churned.mean():.3f}. Precision and recall count users with a "
            "risk of 50% or more as predicted churners.",
            *describe_earlier_tests(earlier),
            "",
            f"The average predicted risk is {risks.mean():.1%}, and "
            f"{churned.mean():.1%} of the users really churned.",
            "",
            "![Calibration](figures/kkbox_calibration.png)",
            "",
            "## Risk levels",
            "",
            *markdown_table(
                ["Risk level", "Users", "Really churned", "Share of all churners"],
                [
                    [
                        describe_level(row["level"]),
                        f"{row['customers']:,}",
                        f"{row['churn_rate']:.1%}",
                        f"{row['share_of_churners']:.0%}",
                    ]
                    for row in metadata["test_risk_levels"]
                ],
            ),
            "",
            *(
                f"- The {share:.0%} of users with the highest risk include "
                f"{share_of_churners_found(churned, risks, share):.0%} of the churners."
                for share in CONTACTED_SHARES
            ),
            "",
            "## By automatic renewal",
            "",
            *markdown_table(
                ["Automatic renewal", "Users", "Churned", "PR-AUC"],
                [
                    [
                        name,
                        f"{group.sum():,}",
                        f"{churned[group].mean():.1%}",
                        f"{churn_metrics(churned[group], risks[group])['pr_auc']:.3f}",
                    ]
                    for name, group in (("Off", manual), ("On", ~manual))
                ],
            ),
            "",
            "## Second opinion: KKBox's own labels",
            "",
            f"{official['users']:,} of the test users are also in KKBox's train.csv. "
            f"On them, the same predictions reach a PR-AUC of {official['ours']:.3f} "
            f"with our labels and {official['official']:.3f} with KKBox's. Without the "
            "users whom KKBox marks as churned although they bought again within 30 "
            f"days, it is {official['official_corrected']:.3f}.",
            "",
            "## Decisions",
            "",
            "We contact users when the expected benefit of an offer is above 0. This "
            f"contacts {contact.mean():.1%} of the users and reaches "
            f"{churned[contact].sum() / churned.sum():.0%} of the churners. The net "
            f"benefit is {benefits['ours']:,.0f} Taiwan dollars per 1,000 users, "
            f"compared with {benefits['everyone']:,.0f} for contacting everyone. These "
            "amounts depend on the assumptions about the offer in "
            "`configs/config.yaml`.",
        ]
    ) + "\n"


def main() -> int:
    """Train, test and save the final model, and return the exit code."""
    config = load_config()
    setup_logging(config["logging"]["level"])
    seed, kkbox = config["random_seed"], config["datasets"]["kkbox"]
    offer = RetentionOffer(**kkbox["retention_offer"])
    files, months = kkbox_files(config), kkbox_months(config)
    metrics_folder = resolve_path(config["paths"]["metrics"])
    try:
        training = load_months(files, months.final_training, known_only=True)
        test = load_months(files, [months.test])
        tuning = pd.read_csv(metrics_folder / "kkbox_tuning.csv", index_col="model")
        # Tuning kept the better settings, so this is the score of the final model
        same_model = tuning[tuning.index.str.startswith(FINAL_MODEL)]
        expected = same_model.loc[same_model["pr_auc"].idxmax()]
    except FileNotFoundError as error:
        logger.error("%s. Run scripts.tune_kkbox_models first.", error)
        return 1

    logger.info("Training %s on %s rows", FINAL_MODEL, f"{len(training):,}")
    columns = list(FEATURES)
    model = build_tuned_model(FINAL_MODEL, seed)
    model.fit(training[columns], training[TARGET_COLUMN])
    predictor = KKBoxPredictor(model, offer, kkbox["usual_monthly_price"])

    logger.info("Testing on %s users", f"{len(test):,}")
    churned = test[TARGET_COLUMN]
    scores = predictor.score(test)
    risks = scores["churn_risk"]
    ranges = compare_pr_auc(churned, {"final": risks}, "final", seed).loc["final"]
    metadata = {
        "model": FINAL_MODEL,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": current_commit(),
        "python_version": platform.python_version(),
        "training_months": [f"{month:%Y-%m}" for month in months.final_training],
        "test_month": f"{months.test:%Y-%m}",
        "training_rows": len(training),
        "training_churn_rate": round(float(training[TARGET_COLUMN].mean()), 4),
        "test_churn_rate": round(float(churned.mean()), 4),
        "seed": seed,
        "settings": build_settings(model),
        "test_metrics": {
            name: round(float(value), 4)
            for name, value in churn_metrics(churned, risks).items()
        },
        "test_ranges": {
            "pr_auc": [round(float(ranges[side]), 4) for side in ("low", "high")]
        },
        "test_risk_levels": risk_level_results(scores, churned),
    }
    logger.info("    PR-AUC %.3f", metadata["test_metrics"]["pr_auc"])

    logger.info("Explaining the model")
    sample = test.sample(min(EXPLAINED_USERS, len(test)), random_state=seed)
    importance = predictor.contributions(sample).abs().mean()
    importance = importance.sort_values(ascending=False)
    metadata["importance"] = importance.round(4).to_dict()

    logger.info("Summarizing the training users for monitoring")
    reference = build_kkbox_reference(training, predictor.score(training)["churn_risk"])
    folder = kkbox_model_folder(config)
    earlier = [read_metadata(folder, version) for version in list_versions(folder)]
    earlier = [old for old in earlier if old["test_month"] == metadata["test_month"]]
    version = save_model(folder, {"model": model, "reference": reference}, metadata)
    # The saved file must give the same predictions as the model in memory
    reloaded = load_kkbox_predictor(config, version)
    if not np.allclose(reloaded.score(sample)["churn_risk"], risks[sample.index]):
        raise RuntimeError("The saved model gives different predictions")
    logger.info("Saved version %s", version)
    start_experiment(resolve_path(config["mlflow"]["database"]), "kkbox-final-model")
    log_final_model(version, metadata)

    apply_chart_style()
    plot_calibration(
        calibration_table(churned, risks, n_groups=20),
        resolve_path(config["paths"]["figures"]) / "kkbox_calibration.png",
    )
    official = compare_with_official_labels(
        test, risks.to_numpy(), pd.read_parquet(files.parquet("train"))
    )
    report_path = resolve_path(config["paths"]["reports"]) / "kkbox_final_model.md"
    report_path.write_text(
        build_report(
            metadata,
            expected,
            test,
            scores,
            official,
            benefits_per_1000(predictor, offer, test, scores["contact"]),
            months,
            earlier,
        ),
        encoding="utf-8",
    )
    logger.info("Report saved to %s", report_path)
    return 0


def build_settings(model: Any) -> dict[str, Any]:
    """Return the settings that differ from the library's defaults."""
    classifier = model.named_steps["classifier"]
    defaults = type(classifier)().get_params()
    return {
        name: value
        for name, value in classifier.get_params().items()
        if defaults.get(name) != value
    }


if __name__ == "__main__":
    sys.exit(main())
