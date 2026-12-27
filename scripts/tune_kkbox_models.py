"""KKBox: tune the best models with Optuna.

Run from the project root with the virtual environment active, after
scripts.compare_kkbox_models:

    python -m scripts.tune_kkbox_models

Each trial learns from a random part of the training months and is judged on the
validation month. The best settings are then compared with the starting settings on all
training rows, and the better ones are kept. The final test month is not used. Writes
configs/kkbox_tuned_settings.yaml and reports/kkbox_tuning.md, and records every trial
in MLflow. Takes about 40 minutes.
"""

import logging
import sys
import time
from typing import Any

import optuna
import pandas as pd
import yaml

from src.data.kkbox import TARGET_COLUMN, kkbox_files
from src.data.kkbox_months import KKBoxMonths, kkbox_months, load_months
from src.evaluation.metrics import churn_metrics, compare_pr_auc
from src.features.kkbox_features import FEATURES
from src.models.kkbox_models import FINAL_MODEL, TUNED_SETTINGS_PATH, build_model
from src.models.kkbox_search_spaces import TUNED_MODELS, suggest_settings
from src.models.tuning import best_settings, tune_on_later_data
from src.utils.config import load_config, resolve_path
from src.utils.logger import setup_logging
from src.utils.markdown import markdown_table
from src.utils.tracking import log_study, start_experiment

logger = logging.getLogger(__name__)

COLUMNS = list(FEATURES)


def tune(
    name: str, training: pd.DataFrame, validation: pd.DataFrame, trials: int, seed: int
) -> optuna.Study:
    """Search for the best settings of one model."""
    return tune_on_later_data(
        lambda trial: build_model(name, seed, suggest_settings(trial, name)),
        (training[COLUMNS], training[TARGET_COLUMN]),
        (validation[COLUMNS], validation[TARGET_COLUMN]),
        n_trials=trials,
        seed=seed,
    )


def compare_settings(
    settings: dict[str, dict[str, Any]],
    training: pd.DataFrame,
    validation: pd.DataFrame,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Train each model on all rows, with the starting and with the tuned settings."""
    scores, predictions = {}, {}
    for name, tuned in settings.items():
        for label, chosen in ((name, None), (f"{name}, tuned", tuned)):
            start = time.perf_counter()
            model = build_model(name, seed, chosen)
            model.fit(training[COLUMNS], training[TARGET_COLUMN])
            seconds = time.perf_counter() - start
            risks = model.predict_proba(validation[COLUMNS])[:, 1]
            predictions[label] = risks
            scores[label] = churn_metrics(validation[TARGET_COLUMN], risks) | {
                "training_seconds": seconds
            }
            logger.info("    %-20s PR-AUC %.4f", label, scores[label]["pr_auc"])
    return pd.DataFrame.from_dict(scores, orient="index"), predictions


def choose_settings(
    settings: dict[str, dict[str, Any]], scores: pd.DataFrame
) -> dict[str, dict[str, Any]]:
    """Keep tuned settings only if they are better on all rows.

    Otherwise the settings are empty, which means the starting settings.
    """
    pr_auc = scores["pr_auc"]
    return {
        name: tuned if pr_auc[f"{name}, tuned"] > pr_auc[name] else {}
        for name, tuned in settings.items()
    }


def describe_decision(
    chosen: dict[str, dict[str, Any]], scores: pd.DataFrame
) -> list[str]:
    """Say which settings and which model are used from now on."""
    lines = []
    for name, settings in chosen.items():
        kept, other = "tuned", "starting"
        if not settings:
            kept, other = other, kept
        lines.append(f"- {name}: the {kept} settings are better than the {other} ones.")
    if not all(chosen.values()):
        lines += [
            "",
            "Settings that are best for a part of the rows are not always best for all "
            "rows. That is why this last comparison matters.",
        ]
    best = scores["pr_auc"].idxmax()
    names = [FINAL_MODEL, f"{FINAL_MODEL}, tuned"]
    final = scores.loc[names, "pr_auc"].idxmax()
    text = f"The final model is **{final}**."
    if final != best:
        gap = scores.loc[best, "pr_auc"] - scores.loc[final, "pr_auc"]
        times = scores.loc[best, "training_seconds"]
        times /= scores.loc[final, "training_seconds"]
        text += (
            f" {best} has a PR-AUC that is {gap:.4f} higher, which makes no practical "
            f"difference, but its training takes {times:.0f} times as long."
        )
    return [*lines, "", text]


def build_report(
    settings: dict[str, dict[str, Any]],
    chosen: dict[str, dict[str, Any]],
    scores: pd.DataFrame,
    ranges: pd.DataFrame,
    months: KKBoxMonths,
    trials: int,
    rows: int,
) -> str:
    """Write up the tuning."""
    ranked = scores.sort_values("pr_auc", ascending=False)
    best = ranked.index[0]

    def gain(name: str) -> str:
        if name == best:
            return "-"
        row = ranges.loc[name]
        return f"{row.gain:+.4f} ({row.gain_low:+.4f} to {row.gain_high:+.4f})"

    return "\n".join(
        [
            "# KKBox tuning",
            "",
            "Generated by `python -m scripts.tune_kkbox_models`. Do not edit by hand.",
            "",
            f"Optuna tried {trials} combinations per model. Each one learned from "
            f"{rows:,} random rows of the training months and was judged on "
            f"{months.validation:%B %Y}. The table compares the best combination with "
            "the starting settings, both trained on all rows.",
            "",
            *markdown_table(
                [
                    "Model",
                    "PR-AUC",
                    f"Compared with {best}",
                    "ROC-AUC",
                    "Brier",
                    "Training",
                ],
                [
                    [
                        str(name),
                        f"{row.pr_auc:.4f}",
                        gain(name),
                        f"{row.roc_auc:.4f}",
                        f"{row.brier:.5f}",
                        f"{row.training_seconds:.0f} s",
                    ]
                    for name, row in ranked.iterrows()
                ],
            ),
            "",
            "The scores of the tuned models are slightly too good, because their "
            "settings were chosen on the same month. The final test on "
            f"{months.test:%B %Y} shows what they are really worth.",
            "",
            "## Decision",
            "",
            *describe_decision(chosen, scores),
            "",
            "## Best settings that Optuna found",
            "",
            *markdown_table(
                ["Model", "Settings"],
                [
                    [name, ", ".join(f"{key} {value}" for key, value in tuned.items())]
                    for name, tuned in settings.items()
                ],
            ),
        ]
    ) + "\n"


def save_settings(chosen: dict[str, dict[str, Any]]) -> None:
    """Write the settings for the final model."""
    header = (
        "# Written by scripts/tune_kkbox_models.py. {} means that the starting\n"
        "# settings in src/models/kkbox_models.py are better than the tuned ones.\n"
    )
    TUNED_SETTINGS_PATH.write_text(
        header + yaml.safe_dump(chosen, sort_keys=False), encoding="utf-8"
    )


def main() -> int:
    """Tune the models, save the results and return the exit code."""
    config = load_config()
    setup_logging(config["logging"]["level"])
    seed, kkbox = config["random_seed"], config["datasets"]["kkbox"]
    files, months = kkbox_files(config), kkbox_months(config)
    try:
        training = load_months(files, months.training, known_only=True)
        validation = load_months(files, [months.validation])
    except FileNotFoundError as error:
        logger.error("%s. Run scripts.prepare_kkbox first.", error)
        return 1

    trials = kkbox["tuning_trials"]
    part = training.sample(min(kkbox["tuning_rows"], len(training)), random_state=seed)
    studies, settings = {}, {}
    for name in TUNED_MODELS:
        logger.info("Tuning %s with %d trials", name, trials)
        studies[name] = tune(name, part, validation, trials, seed)
        settings[name] = best_settings(studies[name], name, suggest_settings)
        logger.info("    best PR-AUC %.4f", studies[name].best_value)

    logger.info("Comparing the settings on %s rows", f"{len(training):,}")
    scores, predictions = compare_settings(settings, training, validation, seed)
    ranges = compare_pr_auc(
        validation[TARGET_COLUMN], predictions, scores["pr_auc"].idxmax(), seed
    )

    chosen = choose_settings(settings, scores)
    save_settings(chosen)
    start_experiment(resolve_path(config["mlflow"]["database"]), "kkbox-tuning")
    for name, study in studies.items():
        metrics = scores.loc[f"{name}, tuned"].add_prefix("validation_").to_dict()
        log_study(study, name, metrics)
    scores.round(5).to_csv(
        resolve_path(config["paths"]["metrics"]) / "kkbox_tuning.csv",
        index_label="model",
    )
    report_path = resolve_path(config["paths"]["reports"]) / "kkbox_tuning.md"
    report_path.write_text(
        build_report(settings, chosen, scores, ranges, months, trials, len(part)),
        encoding="utf-8",
    )
    logger.info("Report saved to %s", report_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
