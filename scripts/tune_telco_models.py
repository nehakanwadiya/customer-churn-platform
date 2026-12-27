"""Phase 7: tune the selected models on the Telco data with Optuna.

Run from the project root with the virtual environment active, after
scripts.prepare_telco:

    python -m scripts.tune_telco_models

Tuning uses cross-validation on the training set. Default and tuned settings are then
compared on different folds and on the validation set. The test set is not used.
Writes configs/telco_tuned_settings.yaml, reports/telco_tuning.md, a chart and a CSV
file, and records every trial in MLflow. Takes about four minutes.
"""

import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import optuna
import pandas as pd
import yaml
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from src.data.telco import TARGET_COLUMN
from src.evaluation.comparison import paired_gain
from src.evaluation.cross_validation import score_folds
from src.evaluation.metrics import churn_metrics
from src.models.telco_models import LOGISTIC_REGRESSION, build_model
from src.models.telco_search_spaces import TUNED_MODELS, suggest_settings
from src.models.tuning import tune_model
from src.utils.config import PROJECT_ROOT, load_config, resolve_path
from src.utils.logger import setup_logging
from src.utils.markdown import markdown_table
from src.utils.plotting import apply_chart_style, draw_score_gaps, save_figure
from src.utils.tracking import log_study, start_experiment

logger = logging.getLogger(__name__)

SETTINGS_PATH = PROJECT_ROOT / "configs" / "telco_tuned_settings.yaml"
N_SPLITS = 5
N_REPEATS = 2


def round_setting(value: Any) -> Any:
    """Keep three significant digits. More would suggest false precision."""
    return float(f"{value:.3g}") if isinstance(value, float) else value


def tune(train: pd.DataFrame, name: str, n_trials: int, seed: int) -> optuna.Study:
    """Search for the best settings of one model."""
    return tune_model(
        lambda trial: build_model(name, seed, settings=suggest_settings(trial, name)),
        train,
        train[TARGET_COLUMN],
        folds=StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed),
        n_trials=n_trials,
        seed=seed,
    )


def best_settings(study: optuna.Study, name: str) -> dict[str, Any]:
    """Return the full settings of the best trial, rounded."""
    best = suggest_settings(optuna.trial.FixedTrial(study.best_params), name)
    return {setting: round_setting(value) for setting, value in best.items()}


def compare_settings(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    tuned_settings: dict[str, dict[str, Any]],
    seed: int,
) -> pd.DataFrame:
    """Score default and tuned settings of each model on new folds and on validation.

    The folds use another seed than the ones that chose the settings, which removes
    most of the luck of picking the best trial. They still contain the same training
    customers, so only the validation set is a fully independent check.
    """
    target = train[TARGET_COLUMN]
    folds = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=seed + 1
    )
    fold_scores = {
        (name, version): score_folds(
            build_model(name, seed, settings=settings), train, target, folds
        )
        for name, tuned in tuned_settings.items()
        for version, settings in (("default", None), ("tuned", tuned))
    }
    best_logistic = fold_scores[LOGISTIC_REGRESSION, "tuned"]["test_pr_auc"].to_numpy()

    rows = {}
    for name, tuned in tuned_settings.items():
        default_folds = fold_scores[name, "default"]
        tuned_folds = fold_scores[name, "tuned"]
        tuned_pr_auc = tuned_folds["test_pr_auc"].to_numpy()
        gain = paired_gain(
            default_folds["test_pr_auc"].to_numpy(), tuned_pr_auc, N_SPLITS
        )
        lead = paired_gain(best_logistic, tuned_pr_auc, N_SPLITS)
        row = {
            "default_pr_auc": default_folds["test_pr_auc"].mean(),
            "tuned_pr_auc": tuned_pr_auc.mean(),
            "gain": gain.mean,
            "gain_error": gain.standard_error,
            "against_logistic": lead.mean,
            "against_logistic_error": lead.standard_error,
            "tuned_roc_auc": tuned_folds["test_roc_auc"].mean(),
            "tuned_brier": -tuned_folds["test_brier"].mean(),
            "default_train_pr_auc": default_folds["train_pr_auc"].mean(),
            "tuned_train_pr_auc": tuned_folds["train_pr_auc"].mean(),
        }
        for version, settings in (("default", None), ("tuned", tuned)):
            model = build_model(name, seed, settings=settings).fit(train, target)
            probability = model.predict_proba(validation)[:, 1]
            metrics = churn_metrics(validation[TARGET_COLUMN], probability)
            for metric in ("pr_auc", "roc_auc", "brier"):
                row[f"validation_{version}_{metric}"] = metrics[metric]
        rows[name] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def plot_gains(results: pd.DataFrame, folder: Path) -> None:
    """Show each model before and after tuning."""
    fig, ax = plt.subplots(figsize=(9, 3.6))
    draw_score_gaps(
        ax,
        before=results["default_pr_auc"],
        after=results["tuned_pr_auc"],
        labels=("Default settings", "Tuned settings"),
    )
    ax.set_xlabel("PR-AUC (cross-validation)")
    fig.legend(loc="outside lower center", ncols=2)
    save_figure(
        fig,
        "Tuning closes most of the gap to logistic regression",
        folder / "telco_tuning.png",
    )


def build_report(
    results: pd.DataFrame, settings: dict[str, dict[str, Any]], n_trials: int
) -> str:
    """Write up the tuning results."""
    ranked = results.sort_values("tuned_pr_auc", ascending=False)
    logistic = results.loc[LOGISTIC_REGRESSION]
    trees = results.drop(index=LOGISTIC_REGRESSION)
    return "\n".join(
        [
            "# Telco hyperparameter tuning",
            "",
            "Generated by `python -m scripts.tune_telco_models`. Do not edit by hand.",
            "",
            "## Method",
            "",
            f"Optuna tried {n_trials} combinations of settings for each model and "
            f"kept the one with the best PR-AUC in {N_SPLITS}-fold cross-validation on "
            "the training set. The best of many tries is partly luck, so the scores "
            f"below come from different folds ({N_SPLITS} folds, repeated {N_REPEATS} "
            "times) and from the validation set. The new folds contain the same "
            "training customers, so only the validation set is fully independent. The "
            "test set is not used.",
            "",
            "## Cross-validation",
            "",
            *markdown_table(
                [
                    "Model",
                    "Default PR-AUC",
                    "Tuned PR-AUC",
                    "Gain from tuning",
                    "Tuned, compared with logistic regression",
                    "On training data, default",
                    "On training data, tuned",
                ],
                [
                    [
                        str(name),
                        f"{row.default_pr_auc:.3f}",
                        f"{row.tuned_pr_auc:.3f}",
                        f"{row.gain:+.3f} (std. error {row.gain_error:.3f})",
                        "-"
                        if name == LOGISTIC_REGRESSION
                        else f"{row.against_logistic:+.3f} "
                        f"(std. error {row.against_logistic_error:.3f})",
                        f"{row.default_train_pr_auc:.3f}",
                        f"{row.tuned_train_pr_auc:.3f}",
                    ]
                    for name, row in ranked.iterrows()
                ],
            ),
            "",
            "![Tuning](figures/telco_tuning.png)",
            "",
            "## Validation set",
            "",
            *markdown_table(
                [
                    "Model",
                    "PR-AUC, default",
                    "PR-AUC, tuned",
                    "ROC-AUC, default",
                    "ROC-AUC, tuned",
                    "Brier, default",
                    "Brier, tuned",
                ],
                [
                    [
                        str(name),
                        *(
                            f"{row[f'validation_{version}_{metric}']:.3f}"
                            for metric in ("pr_auc", "roc_auc", "brier")
                            for version in ("default", "tuned")
                        ),
                    ]
                    for name, row in ranked.iterrows()
                ],
            ),
            "",
            "## Tuned settings",
            "",
            *markdown_table(
                ["Model", "Settings"],
                [
                    [name, ", ".join(f"`{key}={value}`" for key, value in best.items())]
                    for name, best in settings.items()
                ],
            ),
            "",
            "They are saved in `configs/telco_tuned_settings.yaml`. Every trial is "
            "recorded in MLflow. To browse them, run "
            "`mlflow ui --backend-store-uri sqlite:///mlflow.db`.",
            "",
            "## Decisions",
            "",
            "- **Tuning fixed most of the overfitting.** The tree-based models gained "
            f"{trees['gain'].min():.3f} to {trees['gain'].max():.3f} PR-AUC. Their "
            "scores on training data fell to between "
            f"{trees['tuned_train_pr_auc'].min():.2f} and "
            f"{trees['tuned_train_pr_auc'].max():.2f}, much closer to their scores on "
            "new data.",
            "- **Logistic regression stays the main model.** Tuning changed its PR-AUC "
            f"by only {logistic['gain']:+.3f}, but no other model beats it, and it "
            "is the easiest to explain.",
            "- **CatBoost is the challenger.** It is the best tree-based model, and "
            "its small gap to logistic regression could be chance. Both go to Phase 8, "
            "with the tuned settings. LightGBM and random forest stop here.",
            "- **More tuning is unlikely to help.** Four different algorithms end up "
            f"between {results['tuned_pr_auc'].min():.3f} and "
            f"{results['tuned_pr_auc'].max():.3f}, which suggests that the limit is "
            "the information in the data and not the choice of model.",
        ]
    ) + "\n"


def main() -> int:
    """Tune the models, save the results and return the exit code."""
    config = load_config()
    setup_logging(config["logging"]["level"])
    seed = config["random_seed"]
    telco = config["datasets"]["telco"]

    folder = resolve_path(telco["processed_dir"])
    try:
        train = pd.read_parquet(folder / "train.parquet")
        validation = pd.read_parquet(folder / "validation.parquet")
    except FileNotFoundError as error:
        logger.error("%s. Run scripts.prepare_telco first.", error)
        return 1

    studies, settings = {}, {}
    for name in TUNED_MODELS:
        logger.info("Tuning %s", name)
        studies[name] = tune(train, name, telco["tuning_trials"], seed)
        settings[name] = best_settings(studies[name], name)
        logger.info("    best of %d trials: %s", telco["tuning_trials"], settings[name])

    logger.info("Comparing default and tuned settings on other folds")
    results = compare_settings(train, validation, settings, seed)
    for name, row in results.iterrows():
        logger.info(
            "    %-20s PR-AUC %.3f -> %.3f", name, row.default_pr_auc, row.tuned_pr_auc
        )

    logger.info("Recording the trials in MLflow")
    start_experiment(resolve_path(config["mlflow"]["database"]), "telco-tuning")
    for name, study in studies.items():
        log_study(study, name, results.loc[name].to_dict())

    apply_chart_style()
    plot_gains(results, resolve_path(config["paths"]["figures"]))
    results.round(4).to_csv(
        resolve_path(config["paths"]["metrics"]) / "telco_tuning.csv",
        index_label="model",
    )
    SETTINGS_PATH.write_text(
        "# Written by scripts/tune_telco_models.py\n"
        + yaml.safe_dump(settings, sort_keys=False),
        encoding="utf-8",
    )
    report_path = resolve_path(config["paths"]["reports"]) / "telco_tuning.md"
    report_path.write_text(
        build_report(results, settings, telco["tuning_trials"]), encoding="utf-8"
    )
    logger.info("Report saved to %s", report_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
