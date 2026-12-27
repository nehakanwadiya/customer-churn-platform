"""Tests for the search spaces, the tuning loop and experiment tracking."""

import mlflow
import optuna
import pytest
from sklearn.model_selection import StratifiedKFold

from src.models.telco_models import LOGISTIC_REGRESSION, build_model
from src.models.telco_search_spaces import TUNED_MODELS, suggest_settings
from src.models.tuning import tune_model
from src.utils.tracking import log_study, start_experiment


@pytest.mark.parametrize("name", TUNED_MODELS)
def test_suggested_settings_reach_the_model_and_work(train, name):
    trial = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1)).ask()
    settings = suggest_settings(trial, name)

    model = build_model(name, seed=1, settings=settings).fit(train, train["Churn"])

    used = model.named_steps["classifier"].get_params()
    assert {key: used[key] for key in settings} == settings
    assert model.predict_proba(train).shape == (80, 2)


def test_model_without_search_space_is_rejected():
    with pytest.raises(ValueError, match="No search space"):
        suggest_settings(optuna.trial.FixedTrial({}), "Decision Tree")


@pytest.fixture
def study(train) -> optuna.Study:
    return run_study(train)


def run_study(train) -> optuna.Study:
    def build(trial):
        settings = suggest_settings(trial, LOGISTIC_REGRESSION)
        return build_model(LOGISTIC_REGRESSION, seed=1, settings=settings)

    folds = StratifiedKFold(2, shuffle=True, random_state=1)
    return tune_model(build, train, train["Churn"], folds, n_trials=4, seed=1)


def test_tuning_keeps_the_best_trial_and_is_repeatable(train, study):
    assert len(study.trials) == 4
    assert study.best_value == max(trial.value for trial in study.trials)
    assert run_study(train).best_params == study.best_params


def test_every_trial_is_tracked(study, tmp_path):
    start_experiment(tmp_path / "mlflow.db", "test")
    log_study(study, "My model", {"tuned_pr_auc": 0.7})

    runs = mlflow.search_runs(experiment_names=["test"])
    is_trial = runs["tags.mlflow.parentRunId"].notna()
    assert is_trial.sum() == 4
    assert runs.loc[~is_trial, "metrics.tuned_pr_auc"].tolist() == [0.7]
    assert runs["metrics.tuning_pr_auc"].max() == pytest.approx(study.best_value)
