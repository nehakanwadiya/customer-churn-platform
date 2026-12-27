"""Tests for the KKBox pages of the dashboard."""

import copy
import shutil
from datetime import date

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from dashboard.kkbox import (
    MIN_GROUP_SIZE,
    add_decisions,
    benefit_points,
    find_insights,
    group_results,
    prepare_users,
)
from kkbox_data import make_features
from src.data.kkbox import kkbox_files
from src.models.kkbox_models import FINAL_MODEL, build_model
from src.models.kkbox_predictor import predictions_path
from src.models.model_store import METADATA_FILE, save_model
from src.models.retention import RetentionOffer
from src.utils.config import PROJECT_ROOT, load_config

OFFER = RetentionOffer(cost=50, success_rate=0.3, months_kept=6)
METADATA = {
    "model": FINAL_MODEL,
    "trained_at": "2026-01-01T00:00:00+00:00",
    "training_rows": 3000,
    "test_month": "2017-02",
    "test_metrics": dict.fromkeys(
        ("roc_auc", "pr_auc", "precision", "recall", "f1", "accuracy", "brier"), 0.5
    ),
    "importance": {"auto_renew": 1.5, "days_30": 0.5},
}


@pytest.fixture(scope="module")
def predictions() -> pd.DataFrame:
    """Made-up predictions. Few users have cancelled, and those have a high risk."""
    random = np.random.default_rng(0)
    size = 20_000
    risk = random.beta(0.3, 4, size)
    cancelled = (risk > np.quantile(risk, 0.98)).astype("float32")
    return pd.DataFrame(
        {
            "user_id": np.arange(size, dtype="uint64") + 10**18,
            "auto_renew": (random.random(size) > risk).astype("float32"),
            "cancelled": cancelled,
            "plan_days": random.choice([7, 30, 180], size),
            "transactions": random.integers(1, 30, size),
            "days_30": random.integers(0, 31, size),
            "churn_risk": risk,
            "risk_level": np.select(
                [risk >= 0.5, risk >= 0.25], ["High", "Medium"], "Low"
            ),
            "monthly_price": 149.0,
        }
    )


@pytest.fixture(scope="module")
def users(predictions) -> pd.DataFrame:
    return add_decisions(prepare_users(predictions), OFFER)


def test_no_user_id_reaches_the_pages(users):
    assert "user_id" not in users


def test_groups_cover_everyone(users, predictions):
    assert group_results(users, "auto_renew")["customers"].sum() == len(users)
    risk = predictions.loc[predictions["days_30"] == 0, "churn_risk"]
    assert users.loc[users["days_30"] == "None", "churn_risk"].mean() == risk.mean()


def test_small_groups_are_hidden(users):
    """About 400 users have cancelled, which is less than the limit."""
    assert (users["cancelled"] == "Yes").sum() < MIN_GROUP_SIZE
    assert group_results(users, "cancelled").index.tolist() == ["No"]
    assert not any("cancelled" in text for text in find_insights(users))


def test_benefit_curve_is_highest_at_the_chosen_point(users):
    total, best, step = benefit_points(users)
    assert len(total) <= 1000
    assert best * step == pytest.approx(users["contact"].sum(), abs=step)
    assert total[best - 1] == pytest.approx(max(total), rel=0.001)
    exact = users.loc[users["contact"], "expected_benefit"].sum()
    assert total[best - 1] == pytest.approx(exact, rel=0.001)


@pytest.fixture
def app(predictions, tmp_path, monkeypatch):
    """The dashboard with made-up KKBox predictions and without a Telco model."""
    config = copy.deepcopy(load_config())
    config["paths"]["models"] = str(tmp_path / "models")
    config["datasets"]["kkbox"]["processed_dir"] = str(tmp_path)
    monkeypatch.setattr("src.utils.config.load_config", lambda: config)
    model = build_model(FINAL_MODEL, seed=1).fit(*make_features())
    save_model(tmp_path / "models" / "kkbox", {"model": model}, METADATA)
    path = predictions_path(kkbox_files(config), date(2017, 3, 1), "v1")
    path.parent.mkdir()
    predictions.to_parquet(path)
    st.cache_data.clear()
    st.cache_resource.clear()
    app = AppTest.from_file(
        str(PROJECT_ROOT / "dashboard" / "app.py"), default_timeout=60
    )
    yield app.run()
    st.cache_data.clear()
    st.cache_resource.clear()


def test_overview_follows_the_offer(app):
    app.switch_page("views/kkbox_overview.py").run()
    assert not app.exception
    numbers = {metric.label: metric.value for metric in app.metric}
    assert numbers["Users"] == "20,000"
    before = int(numbers["Worth an offer"].replace(",", ""))
    app.number_input(key="kkbox_cost").set_value(100.0).run()
    after = next(m.value for m in app.metric if m.label == "Worth an offer")
    assert int(after.replace(",", "")) < before
    app.number_input(key="kkbox_cost").set_value(5000.0).run()
    assert "does not pay off" in app.info[0].value


def test_model_page_names_the_test_month(app):
    app.switch_page("views/kkbox_model.py").run()
    assert not app.exception
    assert any("2017-02" in text.value for text in app.markdown)
    assert not any("Other versions" in text.value for text in app.markdown)


def test_model_page_admits_earlier_tests(app, tmp_path):
    models = tmp_path / "models" / "kkbox"
    (models / "v0").mkdir()
    shutil.copy(models / "v1" / METADATA_FILE, models / "v0")
    app.switch_page("views/kkbox_model.py").run()
    assert any("on this month: 1." in text.value for text in app.markdown)


def test_missing_predictions_are_explained(app, tmp_path):
    (tmp_path / "predictions" / "2017-03_v1.parquet").unlink()
    app.switch_page("views/kkbox_overview.py").run()
    assert "scripts.predict_kkbox" in app.info[0].value


def test_missing_model_is_explained(app, tmp_path):
    (tmp_path / "models" / "kkbox" / "v1" / "metadata.json").unlink()
    st.cache_resource.clear()
    app.switch_page("views/kkbox_overview.py").run()
    assert "scripts.train_kkbox" in app.info[0].value
