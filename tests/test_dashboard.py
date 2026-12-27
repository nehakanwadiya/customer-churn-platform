"""Tests for the dashboard: the numbers behind it, and every page."""

import copy
import re

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from dashboard import markup
from dashboard.customers import (
    add_decisions,
    find_insights,
    group_risks,
    main_reasons,
    score_customers,
)
from src.models.model_store import save_model
from src.models.retention import RetentionOffer
from src.models.telco_predictor import TelcoPredictor
from src.models.telco_training import describe_training, train_final_model
from src.utils.config import PROJECT_ROOT, load_config

OFFER = RetentionOffer(cost=50, success_rate=0.3, months_kept=12)
VIEWS = ("start", "offers", "overview", "customer", "model")


@pytest.fixture
def trained(train):
    return train_final_model(train, seed=1)


@pytest.fixture
def scored(trained, raw_customers):
    predictor = TelcoPredictor(trained.model, trained.explainer, OFFER)
    return score_customers(predictor, raw_customers)


# Numbers


def test_dashboard_shows_the_same_as_the_predictor(trained, scored, raw_customers):
    predictor = TelcoPredictor(trained.model, trained.explainer, OFFER)
    predictions = predictor.predict(raw_customers)
    table = add_decisions(scored.table, OFFER).sort_index()

    assert table["churn_risk"].tolist() == [p.churn_risk for p in predictions]
    assert table["contact"].tolist() == [p.contact for p in predictions]
    np.testing.assert_allclose(
        table["expected_benefit"], [p.expected_benefit for p in predictions]
    )
    strongest = scored.effects.abs().idxmax(axis=1)
    assert strongest.tolist() == [p.reasons[0].feature for p in predictions]


def test_effects_explain_the_differences_between_risks(scored):
    risks = scored.table["churn_risk"]
    log_odds = np.log(risks / (1 - risks))
    difference = log_odds - scored.effects.sum(axis=1)
    np.testing.assert_allclose(difference, difference.iloc[0])


def test_best_customers_come_first_and_follow_the_offer(scored):
    table = add_decisions(scored.table, OFFER)
    assert table["expected_benefit"].is_monotonic_decreasing
    assert (table["contact"] == (table["expected_benefit"] > 0)).all()

    expensive = RetentionOffer(cost=5000, success_rate=0.3, months_kept=12)
    assert not add_decisions(scored.table, expensive)["contact"].any()


def test_main_reason_is_what_raises_the_risk_the_most(scored):
    feature = scored.effects.loc[0].idxmax()
    assert str(scored.table.loc[0, feature]) in main_reasons(scored)[0]


def test_group_risks():
    table = pd.DataFrame({"plan": ["A", "A", "B"], "churn_risk": [0.2, 0.4, 0.9]})
    groups = group_risks(table, "plan")
    assert groups["customers"].to_dict() == {"A": 2, "B": 1}
    assert groups["risk"].to_dict() == pytest.approx({"A": 0.3, "B": 0.9})


def test_insights_name_the_riskiest_groups_but_no_tiny_ones(scored):
    table = scored.table.copy()
    table.loc[0, ["PaymentMethod", "churn_risk"]] = ["Tiny group", 0.999]
    text = " ".join(find_insights(table))
    assert '"Month-to-month"' in text
    assert "Tiny group" not in text


def test_customers_need_different_ids(trained, raw_customers):
    predictor = TelcoPredictor(trained.model, trained.explainer, OFFER)
    with pytest.raises(ValueError, match="must be different"):
        score_customers(predictor, pd.concat([raw_customers] * 2))
    with pytest.raises(ValueError, match="no customers"):
        score_customers(predictor, raw_customers.iloc[:0])


# Pages


@pytest.fixture
def app(trained, train, raw_customers, tmp_path, monkeypatch):
    """The dashboard with a small model and its own customers."""
    config = copy.deepcopy(load_config())
    config["paths"]["models"] = str(tmp_path)
    config["datasets"]["telco"] |= {
        "raw_dir": str(tmp_path),
        "raw_file": "raw.csv",
        "processed_dir": str(tmp_path),
    }
    monkeypatch.setattr("src.utils.config.load_config", lambda: config)
    raw_customers.to_csv(tmp_path / "raw.csv", index=False)
    train.to_parquet(tmp_path / "test.parquet")
    metrics = dict.fromkeys(
        ("roc_auc", "pr_auc", "precision", "recall", "f1", "accuracy", "brier"), 0.5
    )
    description = describe_training(trained, train, metrics, seed=1)
    description["test_risk_levels"] = [
        {"level": "High", "customers": 40, "churn_rate": 0.7},
        {"level": "Low", "customers": 40, "churn_rate": 0.1},
    ]
    save_model(
        tmp_path / "telco",
        {"model": trained.model, "explainer": trained.explainer},
        description,
    )
    st.cache_data.clear()
    st.cache_resource.clear()
    yield AppTest.from_file(
        str(PROJECT_ROOT / "dashboard" / "app.py"), default_timeout=60
    )
    st.cache_data.clear()
    st.cache_resource.clear()


def metrics_of(app) -> dict[str, str]:
    return {metric.label: metric.value for metric in app.metric}


def test_answer_follows_the_expected_gain():
    reasons = [("Contract: <b>Monthly</b>", 1.2), ("Tech support: Yes", -0.4)]
    worthwhile = markup.answer(0.8, 0.27, reasons, benefit=182)
    assert "Make an offer." in worthwhile and "$182" in worthwhile
    assert worthwhile.index("Raises") < worthwhile.index("Lowers")
    assert "&lt;b&gt;Monthly" in worthwhile  # Texts cannot add their own HTML
    too_expensive = markup.answer(0.004, None, reasons, benefit=-48)
    assert "No offer." in too_expensive and "almost none" in too_expensive


def answer_of(app) -> str:
    return next(html.body for html in app.get("html") if 'class="answer"' in html.body)


def risk_of(answer: str) -> int:
    return int(re.search(r'class="number">(\d+)%', answer)[1])


def test_every_page_opens(app):
    app.run()
    for view in VIEWS:
        app.switch_page(f"views/{view}.py").run()
        assert not app.exception, view
        assert not app.error, view
        if view == "start":  # Its title is part of the picture at the top
            assert any('class="hero"' in html.body for html in app.get("html"))
        else:
            assert app.title, view


def test_overview_shows_all_customers(app):
    app.switch_page("views/overview.py").run()
    assert metrics_of(app)["Customers"] == "80"


def test_offer_assumptions_change_every_page(app):
    app.switch_page("views/overview.py").run()
    before = int(metrics_of(app)["Worth an offer"])
    app.number_input(key="telco_cost").set_value(300.0).run()
    after = int(metrics_of(app)["Worth an offer"])
    assert after < before

    app.number_input(key="telco_cost").set_value(5000.0).run()
    # Also after a page without these settings
    app.switch_page("views/start.py").run()
    app.switch_page("views/offers.py").run()
    assert app.number_input(key="telco_cost").value == 5000
    assert "does not pay off" in app.info[0].value


def test_limit_selects_the_best_customers(app):
    app.run()
    app.switch_page("views/offers.py").run()
    everyone = app.dataframe[0].value
    limit = next(s for s in app.main.slider if "How many" in s.label)
    limit.set_value(5).run()
    assert metrics_of(app)["Customers to call"] == "5"
    pd.testing.assert_frame_equal(app.dataframe[0].value, everyone.head(5))


def test_filter_limits_the_customers(app):
    app.run()
    app.switch_page("views/offers.py").run()
    app.multiselect[1].set_value(["Month-to-month"]).run()
    assert set(app.dataframe[0].value["Contract"]) == {"Month-to-month"}


def test_start_page_names_the_domains_and_the_datasets(app):
    app.run()
    text = " ".join(html.body for html in app.get("html"))
    for name in ("Telecommunications", "IBM Telco Customer Churn", "KKBox"):
        assert name in text
    assert "fictional" in text
    assert "160 customers" in text  # Training and test customers together
    assert "40 of 100" in text and "70 of 100" in text  # At random and by the model


def test_start_page_answers_for_the_described_customer(app):
    app.run()
    months = app.session_state["try_months"]
    new = answer_of(app)
    next(b for b in app.button if b.label == "Loyal for years").click().run()
    assert app.session_state["try_months"] > months
    assert risk_of(new) > risk_of(answer_of(app))

    # Without internet, there is nothing to add to it
    app.segmented_control(key="try_internet").set_value("No").run()
    assert not app.exception
    assert app.pills(key="try_extras").disabled


def test_missing_model_is_explained(app, tmp_path):
    for file in (tmp_path / "telco" / "v1").iterdir():
        file.unlink()
    (tmp_path / "telco" / "v1").rmdir()
    app.run()
    assert "scripts.train_telco" in app.error[0].value


def test_without_the_dataset_the_customers_are_made_up(app, tmp_path):
    (tmp_path / "raw.csv").unlink()
    app.switch_page("views/overview.py").run()
    assert "500 made-up customers" in app.caption[0].value
    assert metrics_of(app)["Customers"] == "500"
    assert app.sidebar.file_uploader


def test_online_there_is_no_real_customer_and_no_upload(app, monkeypatch):
    monkeypatch.setenv("CICPP_ONLINE", "1")
    app.run()
    assert not app.sidebar.file_uploader
    for view in ("offers", "overview", "customer"):
        app.switch_page(f"views/{view}.py").run()
        assert not app.exception, view
        assert "made-up customers" in app.caption[0].value
    app.switch_page("views/offers.py").run()
    assert app.dataframe[0].value["Customer"].str.startswith("DEMO-").all()


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"a,b\n1,2\n", "Missing"),
        (b"", "No columns"),
        (b"\xff\xfe\x00", "cannot be used"),
    ],
)
def test_unusable_file_is_explained(app, content, message):
    app.switch_page("views/overview.py").run()
    app.sidebar.file_uploader[0].set_value(("customers.csv", content, "text/csv"))
    app.run()
    assert not app.exception
    assert message in app.error[0].value


def test_uploaded_customers_replace_the_test_customers(app, raw_customers):
    content = raw_customers.drop(columns="Churn").head(12).to_csv(index=False)
    app.switch_page("views/overview.py").run()
    file = ("customers.csv", content.encode(), "text/csv")
    app.sidebar.file_uploader[0].set_value(file).run()
    assert metrics_of(app)["Customers"] == "12"
