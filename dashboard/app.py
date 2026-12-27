"""Phase 14: the Customer Intelligence dashboard.

Run from the project root with the virtual environment active, after
scripts.train_telco:

    python -m streamlit run dashboard/app.py

The Telco pages show the customers of the test set, or those in an uploaded CSV file.
Without the dataset they show made-up customers. Online they show nothing else, and
there is no upload, so that nobody sends real customer data to a public page.

The KKBox pages show totals for the users of the newest month, and need
scripts.predict_kkbox.
"""

import io
from datetime import date
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd
import streamlit as st

from dashboard import kkbox
from dashboard.components import Selection
from dashboard.customers import ScoredCustomers, add_decisions, score_customers
from src.data.kkbox import kkbox_files
from src.data.kkbox_months import kkbox_months
from src.data.telco import load_test_customers, read_raw_telco
from src.data.telco_sample import make_sample_customers
from src.models.kkbox_predictor import (
    KKBoxPredictor,
    load_kkbox_predictor,
    predictions_path,
    versions_tested_on,
)
from src.models.model_store import ModelStoreError
from src.models.retention import RetentionOffer
from src.models.telco_predictor import TelcoPredictor, load_telco_predictor
from src.utils.config import is_online, load_config, resolve_path

TELCO_PAGES = [
    st.Page("views/overview.py", title="Overview", icon=":material/insights:"),
    st.Page("views/offers.py", title="Who to contact", icon=":material/call:"),
    st.Page("views/customer.py", title="Customer", icon=":material/person_search:"),
    st.Page("views/model.py", title="Model quality", icon=":material/verified:"),
]
KKBOX_PAGES = [
    st.Page("views/kkbox_overview.py", title="Overview", icon=":material/headphones:"),
    st.Page("views/kkbox_model.py", title="Model quality", icon=":material/verified:"),
]


class KKBoxSelection(NamedTuple):
    """What the KKBox pages show."""

    month: date
    users: pd.DataFrame  # Without user IDs
    offer: RetentionOffer
    predictor: KKBoxPredictor
    other_tests: int  # Other versions that were tested on the same month


@st.cache_resource(show_spinner="Loading the model")
def load_predictor(version: str) -> TelcoPredictor:
    return load_telco_predictor(load_config(), version)


# Only a few files are remembered, because they contain customer data
@st.cache_data(show_spinner="Scoring customers", max_entries=3)
def score(
    _predictor: TelcoPredictor, version: str, file: bytes | None, made_up: bool
) -> ScoredCustomers:
    """Score the uploaded file. Without one, score the made-up or the test customers."""
    if file is not None:
        raw = read_raw_telco(io.BytesIO(file))
    elif made_up:
        raw = make_sample_customers()
    else:
        raw = load_test_customers(*test_set_files())
    return score_customers(_predictor, raw)


def test_set_files() -> tuple[Path, Path]:
    """Return the dataset and the file that says which of its customers are the test."""
    telco = load_config()["datasets"]["telco"]
    return (
        resolve_path(telco["raw_dir"]) / telco["raw_file"],
        resolve_path(telco["processed_dir"]) / "test.parquet",
    )


@st.cache_resource(show_spinner="Loading the model")
def load_kkbox(version: str) -> KKBoxPredictor:
    return load_kkbox_predictor(load_config(), version)


@st.cache_data(show_spinner="Loading the predictions", max_entries=1)
def load_kkbox_users(path: str, changed_at: float) -> pd.DataFrame:
    """Load the predictions again only if the file has changed."""
    return kkbox.prepare_users(pd.read_parquet(path))


def choose_offer(defaults: dict[str, Any], currency: str = "$") -> RetentionOffer:
    """Let the user change the assumptions about the retention offer."""
    with st.sidebar.expander("Assumptions about the offer"):
        cost = st.number_input(
            f"Cost per contact ({currency})",
            1.0,
            None,
            float(defaults["cost"]),
            step=5.0,
        )
        success = st.slider(
            "Churners who stay because of it (%)",
            1,
            100,
            round(defaults["success_rate"] * 100),
        )
        months = st.number_input(
            "Months they stay longer", 1, 120, int(defaults["months_kept"])
        )
        st.caption("These are assumptions. Replace them with results of real offers.")
    return RetentionOffer(cost, success / 100, months)


def choose_customers(predictor: TelcoPredictor) -> ScoredCustomers:
    """Return the customers of an uploaded file, the test set or a made-up sample."""
    file = None
    if not is_online():
        file = st.sidebar.file_uploader(
            "Your customers (CSV)",
            type="csv",
            help="The same columns as the Telco dataset. The file stays on this "
            "computer.",
        )
    made_up = is_online() or not all(path.is_file() for path in test_set_files())
    try:
        content = file.getvalue() if file else None
        scored = score(predictor, predictor.version, content, made_up)
    except ValueError as error:
        st.error(f"This file cannot be used. {error}")
        st.stop()
    count = f"{len(scored.table):,}"
    if file:
        st.sidebar.caption(f"{count} customers from {file.name}.")
    elif made_up:
        st.info(f"These {count} customers are made up. The model is the real one.")
    else:
        st.sidebar.caption(
            f"{count} customers from the test set, which the model did not learn from."
        )
    return scored


def prepare_telco(telco: dict[str, Any]) -> None:
    """Show the Telco sidebar and hand the selection to the page."""
    try:
        predictor = load_predictor(telco["model_version"])
    except ModelStoreError as error:
        st.error(f"{error}. Run `python -m scripts.train_telco` first.")
        st.stop()

    scored = choose_customers(predictor)
    offer = choose_offer(telco["retention_offer"])
    st.sidebar.caption(f"Model {predictor.version}")
    table: pd.DataFrame = add_decisions(scored.table, offer)
    st.session_state["selection"] = Selection(scored, table, predictor)


def prepare_kkbox(config: dict[str, Any]) -> None:
    """Show the KKBox sidebar and hand the selection to the page."""
    settings = config["datasets"]["kkbox"]
    month = kkbox_months(config).new
    try:
        predictor = load_kkbox(settings["model_version"])
    except ModelStoreError as error:
        st.info(f"{error}. Run `python -m scripts.train_kkbox` first.")
        st.stop()
    path = predictions_path(kkbox_files(config), month, predictor.version)
    if not path.is_file():
        st.info(
            f"There are no predictions of model {predictor.version} for {month:%B %Y}. "
            "Run `python -m scripts.predict_kkbox` first."
        )
        st.stop()
    users = load_kkbox_users(str(path), path.stat().st_mtime)
    offer = choose_offer(settings["retention_offer"], "NT$")
    st.sidebar.caption(f"Model {predictor.version}")
    tested = versions_tested_on(config, predictor.metadata["test_month"])
    st.session_state["kkbox"] = KKBoxSelection(
        month, users, offer, predictor, other_tests=len(tested) - 1
    )


def main() -> None:
    st.set_page_config("Customer Intelligence", ":material/insights:", layout="wide")
    pages = {"Telco": TELCO_PAGES}
    if not is_online():  # The rules of the KKBox data do not allow passing it on
        pages["KKBox"] = KKBOX_PAGES
    page = st.navigation(pages)
    config = load_config()
    if page in KKBOX_PAGES:
        prepare_kkbox(config)
    else:
        prepare_telco(config["datasets"]["telco"])
    page.run()


main()
