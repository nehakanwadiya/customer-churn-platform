"""Phase 14: the Customer Intelligence dashboard.

Run from the project root with the virtual environment active, after
scripts.train_telco:

    python -m streamlit run dashboard/app.py

The Telco pages show the customers of the test set, or those in an uploaded CSV file.
The KKBox pages show totals for the users of the newest month, and need
scripts.predict_kkbox.
"""

import io
from datetime import date
from typing import Any, NamedTuple

import pandas as pd
import streamlit as st

from dashboard import kkbox
from dashboard.components import Selection
from dashboard.customers import ScoredCustomers, add_decisions, score_customers
from src.data.kkbox import kkbox_files
from src.data.kkbox_months import kkbox_months
from src.data.telco import load_test_customers, read_raw_telco
from src.models.kkbox_predictor import (
    KKBoxPredictor,
    load_kkbox_predictor,
    predictions_path,
    versions_tested_on,
)
from src.models.model_store import ModelStoreError
from src.models.retention import RetentionOffer
from src.models.telco_predictor import TelcoPredictor, load_telco_predictor
from src.utils.config import load_config, resolve_path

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
    _predictor: TelcoPredictor, version: str, file: bytes | None
) -> ScoredCustomers:
    """Score the uploaded file, or the test customers if there is none."""
    if file is None:
        telco = load_config()["datasets"]["telco"]
        raw = load_test_customers(
            resolve_path(telco["raw_dir"]) / telco["raw_file"],
            resolve_path(telco["processed_dir"]) / "test.parquet",
        )
    else:
        raw = read_raw_telco(io.BytesIO(file))
    return score_customers(_predictor, raw)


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
    """Return the customers of an uploaded file, or the test customers."""
    file = st.sidebar.file_uploader(
        "Your customers (CSV)",
        type="csv",
        help="The same columns as the Telco dataset. The file stays on this computer.",
    )
    try:
        scored = score(predictor, predictor.version, file.getvalue() if file else None)
    except FileNotFoundError:
        st.info("The Telco dataset is not on this computer. Upload a CSV file instead.")
        st.stop()
    except ValueError as error:
        st.error(f"This file cannot be used. {error}")
        st.stop()
    source = file.name if file else "the test set, which the model did not learn from"
    st.sidebar.caption(f"{len(scored.table):,} customers from {source}.")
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
    page = st.navigation({"Telco": TELCO_PAGES, "KKBox": KKBOX_PAGES})
    config = load_config()
    if page in KKBOX_PAGES:
        prepare_kkbox(config)
    else:
        prepare_telco(config["datasets"]["telco"])
    page.run()


main()
