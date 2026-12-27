"""Phase 14: the Customer Intelligence dashboard.

Run from the project root with the virtual environment active, after
scripts.train_telco:

    python -m streamlit run dashboard/app.py

Shows the customers of the test set, or those in an uploaded CSV file.
"""

import io
from typing import Any

import pandas as pd
import streamlit as st

from dashboard.components import Selection
from dashboard.customers import ScoredCustomers, add_decisions, score_customers
from src.data.telco import load_test_customers, read_raw_telco
from src.models.model_store import ModelStoreError
from src.models.retention import RetentionOffer
from src.models.telco_predictor import TelcoPredictor, load_telco_predictor
from src.utils.config import load_config, resolve_path

PAGES = [
    st.Page("views/overview.py", title="Overview", icon=":material/insights:"),
    st.Page("views/offers.py", title="Who to contact", icon=":material/call:"),
    st.Page("views/customer.py", title="Customer", icon=":material/person_search:"),
    st.Page("views/model.py", title="Model quality", icon=":material/verified:"),
]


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


def choose_offer(defaults: dict[str, Any]) -> RetentionOffer:
    """Let the user change the assumptions about the retention offer."""
    with st.sidebar.expander("Assumptions about the offer"):
        cost = st.number_input(
            "Cost per customer ($)", 1.0, None, float(defaults["cost"]), step=5.0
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


def main() -> None:
    st.set_page_config("Customer Intelligence", ":material/insights:", layout="wide")
    page = st.navigation(PAGES)
    telco = load_config()["datasets"]["telco"]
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
    page.run()


main()
