"""Phase 14: the Customer Intelligence dashboard.

Run from the project root with the virtual environment active, after
scripts.train_telco:

    python -m streamlit run dashboard/app.py

The start page explains the project. The other Telco pages show the customers of the
test set, or those in an uploaded CSV file.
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
from streamlit.runtime.uploaded_file_manager import UploadedFile

from dashboard import kkbox
from dashboard.components import Selection, read_offer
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

FOLDER = Path(__file__).parent
# Title of each page, by the name of its file
TELCO_PAGES = {
    "start": "Start",
    "offers": "Who to call",
    "overview": "All customers",
    "customer": "One customer",
    "model": "Can you trust it?",
}
KKBOX_PAGES = {"kkbox_overview": "All users", "kkbox_model": "Can you trust it?"}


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


def load_telco(telco: dict[str, Any]) -> TelcoPredictor:
    """Load the model, or explain how to get one."""
    try:
        return load_predictor(telco["model_version"])
    except ModelStoreError as error:
        st.error(f"{error}. Run `python -m scripts.train_telco` first.")
        st.stop()


def choose_file() -> UploadedFile | None:
    """Let the user open a file with customers, but never on a public server."""
    if is_online():
        return None
    return st.sidebar.file_uploader(
        "Your customers (CSV)",
        type="csv",
        help="The same columns as the Telco dataset. The file stays on this computer.",
    )


def choose_customers(
    predictor: TelcoPredictor, file: UploadedFile | None
) -> tuple[ScoredCustomers, str]:
    """Return the customers of the file, the test set or a sample, and their source."""
    made_up = is_online() or not all(path.is_file() for path in test_set_files())
    try:
        content = file.getvalue() if file else None
        scored = score(predictor, predictor.version, content, made_up)
    except ValueError as error:
        st.error(f"This file cannot be used. {error}")
        st.stop()
    count = f"{len(scored.table):,}"
    if file:
        return scored, f"Showing {count} customers from {file.name}."
    if made_up:
        source = f"Showing {count} made-up customers. The model is the real one."
    else:
        source = f"Showing {count} test customers, which the model did not learn from."
    if not is_online():
        source += " To use your own list, open the panel on the left."
    return scored, source


def prepare_start(telco: dict[str, Any]) -> None:
    """Load what the start page needs and hand it over."""
    offer = read_offer("telco", telco["retention_offer"])
    st.session_state["start"] = (load_telco(telco), offer)


def prepare_telco(telco: dict[str, Any], file: UploadedFile | None) -> None:
    """Load what the other Telco pages need and hand it over."""
    predictor = load_telco(telco)
    offer = read_offer("telco", telco["retention_offer"])
    scored, source = choose_customers(predictor, file)
    table: pd.DataFrame = add_decisions(scored.table, offer)
    st.session_state["selection"] = Selection(scored, table, predictor, offer, source)


def prepare_kkbox(config: dict[str, Any]) -> None:
    """Load what the KKBox pages need and hand it over."""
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
    offer = read_offer("kkbox", settings["retention_offer"])
    tested = versions_tested_on(config, predictor.metadata["test_month"])
    st.session_state["kkbox"] = KKBoxSelection(
        month, users, offer, predictor, other_tests=len(tested) - 1
    )


def make_pages(titles: dict[str, str]) -> list[st.Page]:
    """Create the pages. Each run needs its own, because they remember their use."""
    return [
        # With the full path, because online the start file is in another folder
        st.Page(FOLDER / "views" / f"{name}.py", title=title, default=name == "start")
        for name, title in titles.items()
    ]


def main() -> None:
    st.set_page_config(
        "Which customers are about to leave?",
        FOLDER / "logo.svg",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.logo(FOLDER / "logo.svg", size="large")
    st.html(FOLDER / "style.css")
    pages = {"": make_pages(TELCO_PAGES)}
    if not is_online():  # The rules of the KKBox data do not allow passing it on
        pages["KKBox"] = make_pages(KKBOX_PAGES)
    page = st.navigation(pages, position="top")
    config = load_config()
    if page in pages.get("KKBox", []):
        prepare_kkbox(config)
    else:
        file = choose_file()  # On every Telco page, or Streamlit forgets the file
        if page == pages[""][0]:
            prepare_start(config["datasets"]["telco"])
        else:
            prepare_telco(config["datasets"]["telco"], file)
    page.run()


if __name__ == "__main__":
    main()
