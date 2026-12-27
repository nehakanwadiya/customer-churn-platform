"""Tests for the public dashboard, with the model that is tracked in Git."""

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.utils.config import PROJECT_ROOT

VIEWS = PROJECT_ROOT / "dashboard" / "views"


@pytest.fixture
def app(monkeypatch):
    # The start file sets the variable itself. This only removes it after the test.
    monkeypatch.setenv("CICPP_ONLINE", "")
    st.cache_data.clear()
    st.cache_resource.clear()
    start_file = PROJECT_ROOT / "online" / "streamlit_app.py"
    yield AppTest.from_file(str(start_file), default_timeout=60).run()
    st.cache_data.clear()
    st.cache_resource.clear()


def test_start_page_works(app):
    assert not app.exception
    assert not app.error
    assert any("Which customers" in html.body for html in app.get("html"))


def test_public_pages_show_made_up_customers_only(app):
    for view in ("offers", "overview", "customer"):
        app.switch_page(str(VIEWS / f"{view}.py")).run()
        assert not app.exception, view
        assert "500 made-up customers" in app.caption[0].value
        assert not app.get("file_uploader")
    app.switch_page(str(VIEWS / "offers.py")).run()
    assert app.dataframe[0].value["Customer"].str.startswith("DEMO-").all()


def test_kkbox_pages_do_not_exist(app):
    for view in ("kkbox_overview", "kkbox_model"):
        assert (VIEWS / f"{view}.py").exists()
        with pytest.raises(ValueError, match="Could not find a navigation page"):
            app.switch_page(str(VIEWS / f"{view}.py"))
