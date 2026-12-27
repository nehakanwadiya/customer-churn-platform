"""Model quality: how far the predictions for KKBox users can be trusted."""

import streamlit as st

from dashboard.quality import show_quality

metadata = st.session_state["kkbox"].predictor.metadata
show_quality(
    metadata,
    people="users",
    note=f"The model was tested on {metadata['test_month']}, a later month than any it "
    "learned from. Check it every month with `python -m scripts.monitor_kkbox`.",
)
