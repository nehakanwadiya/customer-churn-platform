"""Model quality: how far the predictions for KKBox users can be trusted."""

import streamlit as st

from dashboard.quality import show_quality

selection = st.session_state["kkbox"]
metadata = selection.predictor.metadata
note = "Check the model every month with `python -m scripts.monitor_kkbox`."
if selection.other_tests:
    note = (
        f"Other versions of the model tested on this month: {selection.other_tests}. "
        f"So the results can be slightly too good. {note}"
    )
show_quality(
    metadata,
    people="users",
    tested_on=f"KKBox users in {metadata['test_month']}, a later month than any it "
    "learned from",
    note=note,
)
