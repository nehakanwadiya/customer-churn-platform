"""One customer: the risk of a single customer, and the reasons for it."""

import streamlit as st

from dashboard.components import current_selection, show_customer, show_intro

selection = current_selection()
names = selection.table["customerID"]

show_intro(
    "One customer",
    "Pick a customer to see how likely they are to leave, why, and what to do.",
    selection.source,
)
index = st.selectbox(
    "Customer, those most worth an offer first",
    names.index,
    format_func=names.to_dict().get,
)
show_customer(selection, index)
