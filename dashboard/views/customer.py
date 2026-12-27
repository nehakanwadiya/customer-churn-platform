"""Customer: the risk of a single customer, and the reasons for it."""

import streamlit as st

from dashboard.components import current_selection, show_customer

selection = current_selection()
names = selection.table["customerID"]

st.title("Customer")
index = st.selectbox(
    "Customer ID, the best ones for an offer first",
    names.index,
    format_func=names.to_dict().get,
)
show_customer(selection, index)
