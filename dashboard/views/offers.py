"""Who to contact: the customers for whom a retention offer pays off the most."""

import streamlit as st

from dashboard.charts import benefit_curve
from dashboard.components import current_selection, money, show_chart, show_customer
from dashboard.customers import LABELS, main_reasons
from src.models.telco_predictor import RISK_LEVELS
from src.utils.colors import CHURNED_COLOR

COLUMNS = {
    "customerID": "Customer",
    "churn_risk": "Churn risk",  # Shown in percent
    "risk_level": "Risk level",
    "expected_benefit": "Expected benefit",
    "MonthlyCharges": "Monthly bill",
    "Contract": "Contract",
    "reason": "Main reason for the risk",
}

selection = current_selection()
table = selection.table

st.title("Who to contact")
st.markdown(
    "The best customers for a retention offer come first: those with a high churn risk "
    "**and** a high bill."
)

filters = st.columns(3)
for place, column, options in zip(
    filters,
    ("risk_level", "Contract", "InternetService"),
    (
        [name for name, _ in RISK_LEVELS],
        sorted(table["Contract"].unique()),
        sorted(table["InternetService"].unique()),
    ),
    strict=True,
):
    chosen = place.multiselect(
        COLUMNS.get(column) or LABELS[column], options, placeholder="All"
    )
    if chosen:
        table = table[table[column].isin(chosen)]

worthwhile = int(table["contact"].sum())
if not worthwhile:
    st.info("An offer does not pay off for any of these customers.")
    st.stop()

limit = 1
if worthwhile > 1:
    limit = st.slider(
        "How many customers can you contact?", 1, worthwhile, worthwhile
    )
contacts = table.head(limit)

numbers = st.columns(3)
numbers[0].metric("Customers to contact", f"{limit:,}", border=True)
numbers[1].metric(
    "Of these, expected to leave", f"{contacts['churn_risk'].sum():,.0f}", border=True
)
numbers[2].metric(
    "Expected benefit", money(contacts["expected_benefit"].sum()), border=True
)

shown = contacts.assign(reason=main_reasons(selection.scored))[list(COLUMNS)]
shown = shown.rename(columns=COLUMNS)
shown["Churn risk"] *= 100
event = st.dataframe(
    shown,
    hide_index=True,
    on_select="rerun",
    selection_mode="single-row",
    column_config={
        "Churn risk": st.column_config.ProgressColumn(
            format="%.0f%%", min_value=0, max_value=100, color=CHURNED_COLOR
        ),
        "Expected benefit": st.column_config.NumberColumn(format="$%.0f"),
        "Monthly bill": st.column_config.NumberColumn(format="$%.2f"),
    },
)
st.download_button(
    "Download this list",
    shown.round(2).to_csv(index=False).encode("utf-8-sig"),
    "customers_to_contact.csv",
    "text/csv",
    icon=":material/download:",
)

if event.selection.rows:
    row = event.selection.rows[0]
    st.subheader(f"Customer {shown['Customer'].iloc[row]}")
    show_customer(selection, shown.index[row])
else:
    st.caption("Select a row to see why the customer is at risk.")

st.subheader("When does another offer stop paying off?")
show_chart(benefit_curve(table["expected_benefit"].cumsum().to_list(), limit), "curve")
