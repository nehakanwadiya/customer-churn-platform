"""Who to call: the customers for whom a retention offer pays off the most."""

import streamlit as st

from dashboard.charts import LEAVE_COLOR, benefit_curve
from dashboard.components import (
    current_selection,
    money,
    show_chart,
    show_customer,
    show_intro,
    show_numbers,
    show_offer_settings,
)
from dashboard.customers import LABELS, main_reasons
from src.models.risk_levels import RISK_LEVELS

COLUMNS = {
    "customerID": "Customer",
    "churn_risk": "Risk of leaving",  # Shown in percent
    "risk_level": "Risk level",
    "expected_benefit": "Expected gain",
    "MonthlyCharges": "Monthly bill",
    "Contract": "Contract",
    "reason": "Main reason",
}

selection = current_selection()
table = selection.table

show_intro(
    "Who to call",
    "Customers who are likely to leave **and** pay a high bill come first, because "
    "keeping them is worth the most.",
    selection.source,
)
show_offer_settings("telco", selection.offer)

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
        "How many customers can you call?", 1, worthwhile, worthwhile
    )
contacts = table.head(limit)

show_numbers(
    {
        "Customers to call": f"{limit:,}",
        "Of these, likely to leave": f"{contacts['churn_risk'].sum():,.0f}",
        "Expected gain": money(contacts["expected_benefit"].sum()),
    }
)

shown = contacts.assign(reason=main_reasons(selection.scored))[list(COLUMNS)]
shown = shown.rename(columns=COLUMNS)
shown["Risk of leaving"] *= 100
event = st.dataframe(
    shown,
    hide_index=True,
    on_select="rerun",
    selection_mode="single-row",
    column_config={
        "Risk of leaving": st.column_config.ProgressColumn(
            format="%.0f%%", min_value=0, max_value=100, color=LEAVE_COLOR
        ),
        "Expected gain": st.column_config.NumberColumn(format="$%.0f"),
        "Monthly bill": st.column_config.NumberColumn(format="$%.2f"),
    },
)
st.download_button(
    "Download this list",
    shown.round(2).to_csv(index=False).encode("utf-8-sig"),
    "customers_to_call.csv",
    "text/csv",
    icon=":material/download:",
)

if event.selection.rows:
    row = event.selection.rows[0]
    st.subheader(f"Customer {shown['Customer'].iloc[row]}")
    show_customer(selection, shown.index[row])
else:
    st.caption("Select a row to see why this customer may leave.")

st.subheader("When does another offer stop paying off?")
st.markdown(
    "The curve adds up the expected gain. Where it goes down, offers cost more than "
    "they bring in."
)
show_chart(benefit_curve(table["expected_benefit"].cumsum().to_list(), limit), "curve")
