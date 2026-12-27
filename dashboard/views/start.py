"""Start page: what the project does, how it works, and a customer to try it with."""

import streamlit as st

from dashboard import markup
from dashboard.components import average_risk, show_answer
from dashboard.customers import add_decisions, score_customers
from dashboard.example import (
    CONTRACTS,
    EXTRAS,
    INTERNET,
    PRESETS,
    Example,
    make_customer,
    monthly_bill,
)
from src.data.telco import CATEGORIES

predictor, offer = st.session_state["start"]
metadata = predictor.metadata
average = average_risk(metadata)
levels = metadata.get("test_risk_levels") or []
tested_on = sum(level["customers"] for level in levels)
picked = next((x["churn_rate"] for x in levels if x["level"] == "High"), None)


def use_preset(name: str) -> None:
    for field, value in PRESETS[name]._asdict().items():
        st.session_state[f"try_{field}"] = value


# What it does
if average is None or picked is None:
    st.title("Which customers are about to leave?")
else:
    st.html(markup.hero(metadata["training_rows"], tested_on, average, picked))

# Try it
st.header("Try it: describe a customer")
st.markdown("Start with one of these, then change anything you like.")
if "try_months" not in st.session_state:
    use_preset(next(iter(PRESETS)))
row = st.container(horizontal=True)
for name in PRESETS:
    row.button(name, on_click=use_preset, args=(name,))

left, right = st.columns(2, gap="large")
with left:
    months = st.slider("Months as a customer", 0, 72, key="try_months")
    contract = st.segmented_control(
        "Contract",
        list(CONTRACTS),
        format_func=CONTRACTS.get,
        required=True,
        key="try_contract",
    )
    internet = st.segmented_control(
        "Internet",
        list(INTERNET),
        format_func=INTERNET.get,
        required=True,
        key="try_internet",
    )
    extras = st.pills(
        "Extras",
        list(EXTRAS),
        selection_mode="multi",
        disabled=internet == "No",
        wrap=True,
        key="try_extras",
    )
    payment = st.selectbox(
        "Pays by", CATEGORIES["PaymentMethod"], key="try_payment"
    )
    example = Example(months, contract, internet, tuple(extras), payment)
    st.caption(
        f"This customer pays about \\${monthly_bill(example):.0f} per month, including "
        "the phone. Everything else about them is set to a common value."
    )
with right:
    scored = score_customers(predictor, make_customer(example))
    customer = add_decisions(scored.table, offer).loc[0]
    show_answer(customer, scored.effects.loc[0], average)

# How it works
st.header("How it works")
st.html(
    markup.steps(
        [
            (
                "Look at past customers",
                "A public example dataset shows each customer's contract, services "
                "and bill, and whether they left.",
            ),
            (
                "Learn the pattern",
                "The model compares those who left with those who stayed. For example, "
                "people leave more often in their first months or with a monthly "
                "contract.",
            ),
            (
                "Test it on strangers",
                "Some customers were kept hidden while it learned. Only they count for "
                "the results, so the model cannot just remember the answers.",
            ),
            (
                "Decide who gets an offer",
                "An offer costs money. The project suggests it only if it should bring "
                "in more than it costs.",
            ),
        ]
    )
)

st.header("See it at work")
cards = st.columns(3)
for card, page, label, text in zip(
    cards,
    ("views/offers.py", "views/overview.py", "views/model.py"),
    ("Who to call", "All customers", "Can you trust it?"),
    (
        "A list of customers, those most worth an offer first.",
        "How many may leave, and which groups they belong to.",
        "How often the model was right in the test.",
    ),
    strict=True,
):
    with card.container(border=True):
        st.page_link(page, label=f"**{label}**", icon=":material/arrow_forward:")
        st.markdown(text)

with st.expander("For technical readers"):
    st.markdown(
        f"""
- **Model:** {metadata.get("model", "Unknown")}, chosen because it did as well as tuned
  boosted trees, gives realistic risks and can be explained exactly.
- **No leakage:** the data is split before anything is learned from it, and the test set
  never decides anything.
- **One path for predictions:** this page, the prediction service and the batch script
  all use the same code, with the same checks and preprocessing as in the training.
- **Operation:** numbered model versions, a FastAPI service in Docker, stored
  predictions, and a monitoring report that shows when the customers change.
- **Limits:** the data is a public example of a phone company without dates. A real
  company would first train the model with its own customers. The model finds patterns,
  not causes.
"""
    )
