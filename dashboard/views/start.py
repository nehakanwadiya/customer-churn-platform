"""Start page: what the project does, how it works, and a customer to try it with."""

from pathlib import Path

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

SOURCES = {
    "IBM about the Telco dataset": "https://community.ibm.com/community/user/"
    "businessanalytics/blogs/steven-macko/2019/07/11/telco-customer-churn-1113",
    "Telco on Kaggle": "https://www.kaggle.com/datasets/blastchar/telco-customer-churn",
    "KKBox on Kaggle": "https://www.kaggle.com/c/kkbox-churn-prediction-challenge",
}

FOLDER = Path(__file__).parent

predictor, offer = st.session_state["start"]
metadata = predictor.metadata
average = average_risk(metadata)
levels = metadata.get("test_risk_levels") or []
tested_on = sum(level["customers"] for level in levels)
picked = next((x["churn_rate"] for x in levels if x["level"] == "High"), None)
everyone = metadata.get("training_rows", 0) + tested_on


def use_preset(name: str) -> None:
    for field, value in PRESETS[name]._asdict().items():
        st.session_state[f"try_{field}"] = value


# What it does
if average is None or picked is None:
    st.title("Which customers are about to leave?")
else:
    st.html(
        markup.hero(
            metadata["training_rows"],
            tested_on,
            average,
            picked,
            {
                "Domain": "Telecommunications: phone and internet",
                "Dataset": f"IBM Telco Customer Churn, {everyone:,} customers",
            },
        )
    )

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
                "The dataset shows each customer's contract, services and bill, and "
                "whether they left.",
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

# The data
st.header("The data behind it")
st.markdown(
    "Losing customers is a problem in every business that lives from regular ones. "
    "This project looks at two such domains."
)
st.html(
    markup.datasets(
        [
            (
                "Phone and internet",
                {
                    "Domain": "Telecommunications",
                    "Dataset": "IBM Telco Customer Churn",
                    "Size": f"{everyone:,} customers in California",
                    "Contains": "Contract, booked services, monthly bill, way of "
                    "paying, time as a customer",
                    "Predicts": "Who leaves. The data shows who left in the last month",
                },
                "This is the dataset you see here. IBM made it as an example, so the "
                "phone company is fictional.",
            ),
            (
                "Music streaming",
                {
                    "Domain": "Digital subscriptions",
                    "Dataset": "KKBox Churn Prediction Challenge",
                    "Size": "392 million rows of listening data",
                    "Contains": "Payments, daily listening, data about the members",
                    "Predicts": "Who does not renew within 30 days",
                },
                "Real users of a streaming service, with a model of their own. The "
                "rules of this dataset do not allow passing it on, so it stays off the "
                "internet.",
            ),
        ]
    )
)
st.caption(
    "Sources: "
    + ", ".join(f"[{name}]({address})" for name, address in SOURCES.items())
)

st.header("See it at work")
cards = st.columns(3)
for card, page, label, text in zip(
    cards,
    ("offers.py", "overview.py", "model.py"),
    ("Who to call", "All customers", "Can you trust it?"),
    (
        "A list of customers, those most worth an offer first.",
        "How many may leave, and which groups they belong to.",
        "How often the model was right in the test.",
    ),
    strict=True,
):
    with card.container(border=True):
        st.page_link(
            FOLDER / page, label=f"**{label}**", icon=":material/arrow_forward:"
        )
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
- **Limits:** the Telco data has no dates, so the test cannot show how the model does
  with later customers. A real company would first train it with its own customers. The
  model finds patterns, not causes.
"""
    )
