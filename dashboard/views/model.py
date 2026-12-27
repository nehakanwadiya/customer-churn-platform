"""Can you trust it: how good the predictions for Telco customers are."""

from dashboard.components import current_selection
from dashboard.quality import show_quality

show_quality(
    current_selection().predictor.metadata,
    people="customers",
    tested_on="customers who were kept hidden while it learned",
    note="The dataset has no dates, so these results do not show how well the model "
    "works for later customers. `python -m scripts.monitor_telco` checks that.",
)
