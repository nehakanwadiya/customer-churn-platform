"""Model quality: how far the predictions for Telco customers can be trusted."""

from dashboard.components import current_selection
from dashboard.quality import show_quality

show_quality(
    current_selection().predictor.metadata,
    people="customers",
    tested_on="customers who were kept out of the training",
    note="The dataset has no dates, so these results do not show how well the model "
    "works for later customers. Check it regularly with "
    "`python -m scripts.monitor_telco`.",
)
