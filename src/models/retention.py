"""Decide which customers are worth a retention offer. Shared by both datasets."""

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RetentionOffer:
    """An offer to keep customers, with assumptions about how well it works."""

    cost: float  # Cost of the offer for each contacted customer
    success_rate: float  # Share of churners who stay because of the offer
    months_kept: float  # How long a customer who stays keeps paying

    def __post_init__(self) -> None:
        if self.cost <= 0 or self.months_kept <= 0:
            raise ValueError("cost and months_kept must be above 0")
        if not 0 < self.success_rate <= 1:
            raise ValueError("success_rate must be above 0 and at most 1")

    def expected_benefit(self, probability: Any, monthly_charges: Any) -> Any:
        """Return the revenue kept, on average, minus the cost of the offer.

        A customer is worth contacting when this is above 0. That works only if the
        probabilities are realistic, so check the calibration of the model first.
        """
        revenue_at_risk = probability * self.months_kept * monthly_charges
        return revenue_at_risk * self.success_rate - self.cost

    def break_even_probability(self, monthly_charges: float) -> float:
        """Return the churn probability from which the offer pays for itself."""
        return self.cost / (self.success_rate * self.months_kept * monthly_charges)

    def realized_benefit(
        self, contacted: np.ndarray, churned: np.ndarray, monthly_charges: np.ndarray
    ) -> np.ndarray:
        """Return the benefit per customer, given who would really have churned."""
        return contacted * self.expected_benefit(churned, monthly_charges)
