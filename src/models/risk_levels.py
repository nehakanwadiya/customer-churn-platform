"""Risk levels for reports and the dashboard. Shared by both datasets."""

# From the highest to the lowest, each with the smallest churn risk that belongs to it
RISK_LEVELS = (("High", 0.5), ("Medium", 0.25), ("Low", 0.0))


def risk_level(risk: float) -> str:
    """Return the name of the level that a churn risk belongs to."""
    return next(name for name, minimum in RISK_LEVELS if risk >= minimum)
