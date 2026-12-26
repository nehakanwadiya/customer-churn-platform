"""Logging setup shared by every executable script."""

import logging


def setup_logging(level: str = "INFO") -> None:
    """Configure console logging. Call once, at the start of a script.

    Reusable modules should not call this. They only need
    ``logging.getLogger(__name__)``.
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
