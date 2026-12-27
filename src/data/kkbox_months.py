"""Which months KKBox models learn from and which they are judged on."""

from dataclasses import dataclass
from datetime import date
from typing import Any

import pandas as pd

from src.data.kkbox import TARGET_COLUMN, KKBoxFiles
from src.data.kkbox_labels import cutoff_of, last_day_needed

LAST_TRANSACTION_DAY = date(2017, 3, 31)


@dataclass(frozen=True)
class KKBoxMonths:
    """The role of each month, checked for outcomes that were not known yet."""

    training: list[date]
    validation: date
    final_training: list[date]
    test: date
    new: date

    def __post_init__(self) -> None:
        for months, judged_on in (
            (self.training, self.validation),
            (self.final_training, self.test),
        ):
            for month in months:
                if last_day_needed(month) > cutoff_of(judged_on):
                    raise ValueError(
                        f"The outcome of {month:%Y-%m} is not known before "
                        f"{judged_on:%Y-%m}, so a model could not learn from it"
                    )

    def all(self) -> list[date]:
        """Return every month once, in order."""
        return sorted(
            {*self.training, *self.final_training}
            | {self.validation, self.test, self.new}
        )

    def role(self, month: date) -> str:
        """Describe what a month is used for."""
        roles = {
            "choose the model: learn": month in self.training,
            "choose the model: judge": month == self.validation,
            "final model: learn": month in self.final_training,
            "final model: test": month == self.test,
            "new users": month == self.new,
        }
        return ", ".join(name for name, used in roles.items() if used)


def kkbox_months(config: dict[str, Any]) -> KKBoxMonths:
    """Read the months from the config."""
    return KKBoxMonths(**config["datasets"]["kkbox"]["months"])


def has_outcome(month: date) -> bool:
    """Return whether the data is long enough to know who churned."""
    return last_day_needed(month) <= LAST_TRANSACTION_DAY


def load_months(
    files: KKBoxFiles, months: list[date], known_only: bool = False
) -> pd.DataFrame:
    """Load the prepared users of one or more months.

    ``known_only`` leaves out users whose outcome is unknown. Models learn from the
    others only.
    """
    data = pd.concat(
        [pd.read_parquet(files.features(month)) for month in months], ignore_index=True
    )
    if known_only:
        data = data.dropna(subset=TARGET_COLUMN, ignore_index=True)
        data[TARGET_COLUMN] = data[TARGET_COLUMN].astype("int8")
    return data
