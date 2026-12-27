"""Tests for the features of single users."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from src.data.kkbox import connect, kkbox_files
from src.data.kkbox_labels import combine_transactions, create_cohort
from src.features.kkbox_features import FEATURES, create_features
from src.features.kkbox_history import (
    InvalidHistoryError,
    UserHistory,
    features_from_history,
)

CUTOFF = date(2016, 11, 30)  # Later, all users without a member row have left


@pytest.fixture(scope="module")
def tables(imported_kkbox) -> dict[str, pd.DataFrame]:
    """The features of all users for December 2016, and their raw history."""
    with connect(kkbox_files(imported_kkbox), "500MB") as connection:
        combine_transactions(connection)
        create_cohort(connection, date(2016, 12, 1))
        create_features(connection, CUTOFF)
        queries = {
            "features": "FROM features",
            "transactions": "FROM transactions UNION ALL FROM transactions_v2",
            "logs": "FROM user_logs UNION ALL FROM user_logs_v2",
            "members": "FROM members_v3",
        }
        return {
            name: connection.execute(query).df() for name, query in queries.items()
        }


def history_of(tables: dict[str, pd.DataFrame], user_id: int) -> UserHistory:
    transactions, logs, members = (
        table[table["user_id"] == user_id]
        for table in (tables["transactions"], tables["logs"], tables["members"])
    )
    member = members.iloc[0].to_dict() if len(members) else None
    return UserHistory(transactions, logs, member)


def test_single_users_get_the_same_features_as_in_training(tables):
    """The histories also contain the future, which must not matter."""
    features = tables["features"].set_index("user_id")[list(FEATURES)]
    has_member = features.index.isin(tables["members"]["user_id"])
    chosen = pd.concat([features[has_member].head(20), features[~has_member].head(5)])
    assert len(chosen) == 25
    for user_id in chosen.index:
        result = features_from_history(history_of(tables, user_id), CUTOFF)
        np.testing.assert_allclose(result.loc[0], chosen.loc[user_id], rtol=1e-5)


@pytest.fixture
def history(tables) -> UserHistory:
    return history_of(tables, tables["features"]["user_id"].min())


def test_user_without_listening_or_member_data(history):
    only_payments = UserHistory(history.transactions, pd.DataFrame())
    features = features_from_history(only_payments, CUTOFF).iloc[0]
    assert features["days_30"] == 0
    assert np.isnan(features["hours_per_day"])
    assert features["city"] == 1


def test_no_transaction_yet(history):
    with pytest.raises(InvalidHistoryError, match="no transaction until 2010-01-01"):
        features_from_history(history, date(2010, 1, 1))


@pytest.mark.parametrize("days_left", [-5, 0, 32])
def test_membership_must_end_within_a_month(history, days_left):
    known = pd.to_datetime(history.transactions["transaction_date"]).dt.date <= CUTOFF
    transactions = history.transactions[known].tail(1)
    end = CUTOFF + timedelta(days=days_left)
    changed = transactions.assign(membership_expire_date=end)
    with pytest.raises(InvalidHistoryError, match=f"ends on {end}"):
        features_from_history(UserHistory(changed, history.logs), CUTOFF)


def test_missing_column_is_named(history):
    broken = history.transactions.drop(columns="is_cancel")
    with pytest.raises(InvalidHistoryError, match="transactions needs .* is_cancel"):
        features_from_history(UserHistory(broken, history.logs), CUTOFF)
