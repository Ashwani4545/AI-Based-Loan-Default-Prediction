import numpy as np
import pandas as pd
import pytest

from src.temporal_validation import chronological_split


def test_chronological_split_keeps_vintages_ordered_and_separate():
    dates = pd.to_datetime(
        ["2020-01-01"] * 4 + ["2020-02-01"] * 4 +
        ["2020-03-01"] * 4 + ["2020-04-01"] * 4 +
        ["2020-05-01"] * 4
    )
    X = pd.DataFrame({"feature": np.arange(20, dtype=float)})
    y = pd.Series([0, 1] * 10)

    X_train, X_val, X_test, y_train, y_val, y_test, _, meta = chronological_split(X, y, dates)

    assert X_train.index.max() < X_val.index.min()
    assert X_val.index.max() < X_test.index.min()
    assert X_train.index.isin(X_val.index).sum() == 0
    assert X_train.index.isin(X_test.index).sum() == 0
    assert meta["strategy"] == "chronological_origination_vintage"
    assert meta["train_date_end"] < meta["validation_date_start"]
    assert meta["validation_date_end"] < meta["test_date_start"]


def test_chronological_split_rejects_missing_dates():
    X = pd.DataFrame({"feature": range(6)})
    y = pd.Series([0, 1, 0, 1, 0, 1])
    dates = ["2020-01-01", None, "2020-02-01", "2020-03-01", "2020-04-01", "2020-05-01"]

    with pytest.raises(ValueError, match="missing or unparseable"):
        chronological_split(X, y, dates)
