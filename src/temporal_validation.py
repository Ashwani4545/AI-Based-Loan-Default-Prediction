"""Leakage-aware chronological train/validation/test splitting.

The input dates must represent loan origination/vintage dates (for example,
LendingClub issue_d), not payment or outcome dates. Equal origination dates
are kept together so a vintage cannot straddle partitions.
"""
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer


def chronological_split(X, y, origination_dates, train_fraction=0.60,
                        validation_fraction=0.20):
    """Return imputed chronological partitions and split metadata.

    Rows with missing/unparseable dates are rejected rather than silently
    assigned to a partition. Boundaries are selected between unique dates.
    """
    dates = pd.to_datetime(pd.Series(origination_dates, index=X.index),
                           errors="coerce", format="mixed")
    if len(X) == 0 or len(X) != len(y) or len(X) != len(dates):
        raise ValueError("X, y, and origination_dates must be non-empty and equally sized.")
    if dates.isna().any():
        raise ValueError("Origination dates contain missing or unparseable values.")
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Split fractions must be between 0 and 1.")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must leave rows for the test partition.")

    unique_dates = np.array(sorted(dates.unique()))
    if len(unique_dates) < 3:
        raise ValueError("At least three distinct origination dates are required.")

    train_cut = max(1, int(np.floor(len(unique_dates) * train_fraction)))
    validation_cut = max(train_cut + 1, int(np.floor(
        len(unique_dates) * (train_fraction + validation_fraction)
    )))
    if validation_cut >= len(unique_dates):
        raise ValueError("Not enough distinct dates for non-empty validation and test periods.")

    train_end = unique_dates[train_cut - 1]
    validation_end = unique_dates[validation_cut - 1]
    train_mask = dates <= train_end
    validation_mask = (dates > train_end) & (dates <= validation_end)
    test_mask = dates > validation_end

    partitions = {
        "train": (X.loc[train_mask], y.loc[train_mask]),
        "validation": (X.loc[validation_mask], y.loc[validation_mask]),
        "test": (X.loc[test_mask], y.loc[test_mask]),
    }
    for name, (_, labels) in partitions.items():
        counts = Counter(np.asarray(labels, dtype=int))
        if len(counts) != 2 or counts.get(0, 0) == 0 or counts.get(1, 0) == 0:
            raise ValueError(
                f"{name} partition must contain both target classes; observed {dict(counts)}. "
                "Use more vintages or review the outcome window."
            )

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    X_train, y_train = partitions["train"]
    X_val, y_val = partitions["validation"]
    X_test, y_test = partitions["test"]
    X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=X.columns, index=X_train.index)
    X_val = pd.DataFrame(imputer.transform(X_val), columns=X.columns, index=X_val.index)
    X_test = pd.DataFrame(imputer.transform(X_test), columns=X.columns, index=X_test.index)

    metadata = {
        "strategy": "chronological_origination_vintage",
        "origination_date_column": "issue_d",
        "train_date_start": str(dates.loc[train_mask].min().date()),
        "train_date_end": str(dates.loc[train_mask].max().date()),
        "validation_date_start": str(dates.loc[validation_mask].min().date()),
        "validation_date_end": str(dates.loc[validation_mask].max().date()),
        "test_date_start": str(dates.loc[test_mask].min().date()),
        "test_date_end": str(dates.loc[test_mask].max().date()),
        "distinct_origination_dates": int(len(unique_dates)),
    }
    return X_train, X_val, X_test, y_train, y_val, y_test, imputer, metadata
