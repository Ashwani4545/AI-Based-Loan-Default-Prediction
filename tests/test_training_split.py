import numpy as np
import pandas as pd

import src.train_model as training


def test_split_fits_imputer_on_training_rows_only(monkeypatch):
    # The held-out row has an extreme value and a missing value. It must not
    # influence the median used to impute the training/test partitions.
    X = pd.DataFrame({"income": [1.0, 3.0, 1000.0, np.nan]}, index=[0, 1, 2, 3])
    y = pd.Series([0, 0, 1, 1], index=X.index)

    def deterministic_split(X_arg, y_arg, **kwargs):
        return (
            X_arg.loc[[0, 1]].copy(),
            X_arg.loc[[2, 3]].copy(),
            y_arg.loc[[0, 1]].copy(),
            y_arg.loc[[2, 3]].copy(),
        )

    monkeypatch.setattr(training, "train_test_split", deterministic_split)
    X_train, X_test, y_train, y_test, imputer = training.split(X, y)

    assert X_train["income"].tolist() == [1.0, 3.0]
    # Training median is 2.0; test missing value must use that value.
    assert X_test.loc[3, "income"] == 2.0
    assert y_train.tolist() == [0, 0]
    assert y_test.tolist() == [1, 1]
    assert imputer.statistics_[0] == 2.0
