import numpy as np
import pandas as pd

import src.train_model as training


def test_split_fits_imputer_on_training_rows_only(monkeypatch):
    X = pd.DataFrame({"income": [1.0, 3.0, 1000.0, np.nan, 5.0, 7.0]}, index=range(6))
    y = pd.Series([0, 0, 1, 1, 0, 1], index=X.index)

    calls = {"count": 0}
    def deterministic_split(X_arg, y_arg, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            return X_arg.loc[[0, 1, 2, 3]], X_arg.loc[[4, 5]], y_arg.loc[[0, 1, 2, 3]], y_arg.loc[[4, 5]]
        return X_arg.loc[[0, 1]], X_arg.loc[[2, 3]], y_arg.loc[[0, 1]], y_arg.loc[[2, 3]]

    monkeypatch.setattr(training, "train_test_split", deterministic_split)
    X_train, X_val, X_test, y_train, y_val, y_test, imputer = training.split(X, y)

    assert X_train["income"].tolist() == [1.0, 3.0]
    assert X_val.loc[3, "income"] == 2.0
    assert X_test.loc[4, "income"] == 5.0
    assert imputer.statistics_[0] == 2.0
    assert y_train.tolist() == [0, 0]
    assert y_val.tolist() == [1, 1]
    assert y_test.tolist() == [0, 1]
