"""Regression tests for training-data integrity; these tests never fit a model."""

import numpy as np
import pandas as pd

from src import train_model


def test_alternative_data_is_not_joined_by_row_order_when_no_key(monkeypatch, caplog):
    loans = pd.DataFrame({"loan_amnt": [1000, 2000], "customer": ["a", "b"]})
    alternative = pd.DataFrame({
        "customer_id": [1, 2],
        "mobile_usage_score": [80, 90],
        "digital_txn_count": [10, 20],
        "utility_payment_score": [70, 80],
        "employment_stability": [5, 8],
    })
    monkeypatch.setattr(train_model, "ALTERNATIVE_DATA_PATH", "unused.csv")
    monkeypatch.setattr(pd, "read_csv", lambda *_args, **_kwargs: alternative.copy())

    result = train_model._load_alternative_data(loans)

    assert len(result) == len(loans)
    assert result["mobile_usage_score"].tolist() == [0.0, 0.0]
    assert "no shared customer identifier" in caplog.text.lower()


def test_alternative_data_joins_only_on_shared_unique_key(monkeypatch):
    loans = pd.DataFrame({"customer_id": [1, 2, 3], "loan_amnt": [1000, 2000, 3000]})
    alternative = pd.DataFrame({
        "customer_id": [1, 3],
        "mobile_usage_score": [80, 90],
        "digital_txn_count": [10, 20],
        "utility_payment_score": [70, 80],
        "employment_stability": [5, 8],
    })
    monkeypatch.setattr(train_model, "ALTERNATIVE_DATA_PATH", "unused.csv")
    monkeypatch.setattr(pd, "read_csv", lambda *_args, **_kwargs: alternative.copy())

    result = train_model._load_alternative_data(loans)

    assert result.loc[0, "mobile_usage_score"] == 80
    assert pd.isna(result.loc[1, "mobile_usage_score"])
    assert result.loc[2, "mobile_usage_score"] == 90


def test_duplicate_alternative_keys_are_rejected(monkeypatch, caplog):
    loans = pd.DataFrame({"customer_id": [1, 2], "loan_amnt": [1000, 2000]})
    alternative = pd.DataFrame({"customer_id": [1, 1], "mobile_usage_score": [80, 90]})
    monkeypatch.setattr(train_model, "ALTERNATIVE_DATA_PATH", "unused.csv")
    monkeypatch.setattr(pd, "read_csv", lambda *_args, **_kwargs: alternative.copy())

    result = train_model._load_alternative_data(loans)

    assert result["mobile_usage_score"].tolist() == [0.0, 0.0]
    assert "duplicate" in caplog.text.lower()


class FixedProbabilityModel:
    def predict_proba(self, frame):
        probabilities = np.asarray(frame["probability"], dtype=float)
        return np.column_stack([1 - probabilities, probabilities])


def test_decision_threshold_uses_validation_not_test_labels():
    model = FixedProbabilityModel()
    X_train = pd.DataFrame({"probability": [0.1, 0.8, 0.2, 0.7]})
    y_train = pd.Series([0, 1, 0, 1])
    X_val = pd.DataFrame({"probability": [0.05, 0.2, 0.6, 0.9]})
    y_val = pd.Series([0, 0, 1, 1])
    X_test = pd.DataFrame({"probability": [0.15, 0.85, 0.4, 0.7]})

    first = train_model.evaluate(
        model, X_train, y_train, X_val, y_val, X_test, pd.Series([0, 1, 0, 1])
    )
    second = train_model.evaluate(
        model, X_train, y_train, X_val, y_val, X_test, pd.Series([1, 0, 1, 0])
    )

    assert first["decision_threshold"] == second["decision_threshold"]
