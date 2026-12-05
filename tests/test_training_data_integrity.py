"""Regression tests for safe alternative-data integration and evaluation reporting."""
import numpy as np
import pandas as pd

from src import train_model


def test_alternative_data_is_not_attached_without_a_shared_identifier(tmp_path, monkeypatch, caplog):
    path = tmp_path / "alternative_data.csv"
    pd.DataFrame({
        "customer_id": [1, 2],
        "mobile_usage_score": [80, 90],
        "digital_txn_count": [10, 20],
        "utility_payment_score": [70, 75],
        "employment_stability": [5, 8],
    }).to_csv(path, index=False)
    monkeypatch.setattr(train_model, "ALTERNATIVE_DATA_PATH", str(path))

    loans = pd.DataFrame({"loan_amnt": [1000, 2000], "loan_status": [0, 1]})
    result = train_model._load_alternative_data(loans)

    assert len(result) == len(loans)
    assert (result["mobile_usage_score"] == 0).all()
    assert (result["employment_stability"] == 0).all()
    assert "NOT INTEGRATED" in caplog.text


def test_alternative_data_join_requires_unique_external_keys(tmp_path, monkeypatch, caplog):
    path = tmp_path / "alternative_data.csv"
    pd.DataFrame({
        "customer_id": [7, 7],
        "mobile_usage_score": [80, 90],
        "digital_txn_count": [10, 20],
        "utility_payment_score": [70, 75],
        "employment_stability": [5, 8],
    }).to_csv(path, index=False)
    monkeypatch.setattr(train_model, "ALTERNATIVE_DATA_PATH", str(path))

    loans = pd.DataFrame({"customer_id": [7], "loan_amnt": [1000]})
    result = train_model._load_alternative_data(loans)

    assert len(result) == 1
    assert result.loc[0, "mobile_usage_score"] == 0
    assert "duplicate" in caplog.text.lower()


def test_alternative_data_joins_on_verified_unique_key(tmp_path, monkeypatch):
    path = tmp_path / "alternative_data.csv"
    pd.DataFrame({
        "customer_id": [7, 8],
        "mobile_usage_score": [80, 90],
        "digital_txn_count": [10, 20],
        "utility_payment_score": [70, 75],
        "employment_stability": [5, 8],
    }).to_csv(path, index=False)
    monkeypatch.setattr(train_model, "ALTERNATIVE_DATA_PATH", str(path))

    loans = pd.DataFrame({"customer_id": [7, 7, 9], "loan_amnt": [1000, 1200, 1500]})
    result = train_model._load_alternative_data(loans)

    assert len(result) == len(loans)
    assert result.loc[0, "mobile_usage_score"] == 80
    assert result.loc[1, "mobile_usage_score"] == 80
    assert pd.isna(result.loc[2, "mobile_usage_score"])
