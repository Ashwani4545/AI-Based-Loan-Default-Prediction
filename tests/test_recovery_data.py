import pandas as pd
import pytest

from src.recovery_data import build_lgd_observations, summarize_lgd_by_vintage


def sample_records():
    return pd.DataFrame({
        "loan_id": ["loan-a", "loan-b"],
        "default_date": ["2023-01-15", "2023-02-10"],
        "ead_at_default": [1000.0, 2000.0],
        "gross_recoveries": [600.0, 1000.0],
        "recovery_costs": [20.0, 40.0],
        "observation_end_date": ["2024-02-01", "2024-03-01"],
        "outcome_verified": [True, "yes"],
    })


def test_builds_empirical_lgd_after_seasoning():
    result = build_lgd_observations(sample_records(), min_seasoning_months=12)
    assert result["lgd"].tolist() == pytest.approx([0.42, 0.52])
    assert result["default_vintage"].tolist() == ["2023-01", "2023-02"]


def test_vintage_summary_uses_exposure_weighting():
    result = build_lgd_observations(sample_records())
    summary = summarize_lgd_by_vintage(result)
    assert summary["exposure_weighted_lgd"].tolist() == pytest.approx([0.42, 0.52])
    assert summary["loan_count"].tolist() == [1, 1]


def test_rejects_unverified_outcomes():
    data = sample_records()
    data.loc[0, "outcome_verified"] = False
    with pytest.raises(ValueError, match="Unverified"):
        build_lgd_observations(data)


def test_rejects_insufficient_recovery_seasoning():
    data = sample_records()
    data.loc[0, "observation_end_date"] = "2023-10-01"
    with pytest.raises(ValueError, match="less than 12 months"):
        build_lgd_observations(data)


def test_rejects_duplicate_loan_ids():
    data = sample_records()
    data.loc[1, "loan_id"] = "loan-a"
    with pytest.raises(ValueError, match="unique"):
        build_lgd_observations(data)


def test_rejects_invalid_recovery_amounts_without_clipping():
    data = sample_records()
    data.loc[0, "recovery_costs"] = 700
    with pytest.raises(ValueError, match="outside"):
        build_lgd_observations(data)


def test_rejects_missing_required_columns():
    with pytest.raises(ValueError, match="missing required columns"):
        build_lgd_observations(pd.DataFrame({"loan_id": ["x"]}))
