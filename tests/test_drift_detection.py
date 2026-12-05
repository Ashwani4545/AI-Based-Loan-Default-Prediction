import numpy as np
import pandas as pd
import pytest

from monitoring.drift_detection import (
    FEATURE_COLUMNS,
    MIN_SAMPLE_SIZE,
    build_current_dataframe,
    calculate_psi,
    detect_drift,
)


def test_psi_uses_reference_scale_and_detects_location_shift():
    reference = np.linspace(0, 99, 1000)
    current = reference + 100

    assert calculate_psi(reference, current) > 0.25


def test_psi_is_low_for_same_distribution():
    reference = np.linspace(0, 99, 1000)
    current = reference.copy()

    assert calculate_psi(reference, current) < 0.01


def test_psi_handles_constant_reference_and_shifted_current():
    reference = np.full(100, 500.0)
    current = np.full(100, 900.0)

    assert calculate_psi(reference, current) > 0.25


def test_psi_tracks_missingness_as_a_separate_bucket():
    reference = np.arange(100, dtype=float)
    current = np.array([np.nan] * 50 + list(range(50)), dtype=float)

    assert calculate_psi(reference, current) > 0.25


def test_psi_rejects_empty_samples():
    with pytest.raises(ValueError):
        calculate_psi([], [1, 2, 3])


def test_detect_drift_skips_small_samples():
    reference = pd.DataFrame({column: np.arange(MIN_SAMPLE_SIZE) for column in FEATURE_COLUMNS})
    current = reference.iloc[: MIN_SAMPLE_SIZE - 1]

    results, detected = detect_drift(reference, current)

    assert results == {}
    assert detected is False


def test_history_builder_does_not_replace_missing_values_with_zero():
    history = [
        {"raw_input": {"loan_amnt": "1000", "annual_inc": None}},
        {"raw_input": {"loan_amnt": "2000"}},
    ]

    current = build_current_dataframe(history)

    assert current.loc[0, "loan_amnt"] == 1000
    assert np.isnan(current.loc[0, "annual_inc"])
    assert np.isnan(current.loc[1, "annual_inc"])
    assert np.isnan(current.loc[1, "int_rate"])
