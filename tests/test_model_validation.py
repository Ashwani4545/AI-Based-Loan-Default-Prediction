import numpy as np
import pytest

from src.model_validation import (
    expected_calibration_error,
    population_stability_index,
    validate_prediction_sample,
)


def test_calibration_error_is_zero_for_perfectly_calibrated_bins():
    assert expected_calibration_error([0, 1], [0.0, 1.0], bins=2) == pytest.approx(0.0)


def test_calibration_error_rejects_invalid_probabilities():
    with pytest.raises(ValueError, match="between 0 and 1"):
        expected_calibration_error([0, 1], [0.2, 1.2])


def test_population_stability_is_near_zero_for_same_distribution():
    values = np.linspace(0.01, 0.99, 100)
    assert population_stability_index(values, values, bins=10) == pytest.approx(0.0, abs=1e-12)


def test_population_stability_detects_distribution_shift():
    reference = np.linspace(0.01, 0.30, 200)
    current = np.linspace(0.70, 0.99, 200)
    assert population_stability_index(reference, current, bins=10) > 0.5


def test_combined_validation_includes_fairness_and_stability():
    report = validate_prediction_sample(
        [0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8],
        reference_probabilities=[0.1, 0.2, 0.8, 0.9],
        groups=["A", "A", "B", "B"], min_group_size=2,
    )
    assert report["brier_score"] == pytest.approx(0.025)
    assert report["stability_psi"] is not None
    assert set(report["fairness_screening"]["groups"]) == {"A", "B"}
