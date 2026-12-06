"""Offline model-output validation helpers; no training or model promotion."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss

from src.fairness_audit import audit_group_fairness


def _validated_arrays(y_true, probabilities):
    y = np.asarray(y_true, dtype=int).reshape(-1)
    p = np.asarray(probabilities, dtype=float).reshape(-1)
    if len(y) != len(p) or len(y) == 0:
        raise ValueError("Labels and probabilities must have the same non-zero length.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must contain only binary values 0 and 1.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be finite values between 0 and 1.")
    return y, p


def expected_calibration_error(y_true, probabilities, bins=10):
    """Weighted absolute calibration gap across equal-width PD bins."""
    y, p = _validated_arrays(y_true, probabilities)
    if not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be a positive integer.")
    bucket = np.minimum((p * bins).astype(int), bins - 1)
    error = 0.0
    for index in range(bins):
        mask = bucket == index
        if mask.any():
            error += float(mask.mean()) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(error)


def population_stability_index(reference_probabilities, current_probabilities, bins=10, epsilon=1e-6):
    """Calculate PSI using reference-quantile buckets and smoothed proportions."""
    reference = np.asarray(reference_probabilities, dtype=float).reshape(-1)
    current = np.asarray(current_probabilities, dtype=float).reshape(-1)
    for name, values in (("reference", reference), ("current", current)):
        if len(values) == 0 or not np.isfinite(values).all():
            raise ValueError(f"{name} probabilities must be non-empty and finite.")
        if ((values < 0) | (values > 1)).any():
            raise ValueError(f"{name} probabilities must be between 0 and 1.")
    if not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be a positive integer.")
    if not 0 < epsilon < 1:
        raise ValueError("epsilon must be between 0 and 1.")
    quantiles = np.linspace(0.0, 1.0, bins + 1)[1:-1]
    edges = np.unique(np.quantile(reference, quantiles))
    ref_counts = np.bincount(np.digitize(reference, edges), minlength=len(edges) + 1)
    cur_counts = np.bincount(np.digitize(current, edges), minlength=len(edges) + 1)
    expected = ref_counts / len(reference) + epsilon
    actual = cur_counts / len(current) + epsilon
    expected /= expected.sum()
    actual /= actual.sum()
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def validate_prediction_sample(
    y_true, probabilities, reference_probabilities=None, groups=None,
    threshold=0.5, min_group_size=30, calibration_bins=10, stability_bins=10,
):
    """Return offline quality diagnostics without making deployment decisions."""
    y, p = _validated_arrays(y_true, probabilities)
    if not 0 <= float(threshold) <= 1:
        raise ValueError("threshold must be between 0 and 1.")
    report = {
        "evaluation_rows": int(len(y)),
        "brier_score": float(brier_score_loss(y, p)),
        "expected_calibration_error": expected_calibration_error(y, p, bins=calibration_bins),
        "decision_threshold": float(threshold),
        "stability_psi": None,
        "fairness_screening": None,
        "interpretation": (
            "Diagnostic metrics only. Institution-approved thresholds, mature outcomes, "
            "and legal/compliance review are required before operational decisions."
        ),
    }
    if reference_probabilities is not None:
        report["stability_psi"] = population_stability_index(
            reference_probabilities, p, bins=stability_bins
        )
    if groups is not None:
        report["fairness_screening"] = audit_group_fairness(
            y, p, groups, threshold=threshold, min_group_size=min_group_size
        )
    return report
