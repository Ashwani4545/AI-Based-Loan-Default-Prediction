import numpy as np
import pytest

from src.benchmark_models import choose_cost_sensitive_threshold, prediction_metrics


def test_cost_sensitive_threshold_uses_cost_ratio():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.4, 0.45, 0.9])

    conservative = choose_cost_sensitive_threshold(
        labels, probabilities, false_negative_cost=1, false_positive_cost=5
    )
    recall_focused = choose_cost_sensitive_threshold(
        labels, probabilities, false_negative_cost=5, false_positive_cost=1
    )

    assert conservative["threshold"] > recall_focused["threshold"]
    assert conservative["false_negative_cost"] == 1
    assert recall_focused["false_positive_cost"] == 1


def test_cost_sensitive_threshold_rejects_invalid_costs():
    with pytest.raises(ValueError):
        choose_cost_sensitive_threshold([0, 1], [0.2, 0.8], 0, 1)


def test_prediction_metrics_reports_confusion_matrix_and_calibration():
    result = prediction_metrics(
        [0, 0, 1, 1], [0.1, 0.8, 0.7, 0.9], threshold=0.5
    )

    assert result["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 0, "tp": 2}
    assert 0 <= result["brier_score"] <= 1
    assert result["rows"] == 4
