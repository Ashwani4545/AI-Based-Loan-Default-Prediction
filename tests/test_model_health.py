import pytest

from monitoring.model_health import evaluate_verified_predictions


def records(count=40):
    return [
        {
            "outcome_verified": True,
            "actual_outcome": index % 2,
            "model_probability": 10 if index % 2 == 0 else 90,
            "probability": 99,  # display/rule-adjusted probability must be ignored
            "verdict": "Default" if index % 2 else "Repaid",
        }
        for index in range(count)
    ]


def test_uses_only_verified_outcomes_and_original_model_probability():
    rows = records()
    rows[0]["outcome_verified"] = False
    result = evaluate_verified_predictions(rows)
    assert result["verified_observations"] == 39
    assert result["metrics"]["mean_predicted_pd"] == pytest.approx(
        sum(0.1 if i % 2 == 0 else 0.9 for i in range(1, 40)) / 39
    )


def test_insufficient_verified_sample_does_not_claim_health():
    result = evaluate_verified_predictions(records(20))
    assert result["status"] == "insufficient_data"
    assert result["metrics"] is None


def test_good_predictions_produce_performance_metrics():
    result = evaluate_verified_predictions(records(40))
    assert result["status"] == "healthy"
    assert result["metrics"]["roc_auc"] == pytest.approx(1.0)
    assert result["metrics"]["brier_score"] == pytest.approx(0.01)


def test_calibration_threshold_boundary_is_not_a_false_alert():
    result = evaluate_verified_predictions(records(40))
    assert result["metrics"]["expected_calibration_error"] == pytest.approx(0.10)
    assert "calibration_error_above_threshold" not in result["alerts"]


def test_calibration_error_above_threshold_still_alerts():
    rows = [
        {"outcome_verified": True, "actual_outcome": 0, "model_probability": 20}
        for _ in range(40)
    ]
    result = evaluate_verified_predictions(rows)
    assert result["status"] == "alert"
    assert "calibration_error_above_threshold" in result["alerts"]


def test_invalid_probability_is_ignored():
    rows = records(40)
    rows[0]["model_probability"] = 140
    result = evaluate_verified_predictions(rows)
    assert result["verified_observations"] == 39


def test_threshold_must_be_valid():
    with pytest.raises(ValueError):
        evaluate_verified_predictions(records(), threshold=1.0)
