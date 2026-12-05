import pandas as pd
import pytest

from src.prediction_reliability import assess_prediction_reliability


def test_flags_near_threshold_and_out_of_range_values():
    reference = pd.DataFrame({
        "annual_inc": list(range(1000, 1100)),
        "purpose": ["debt"] * 100,
    })
    result = assess_prediction_reliability(
        {"annual_inc": 1000000, "purpose": "new_value"},
        reference, 0.51, decision_threshold=0.5,
    )
    assert result["human_review_recommended"] is True
    assert "prediction_near_decision_threshold" in result["flags"]
    assert "input_outside_reference_distribution" in result["flags"]
    assert "unseen_categorical_values" in result["flags"]


def test_challenger_disagreement_is_reported():
    reference = pd.DataFrame({"annual_inc": list(range(1000, 1100))})
    result = assess_prediction_reliability(
        {"annual_inc": 1050}, reference, 0.2, challenger_probability=0.5,
    )
    assert result["champion_challenger_disagreement"] == 0.3
    assert "champion_challenger_disagreement" in result["flags"]


def test_rejects_invalid_probabilities():
    with pytest.raises(ValueError):
        assess_prediction_reliability({}, pd.DataFrame(), 1.5)
