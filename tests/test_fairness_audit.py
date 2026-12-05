import pytest

from src.fairness_audit import audit_group_fairness


def test_group_metrics_and_small_group_suppression():
    y = [0, 1, 0, 1, 0, 1]
    probabilities = [0.1, 0.9, 0.8, 0.7, 0.2, 0.6]
    groups = ["A", "A", "A", "A", "B", "B"]
    report = audit_group_fairness(y, probabilities, groups, threshold=0.5, min_group_size=2)
    assert report["groups"]["A"]["support"] == 4
    assert report["groups"]["A"]["true_positive_rate"] == 1.0
    assert report["groups"]["A"]["false_positive_rate"] == 0.5
    assert report["groups"]["B"]["selection_rate"] == 0.5


def test_group_metrics_suppress_groups_below_minimum():
    report = audit_group_fairness([0, 1], [0.2, 0.8], ["tiny", "tiny"], min_group_size=3)
    assert report["groups"] == {}
    assert report["suppressed_group_count"] == 1


def test_invalid_probability_is_rejected():
    with pytest.raises(ValueError):
        audit_group_fairness([0], [1.2], ["A"])
