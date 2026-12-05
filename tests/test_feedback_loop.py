import json

import pandas as pd

import feedback_loop


def test_predictions_are_not_ground_truth(tmp_path, monkeypatch):
    history = [{
        "id": "p1",
        "prediction": "Default",
        "raw_input": {"loan_amnt": 1000},
        "actual_outcome": None,
    }]
    path = tmp_path / "history.json"
    path.write_text(json.dumps(history), encoding="utf-8")
    monkeypatch.setattr(feedback_loop, "HISTORY_PATH", str(path))

    assert feedback_loop.build_feedback_dataset() is None


def test_only_explicitly_verified_actual_outcomes_are_used(tmp_path, monkeypatch):
    raw = {column: 1 for column in feedback_loop.FEATURE_COLUMNS}
    history = [
        {
            "id": "unverified",
            "prediction": "Default",
            "actual_outcome": 1,
            "outcome_verified": False,
            "raw_input": raw,
        },
        {
            "id": "verified",
            "prediction": "Repay",
            "actual_outcome": 1,
            "outcome_verified": True,
            "raw_input": raw,
        },
    ]
    path = tmp_path / "history.json"
    path.write_text(json.dumps(history), encoding="utf-8")
    monkeypatch.setattr(feedback_loop, "HISTORY_PATH", str(path))

    result = feedback_loop.build_feedback_dataset()
    assert result is not None
    assert len(result) == 1
    assert result.iloc[0]["loan_status"] == 1


def test_incomplete_feedback_is_not_appended(tmp_path, monkeypatch):
    base_path = tmp_path / "training.csv"
    pd.DataFrame({"loan_amnt": [1000], "annual_inc": [50000], "loan_status": [0]}).to_csv(
        base_path, index=False
    )
    monkeypatch.setattr(feedback_loop, "PROCESSED_DATA_PATH", str(base_path))
    incomplete = pd.DataFrame({"loan_amnt": [2000], "loan_status": [1]})

    assert feedback_loop.update_training_data(incomplete) is False
    assert len(pd.read_csv(base_path)) == 1
