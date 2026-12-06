import json
import sqlite3
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "webapp"))
from model_approval import submit_request, decide_request, list_requests


def make_request(tmp_path):
    model, metrics, db = tmp_path/"candidate.pkl", tmp_path/"metrics.json", tmp_path/"approval.db"
    model.write_bytes(b"candidate model")
    metrics.write_text(json.dumps({"roc_auc":0.72}), encoding="utf-8")
    rid = submit_request(model, metrics, 1, "maker@example.test", "risk_manager",
                         "Candidate is ready for independent review.", db)
    return model, metrics, db, rid


def test_request_pending(tmp_path):
    _, _, db, rid = make_request(tmp_path)
    assert list_requests(db)[0]["request_id"] == rid
    assert list_requests(db)[0]["status"] == "pending"


def test_maker_cannot_approve(tmp_path):
    model, metrics, db, rid = make_request(tmp_path)
    with pytest.raises(ValueError, match="requester cannot"):
        decide_request(rid, "approved", model, metrics, 1, "maker@example.test",
                       "risk_manager", "Independent review rationale.", db)


def test_artifact_hash_is_rechecked(tmp_path):
    model, metrics, db, rid = make_request(tmp_path)
    model.write_bytes(b"tampered candidate")
    with pytest.raises(ValueError, match="artifact changed"):
        decide_request(rid, "approved", model, metrics, 2, "reviewer@example.test",
                       "compliance", "Reviewed candidate evidence.", db)


def test_decision_only_once(tmp_path):
    model, metrics, db, rid = make_request(tmp_path)
    decide_request(rid, "rejected", model, metrics, 2, "reviewer@example.test",
                   "compliance", "Further validation is required.", db)
    assert list_requests(db)[0]["status"] == "rejected"
    with pytest.raises(ValueError, match="already received"):
        decide_request(rid, "approved", model, metrics, 3, "other@example.test",
                       "admin", "Second decision is not allowed.", db)


def test_event_log_rejects_update_delete(tmp_path):
    _, _, db, _ = make_request(tmp_path)
    conn = sqlite3.connect(db)
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("UPDATE model_approval_events SET reason='tampered'")
    conn.rollback()
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("DELETE FROM model_approval_events")
    conn.close()

def test_configured_approval_database_path_is_used(tmp_path, monkeypatch):
    model = tmp_path / "candidate.pkl"
    metrics = tmp_path / "metrics.json"
    ledger = tmp_path / "persistent" / "approvals.db"
    model.write_bytes(b"candidate")
    metrics.write_text(json.dumps({"roc_auc": 0.8}), encoding="utf-8")
    monkeypatch.setenv("MODEL_APPROVAL_DATABASE_PATH", str(ledger))
    monkeypatch.delenv("AEGIS_DATABASE_PATH", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    submit_request(
        model, metrics, 10, "maker@example.test", "risk_manager",
        "Ready for an independent governance review.",
    )
    assert ledger.is_file()
