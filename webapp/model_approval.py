import hashlib
import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path


def _connect(db_path=None):
    configured_path = (
        db_path
        or os.environ.get("MODEL_APPROVAL_DATABASE_PATH")
        or os.environ.get("AEGIS_DATABASE_PATH")
    )
    if not configured_path and os.environ.get("DATABASE_URL"):
        raise RuntimeError(
            "Set MODEL_APPROVAL_DATABASE_PATH (or AEGIS_DATABASE_PATH) to a "
            "persistent SQLite file for the approval event ledger when DATABASE_URL is configured."
        )
    path = Path(configured_path or (Path(__file__).resolve().parent / "aegisbank.db")).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE IF NOT EXISTS model_approval_events (
        event_id INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT NOT NULL,
        event_type TEXT NOT NULL CHECK(event_type IN ('requested','approved','rejected')),
        actor_id TEXT NOT NULL, actor_email TEXT NOT NULL, actor_role TEXT NOT NULL,
        event_timestamp TEXT NOT NULL, candidate_sha256 TEXT NOT NULL,
        metrics_sha256 TEXT NOT NULL, reason TEXT NOT NULL)""")
    conn.execute("""CREATE TRIGGER IF NOT EXISTS approval_no_update BEFORE UPDATE ON model_approval_events
        BEGIN SELECT RAISE(ABORT, 'approval events are append-only'); END""")
    conn.execute("""CREATE TRIGGER IF NOT EXISTS approval_no_delete BEFORE DELETE ON model_approval_events
        BEGIN SELECT RAISE(ABORT, 'approval events are append-only'); END""")
    conn.commit()
    return conn


def _hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def submit_request(candidate_path, metrics_path, actor_id, actor_email, actor_role, reason, db_path=None):
    candidate, metrics = Path(candidate_path), Path(metrics_path)
    reason = (reason or "").strip()
    if not candidate.is_file():
        raise ValueError("Challenger model artifact is not available.")
    if not metrics.is_file():
        raise ValueError("Challenger validation metrics are not available.")
    if len(reason) < 12:
        raise ValueError("Provide a review rationale of at least 12 characters.")
    with metrics.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict) or not payload:
        raise ValueError("Challenger metrics must be a non-empty JSON object.")
    request_id = str(uuid.uuid4())
    conn = _connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("""INSERT INTO model_approval_events
            (request_id,event_type,actor_id,actor_email,actor_role,event_timestamp,candidate_sha256,metrics_sha256,reason)
            VALUES(?,?,?,?,?,?,?,?,?)""",
            (request_id,"requested",str(actor_id),actor_email,actor_role,datetime.now(timezone.utc).isoformat(),
             _hash(candidate),_hash(metrics),reason))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    return request_id


def decide_request(request_id, decision, candidate_path, metrics_path, actor_id, actor_email, actor_role, reason, db_path=None):
    decision, reason = (decision or "").strip().lower(), (reason or "").strip()
    if decision not in {"approved", "rejected"}:
        raise ValueError("Decision must be approved or rejected.")
    if len(reason) < 12:
        raise ValueError("Provide a decision rationale of at least 12 characters.")
    conn = _connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        rows = conn.execute("SELECT * FROM model_approval_events WHERE request_id=? ORDER BY event_id", (request_id,)).fetchall()
        if not rows or rows[0]["event_type"] != "requested":
            raise ValueError("Approval request was not found.")
        request = rows[0]
        if len(rows) != 1:
            raise ValueError("This request has already received a decision.")
        if str(actor_id) == request["actor_id"]:
            raise ValueError("Maker-checker rule: the requester cannot review their own request.")
        if not Path(candidate_path).is_file() or _hash(candidate_path) != request["candidate_sha256"]:
            raise ValueError("Challenger artifact changed after submission; create a new request.")
        if not Path(metrics_path).is_file() or _hash(metrics_path) != request["metrics_sha256"]:
            raise ValueError("Challenger metrics changed after submission; create a new request.")
        conn.execute("""INSERT INTO model_approval_events
            (request_id,event_type,actor_id,actor_email,actor_role,event_timestamp,candidate_sha256,metrics_sha256,reason)
            VALUES(?,?,?,?,?,?,?,?,?)""",
            (request_id,decision,str(actor_id),actor_email,actor_role,datetime.now(timezone.utc).isoformat(),
             request["candidate_sha256"],request["metrics_sha256"],reason))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def list_requests(db_path=None):
    conn = _connect(db_path)
    try:
        rows = conn.execute("SELECT * FROM model_approval_events ORDER BY event_id").fetchall()
    finally:
        conn.close()
    grouped = {}
    for row in rows:
        event = dict(row)
        group = grouped.setdefault(event["request_id"], {"request": None, "decision": None})
        if event["event_type"] == "requested":
            group["request"] = event
        else:
            group["decision"] = event
    output = []
    for request_id, group in grouped.items():
        req, dec = group["request"], group["decision"]
        if req:
            output.append({"request_id":request_id,"status":dec["event_type"] if dec else "pending",
                "requester":req["actor_email"],"requester_id":req["actor_id"],"requester_role":req["actor_role"],
                "requested_at":req["event_timestamp"],"candidate_sha256":req["candidate_sha256"],
                "decision_by":dec["actor_email"] if dec else None,"decision_at":dec["event_timestamp"] if dec else None,
                "decision_reason":dec["reason"] if dec else None})
    return sorted(output, key=lambda item:item["requested_at"], reverse=True)
