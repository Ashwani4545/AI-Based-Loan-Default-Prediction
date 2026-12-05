"""Outcome-verified feedback ingestion for loan-default training.

Predicted labels are never ground truth. Only outcomes explicitly marked as
verified and recorded separately from the model prediction can enter training.
"""
from __future__ import annotations
import json
import logging
import os
import tempfile
from pathlib import Path
import pandas as pd
from utils.config import HISTORY_PATH, PROCESSED_DATA_PATH, TARGET_COLUMN

log = logging.getLogger(__name__)
FEATURE_COLUMNS = [
    "loan_amnt", "int_rate", "installment", "annual_inc", "dti",
    "fico_range_low", "fico_range_high", "open_acc", "revol_bal",
    "revol_util", "total_acc", "delinq_2yrs", "inq_last_6mths",
    "pub_rec", "bc_open_to_buy", "bc_util", "term", "grade",
    "sub_grade", "emp_length", "home_ownership", "verification_status",
    "purpose", "addr_state", "initial_list_status",
]

def _normalise_outcome(value):
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)
    labels = {
        "repay": 0, "repaid": 0, "fully paid": 0, "fully_paid": 0,
        "default": 1, "charged off": 1, "charged_off": 1,
    }
    if isinstance(value, str):
        return labels.get(value.strip().lower())
    return None

def build_feedback_dataset():
    """Return only records with independently verified loan outcomes."""
    try:
        with open(HISTORY_PATH, encoding="utf-8") as handle:
            history = json.load(handle)
    except (OSError, json.JSONDecodeError, TypeError) as exc:
        log.warning("Could not read prediction history for feedback: %s", exc)
        return None

    rows = []
    for entry in history if isinstance(history, list) else []:
        if not isinstance(entry, dict) or entry.get("outcome_verified") is not True:
            continue
        # Never fall back to prediction: that is a model output, not ground truth.
        outcome = _normalise_outcome(entry.get("actual_outcome", entry.get("actual_loan_status")))
        raw = entry.get("raw_input")
        if outcome is None or not isinstance(raw, dict):
            continue
        row = {column: raw.get(column) for column in FEATURE_COLUMNS}
        row[TARGET_COLUMN] = outcome
        if any(row.get(column) is None for column in FEATURE_COLUMNS):
            log.info("Skipping verified outcome with incomplete feature data.")
            continue
        rows.append(row)

    if not rows:
        return None
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS + [TARGET_COLUMN])

def update_training_data(feedback_df: pd.DataFrame) -> bool:
    """Append only when feedback has the complete existing training schema."""
    if feedback_df is None or feedback_df.empty:
        return False
    path = Path(PROCESSED_DATA_PATH)
    if not path.exists():
        log.error("Processed training data does not exist; refusing feedback append.")
        return False
    try:
        base_df = pd.read_csv(path)
        required = set(base_df.columns)
        if not required.issubset(feedback_df.columns):
            missing = sorted(required - set(feedback_df.columns))
            log.warning("Feedback rows lack training columns %s; not appending.", missing)
            return False
        if TARGET_COLUMN not in feedback_df.columns or feedback_df[TARGET_COLUMN].isna().any():
            return False
        additions = feedback_df.loc[:, base_df.columns].copy()
        combined = pd.concat([base_df, additions], ignore_index=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=str(path.parent))
        os.close(fd)
        try:
            combined.to_csv(temp_name, index=False)
            os.replace(temp_name, path)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)
        return True
    except Exception:
        log.exception("Failed to append verified feedback.")
        return False
