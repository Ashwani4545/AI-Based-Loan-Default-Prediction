"""Outcome-based PD monitoring; alerts never launch retraining or promotion.

Only independently verified outcomes and the original model_probability are
used. Rule-adjusted display probabilities and predicted verdicts are excluded.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score, brier_score_loss, f1_score, log_loss,
    precision_score, recall_score, roc_auc_score,
)
from utils.config import HISTORY_PATH

log = logging.getLogger(__name__)
MIN_VERIFIED_OBSERVATIONS = 30
DEFAULT_ALERT_THRESHOLDS = {
    "brier_score_max": 0.25,
    "ece_max": 0.10,
    "roc_auc_min": 0.60,
}


def _calibration_error(y_true, probabilities, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    bucket = np.minimum(np.digitize(probabilities, edges[1:-1]), bins - 1)
    error = 0.0
    for index in range(bins):
        mask = bucket == index
        if mask.any():
            error += float(mask.mean()) * abs(
                float(probabilities[mask].mean()) - float(y_true[mask].mean())
            )
    return float(error)


def evaluate_verified_predictions(records, threshold=0.5):
    """Evaluate independently verified outcomes; return insufficient-data status."""
    if not 0 < threshold < 1:
        raise ValueError("threshold must be strictly between 0 and 1.")
    labels, probabilities = [], []
    for row in records:
        if not isinstance(row, dict) or row.get("outcome_verified") is not True:
            continue
        try:
            outcome = int(row.get("actual_outcome"))
            # The Flask application stores this field as percentage points.
            probability = float(row.get("model_probability")) / 100.0
        except (TypeError, ValueError):
            continue
        if outcome not in (0, 1) or not np.isfinite(probability):
            continue
        if not 0 <= probability <= 1:
            continue
        labels.append(outcome)
        probabilities.append(probability)

    count = len(labels)
    result = {
        "status": "insufficient_data",
        "verified_observations": count,
        "minimum_observations": MIN_VERIFIED_OBSERVATIONS,
        "metrics": None,
        "alerts": [],
        "note": "Only outcome_verified=true and model_probability are evaluated.",
    }
    if count < MIN_VERIFIED_OBSERVATIONS:
        return result

    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    predicted = (p >= threshold).astype(int)
    metrics = {
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "expected_calibration_error": _calibration_error(y, p),
        "precision_at_threshold": float(precision_score(y, predicted, zero_division=0)),
        "recall_at_threshold": float(recall_score(y, predicted, zero_division=0)),
        "f1_at_threshold": float(f1_score(y, predicted, zero_division=0)),
        "decision_threshold": float(threshold),
        "positive_rate": float(y.mean()),
        "mean_predicted_pd": float(p.mean()),
    }
    if np.unique(y).size == 2:
        metrics["roc_auc"] = float(roc_auc_score(y, p))
        metrics["pr_auc"] = float(average_precision_score(y, p))
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None

    alerts = []
    if metrics["brier_score"] > DEFAULT_ALERT_THRESHOLDS["brier_score_max"]:
        alerts.append("brier_score_above_threshold")
    if metrics["expected_calibration_error"] > DEFAULT_ALERT_THRESHOLDS["ece_max"] + 1e-12:
        alerts.append("calibration_error_above_threshold")
    if metrics["roc_auc"] is not None and metrics["roc_auc"] < DEFAULT_ALERT_THRESHOLDS["roc_auc_min"]:
        alerts.append("roc_auc_below_threshold")

    result.update({
        "status": "alert" if alerts else "healthy",
        "metrics": metrics,
        "alerts": alerts,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "alert_thresholds": DEFAULT_ALERT_THRESHOLDS,
    })
    return result


def monitor_health(history_path=HISTORY_PATH, output_path=None, threshold=0.5):
    """Read prediction history, evaluate verified PDs, and save a monitoring report."""
    path = Path(history_path)
    try:
        with path.open(encoding="utf-8") as handle:
            history = json.load(handle)
    except (OSError, json.JSONDecodeError, TypeError) as exc:
        log.warning("Could not load prediction history: %s", exc)
        return {"status": "unavailable", "reason": str(exc)}

    if not isinstance(history, list):
        return {"status": "unavailable", "reason": "Prediction history must be a JSON list."}

    report = evaluate_verified_predictions(history, threshold=threshold)
    if report["status"] == "alert":
        log.warning("PD monitoring alert: %s", ", ".join(report["alerts"]))
    elif report["status"] == "insufficient_data":
        log.info("PD monitoring requires %d verified outcomes; found %d.",
                 report["minimum_observations"], report["verified_observations"])
    else:
        log.info("PD monitoring thresholds not breached across %d verified outcomes.",
                 report["verified_observations"])

    if output_path is None:
        output_path = Path(HISTORY_PATH).parent / "model_health_report.json"
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    monitor_health()
