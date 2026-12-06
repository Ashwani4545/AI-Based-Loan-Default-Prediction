# src/evaluate_model.py
"""
Evaluate the saved champion on the deterministic held-out test split.

This reuses the training preprocessing/split functions without fitting a model.
Fairness, calibration and score-distribution diagnostics are post-hoc checks;
they do not change the model, threshold, or deployment decision.
"""
import json
import logging
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, brier_score_loss,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.config import MODEL_PATH, METRICS_PATH, PROCESSED_DATA_PATH, SENSITIVE_COLUMN
from src.train_model import load_and_preprocess, split
from src.model_validation import expected_calibration_error, population_stability_index
from src.fairness_audit import audit_group_fairness, write_fairness_report

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)


def evaluate() -> dict:
    model = joblib.load(MODEL_PATH)

    # Recreate exactly the deterministic split and train-only imputation used
    # by training. This is data preparation only: no model is fitted or tuned.
    X, y, _ = load_and_preprocess()
    X_train, _X_val, X_test, _y_train, _y_val, y_test, _imputer = split(X, y)

    expected = list(getattr(model, "feature_names_in_", X_test.columns))
    if hasattr(model, "get_booster"):
        booster_features = model.get_booster().feature_names
        if booster_features:
            expected = list(booster_features)

    missing = [name for name in expected if name not in X_test.columns]
    extra = [name for name in X_test.columns if name not in expected]
    if missing:
        raise ValueError(
            "Evaluation features do not match the trained model. "
            f"Missing: {missing[:10]}"
        )
    X_train = X_train.reindex(columns=expected).astype("float32")
    X_test = X_test.reindex(columns=expected).astype("float32")
    if extra:
        log.info("Ignoring %d features not used by the saved model", len(extra))

    # Use the operating threshold already saved with the champion.
    try:
        with open(METRICS_PATH, encoding="utf-8") as fh:
            training_metrics = json.load(fh)
        threshold = float(training_metrics["decision_threshold"])
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "No valid saved decision_threshold found. Use the threshold saved with the champion."
        ) from exc
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Invalid saved decision threshold: {threshold}")

    train_probs = model.predict_proba(X_train)[:, 1]
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)
    labels = np.unique(y_test)
    if len(labels) != 2:
        raise ValueError("Held-out evaluation requires both target classes.")

    tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
    metrics = {
        "model_name": training_metrics.get("model_name", "saved_champion"),
        "evaluation_split": "deterministic_stratified_holdout",
        "evaluation_rows": int(len(y_test)),
        "decision_threshold": round(threshold, 6),
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "brier_score": round(float(brier_score_loss(y_test, probs)), 4),
        "expected_calibration_error": round(float(expected_calibration_error(y_test, probs)), 4),
        "prediction_score_psi_train_vs_test": round(
            float(population_stability_index(train_probs, probs)), 4
        ),
        "prediction_score_psi_interpretation": (
            "Static train/test score-distribution comparison; not a temporal production drift measure."
        ),
        "confusion_matrix": {
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
        },
    }

    # Group attributes are used only for post-hoc diagnostics, never as inputs.
    fairness_columns = [
        column.strip()
        for column in os.environ.get("FAIRNESS_COLUMNS", SENSITIVE_COLUMN).split(",")
        if column.strip()
    ]
    source_groups = pd.read_csv(
        PROCESSED_DATA_PATH, usecols=lambda column: column in fairness_columns
    )
    fairness_report = {
        "evaluation_split": "untouched_stratified_test",
        "requested_group_columns": fairness_columns,
        "unavailable_group_columns": [
            column for column in fairness_columns if column not in source_groups.columns
        ],
        "audits": {},
    }
    for column in fairness_columns:
        if column in source_groups.columns:
            fairness_report["audits"][column] = audit_group_fairness(
                y_test, probs, source_groups.loc[X_test.index, column],
                threshold=threshold,
                min_group_size=int(os.environ.get("FAIRNESS_MIN_GROUP_SIZE", "30")),
            )
    report_path = Path(__file__).resolve().parent.parent / "fairness_report.json"
    write_fairness_report(fairness_report, report_path)
    metrics["fairness_audit"] = {
        "status": "generated" if fairness_report["audits"] else "no_requested_group_columns_available",
        "report": "fairness_report.json",
        "audited_columns": list(fairness_report["audits"]),
    }

    print("\\n" + "=" * 52 + "\\n  HELD-OUT MODEL EVALUATION\\n" + "=" * 52)
    for key in (
        "accuracy", "precision", "recall", "f1_score", "roc_auc",
        "brier_score", "expected_calibration_error", "prediction_score_psi_train_vs_test",
    ):
        print(f"  {key:<40}: {metrics[key]:.4f}")
    print(f"  Threshold   : {threshold:.6f}")
    print(f"  Test rows   : {len(y_test)}")
    print(f"\\n  Confusion Matrix: TN={tn} FP={fp} FN={fn} TP={tp}")
    print(classification_report(y_test, preds, zero_division=0))

    with open(METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=4)
    log.info("Held-out metrics saved to %s", METRICS_PATH)
    return metrics


if __name__ == "__main__":
    evaluate()
