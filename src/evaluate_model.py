# src/evaluate_model.py
"""
Evaluate the saved champion on the deterministic held-out test split.

This deliberately reuses the training preprocessing/split functions. Evaluating
on the full processed dataset would include training rows and produce optimistic
metrics; using model.predict() would also ignore the selected operating threshold.
"""
import json
import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.config import MODEL_PATH, METRICS_PATH
from src.train_model import load_and_preprocess, split

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)


def evaluate() -> dict:
    model = joblib.load(MODEL_PATH)

    # Recreate exactly the same stratified split and train-only imputation used
    # by training. Do not fit or tune anything on the held-out test partition.
    X, y, _ = load_and_preprocess()
    _, _, X_test, _, _, y_test, _ = split(X, y)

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
    X_test = X_test.reindex(columns=expected).astype("float32")
    if extra:
        log.info("Ignoring %d features not used by the saved model", len(extra))

    # Use the operating threshold selected and persisted during training.
    try:
        with open(METRICS_PATH, encoding="utf-8") as fh:
            training_metrics = json.load(fh)
        threshold = float(training_metrics["decision_threshold"])
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "No valid saved decision_threshold found. Retrain the model first."
        ) from exc
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Invalid saved decision threshold: {threshold}")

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
        "confusion_matrix": {
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
        },
    }

    print("\\n" + "=" * 52 + "\\n  HELD-OUT MODEL EVALUATION\\n" + "=" * 52)
    for key in ("accuracy", "precision", "recall", "f1_score", "roc_auc"):
        print(f"  {key.capitalize():<12}: {metrics[key]:.4f}")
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
