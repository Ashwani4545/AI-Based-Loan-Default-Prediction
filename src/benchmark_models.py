"""Calibrated challenger benchmark; never promotes or overwrites the champion.

Run explicitly with: python -m src.benchmark_models

All estimators are fitted on the training partition. Calibration uses
stratified folds within that partition. Candidate selection and cost-sensitive
threshold selection use validation data only. The test partition is evaluated
once, after selecting the challenger, and is never used for selection.
"""

import json
import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.train_model import load_and_preprocess
from src.temporal_validation import chronological_split
from utils.config import (
    CHALLENGER_METRICS_PATH,
    CHALLENGER_MODEL_PATH,
    RANDOM_STATE,
    PROCESSED_DATA_PATH,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)


def choose_cost_sensitive_threshold(y_true, probabilities, false_negative_cost=5.0,
                                    false_positive_cost=1.0):
    """Minimize validation misclassification cost over observed probability cutoffs."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    fn_cost = float(false_negative_cost)
    fp_cost = float(false_positive_cost)
    if len(y) == 0 or len(y) != len(p):
        raise ValueError("Labels and probabilities must be non-empty and equally sized.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be finite values in [0, 1].")
    if not np.isfinite([fn_cost, fp_cost]).all() or fn_cost <= 0 or fp_cost <= 0:
        raise ValueError("False-negative and false-positive costs must be positive.")

    # Evaluate every distinct score in O(n log n), without a quadratic threshold loop.
    thresholds = np.unique(np.concatenate(([0.0, 1.0], p)))
    sorted_all = np.sort(p)
    sorted_positive = np.sort(p[y == 1])
    total_positive = int((y == 1).sum())
    total_negative = int((y == 0).sum())
    predicted_positive = len(p) - np.searchsorted(sorted_all, thresholds, side="left")
    true_positive = total_positive - np.searchsorted(sorted_positive, thresholds, side="left")
    false_positive = predicted_positive - true_positive
    false_negative = total_positive - true_positive
    costs = fn_cost * false_negative + fp_cost * false_positive
    best = int(np.argmin(costs))
    return {
        "threshold": float(thresholds[best]),
        "validation_cost": float(costs[best]),
        "validation_cost_per_application": float(costs[best] / len(y)),
        "false_negative_cost": fn_cost,
        "false_positive_cost": fp_cost,
        "validation_false_negatives": int(false_negative[best]),
        "validation_false_positives": int(false_positive[best]),
    }


def prediction_metrics(y_true, probabilities, threshold, false_negative_cost=5.0, false_positive_cost=1.0):
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    pred = (p >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "rows": int(len(y)),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier_score": float(brier_score_loss(y, p)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "weighted_error_cost": float(false_negative_cost * fn + false_positive_cost * fp),
        "weighted_error_cost_per_application": float((false_negative_cost * fn + false_positive_cost * fp) / len(y)),
    }


def build_candidates(y_train):
    from lightgbm import LGBMClassifier

    positives = int((np.asarray(y_train) == 1).sum())
    negatives = int((np.asarray(y_train) == 0).sum())
    if positives == 0 or negatives == 0:
        raise ValueError("Training partition must contain both target classes.")
    imbalance = negatives / positives
    return {
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=2000, solver="lbfgs",
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_features="sqrt", min_samples_leaf=2,
            class_weight="balanced_subsample", n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "xgboost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
            scale_pos_weight=imbalance, eval_metric="aucpr",
            tree_method="hist", device="cpu", n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            class_weight="balanced", subsample=0.8, colsample_bytree=0.8,
            verbosity=-1, n_jobs=-1, random_state=RANDOM_STATE,
        ),
    }


def run_benchmark():
    false_negative_cost = float(os.environ.get("FALSE_NEGATIVE_COST", "5.0"))
    false_positive_cost = float(os.environ.get("FALSE_POSITIVE_COST", "1.0"))
    if false_negative_cost <= 0 or false_positive_cost <= 0:
        raise ValueError("FALSE_NEGATIVE_COST and FALSE_POSITIVE_COST must be positive.")

    X, y, _categorical_values = load_and_preprocess()
    # issue_d is removed from model features but retained here solely for
    # chronological cohort assignment. It is never passed to the estimator.
    date_frame = pd.read_csv(PROCESSED_DATA_PATH, usecols=["issue_d"])
    if len(date_frame) != len(X):
        raise ValueError(
            "Origination-date rows do not align with the processed feature matrix. "
            "Re-run preprocessing from the same source dataset."
        )
    X_train, X_val, X_test, y_train, y_val, y_test, _imputer, split_metadata = (
        chronological_split(X, y, date_frame["issue_d"])
    )
    calibration_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    candidates = build_candidates(y_train)
    fitted = {}
    validation_results = {}

    for name, estimator in candidates.items():
        log.info("Fitting and calibrating challenger: %s", name)
        calibrated = CalibratedClassifierCV(
            estimator=estimator,
            method="sigmoid",
            cv=calibration_cv,
            ensemble=False,
        )
        calibrated.fit(X_train, y_train)
        probabilities = calibrated.predict_proba(X_val)[:, 1]
        threshold_info = choose_cost_sensitive_threshold(
            y_val, probabilities, false_negative_cost, false_positive_cost
        )
        metrics = prediction_metrics(
            y_val, probabilities, threshold_info["threshold"],
            false_negative_cost, false_positive_cost,
        )
        validation_results[name] = {
            **metrics,
            "cost_sensitive_threshold": threshold_info,
            "calibration": "sigmoid",
        }
        fitted[name] = calibrated
        log.info(
            "%s validation: cost/application=%.4f PR-AUC=%.4f Brier=%.4f",
            name, threshold_info["validation_cost_per_application"],
            metrics["pr_auc"], metrics["brier_score"],
        )

    # Validation cost is the primary selection criterion. Brier score and PR-AUC
    # break ties; the test partition has no role in this decision.
    selected_name = min(
        validation_results,
        key=lambda name: (
            validation_results[name]["cost_sensitive_threshold"]["validation_cost_per_application"],
            validation_results[name]["brier_score"],
            -validation_results[name]["pr_auc"],
        ),
    )
    selected_model = fitted[selected_name]
    selected_threshold = validation_results[selected_name]["cost_sensitive_threshold"]["threshold"]

    # One final, held-out evaluation of the selected candidate only.
    test_probabilities = selected_model.predict_proba(X_test)[:, 1]
    test_results = prediction_metrics(
        y_test, test_probabilities, selected_threshold,
        false_negative_cost, false_positive_cost,
    )
    report = {
        "benchmark": "calibrated_challenger_comparison",
        "data_split": split_metadata,
        "selection_policy": "minimum_validation_cost_then_brier_then_pr_auc",
        "threshold_policy": "minimum_validation_false_negative_false_positive_cost",
        "cost_assumptions": {
            "false_negative_cost": false_negative_cost,
            "false_positive_cost": false_positive_cost,
            "note": "Illustrative relative error-cost units, not currency or a validated financial-loss estimate. Set institution-approved values; actual loss modeling requires exposure-at-default and loss-given-default data.",
        },
        "validation_results": validation_results,
        "selected_challenger": selected_name,
        "selected_threshold": float(selected_threshold),
        "held_out_test_results": test_results,
        "test_evaluated_after_selection": True,
        "champion_promoted": False,
        "training_rows": int(len(y_train)),
        "validation_rows": int(len(y_val)),
        "test_rows": int(len(y_test)),
    }

    model_path = Path(CHALLENGER_MODEL_PATH)
    metrics_path = Path(CHALLENGER_METRICS_PATH)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_model, model_path)
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info(
        "Challenger saved: %s (not promoted). Selected=%s, validation threshold=%.5f",
        model_path, selected_name, selected_threshold,
    )
    log.info("Comparison report saved: %s", metrics_path)
    return report


if __name__ == "__main__":
    run_benchmark()
