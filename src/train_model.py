# src/train_model.py
"""
Loan Default Prediction — Model Training (XGBoost champion)

Steps:
  1. Load processed CSV
  2. Drop high-cardinality columns that explode feature space
  3. Engineer features
  4. One-hot encode & sanitize column names (XGBoost-safe)
  5. Stratified train/validation/test split
  6. Tune XGBoost using training-only cross-validation
  7. Select the operating threshold on validation probabilities
  8. Report final metrics on the untouched test set and save artifacts

Feature selection is intentionally not performed on the full dataset. If added
later, it must live inside each cross-validation fold to avoid leakage.
"""

import sys
import os
import re
import json
import hashlib
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report,
    roc_curve, brier_score_loss,
)
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.config import (
    PROCESSED_DATA_PATH, TARGET_COLUMN,
    TEST_SIZE, RANDOM_STATE,
    CHAMPION_MODEL_PATH, FEATURES_PATH,
    METRICS_PATH, PREPROCESSOR_PATH, SENSITIVE_COLUMN,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

ALTERNATIVE_DATA_PATH = os.path.join(
    Path(__file__).resolve().parent.parent, "data", "alternative_data.csv"
)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def sanitize_columns(columns) -> list:
    """Make column names safe for XGBoost (no [ ] < > special chars)."""
    seen: dict = {}
    result: list = []
    for col in columns:
        c = re.sub(r"[\[\]<>]", "_", str(col))
        c = re.sub(r"\s+",      "_", c.strip())
        c = re.sub(r"[^0-9a-zA-Z_]", "_", c)
        if c in seen:
            seen[c] += 1
            c = f"{c}_{seen[c]}"
        else:
            seen[c] = 0
        result.append(c)
    return result


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineered features — must exactly mirror create_features_live() in app.py."""
    df["loan_to_income"]         = df["loan_amnt"]    / (df["annual_inc"] + 1e-6)
    df["installment_to_income"]  = df["installment"]  / (df["annual_inc"] + 1e-6)
    df["credit_utilization"]     = df["revol_bal"]    / (df["revol_bal"] + df["bc_open_to_buy"] + 1e-6)
    df["payment_capacity"]       = df["annual_inc"]   - df["installment"] * 12
    df["credit_stress"]          = df["dti"]          * df["loan_amnt"]
    df["recent_inquiries_flag"]  = (df["inq_last_6mths"] > 3).astype(int)
    df["high_dti_flag"]          = (df["dti"] > 20).astype(int)
    df["low_fico_flag"]          = (df["fico_range_low"] < 600).astype(int)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD & PREPROCESS
# ─────────────────────────────────────────────────────────────────────────────

def _load_alternative_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Join alternative data only through a verified, unique record key.

    The repository's 50-row sample file is not evidence that IDs 1..50 map to
    LendingClub loan records. If no shared key exists, keep the inference
    schema compatible but use explicit unavailable-value placeholders and
    emit a prominent warning. Never merge by row order or fabricate a mapping.
    """
    alternative_columns = [
        "mobile_usage_score", "digital_txn_count",
        "utility_payment_score", "employment_stability",
    ]
    try:
        alt_df = pd.read_csv(ALTERNATIVE_DATA_PATH)
        log.info("Loaded alternative-data file: %s rows", len(alt_df))
        join_key = next(
            (key for key in ("customer_id", "id")
             if key in alt_df.columns and key in df.columns),
            None,
        )
        if join_key is None:
            log.warning(
                "ALTERNATIVE DATA NOT INTEGRATED: no shared customer identifier. "
                "Keeping zero placeholders only for backward-compatible feature "
                "schema; these are NOT observed customer values."
            )
        elif alt_df[join_key].isna().any() or alt_df[join_key].duplicated().any():
            log.warning(
                "ALTERNATIVE DATA NOT INTEGRATED: '%s' contains null or duplicate "
                "keys; refusing an ambiguous join.",
                join_key,
            )
        else:
            collisions = set(alternative_columns).intersection(df.columns)
            if collisions:
                raise ValueError(
                    f"Alternative-data columns already exist in loan data: {sorted(collisions)}"
                )
            merged = df.merge(
                alt_df, on=join_key, how="left", validate="many_to_one",
                indicator="_alternative_data_match",
            )
            matched = int((merged["_alternative_data_match"] == "both").sum())
            log.info(
                "Alternative data joined on '%s': %d/%d loan rows matched (%.1f%%).",
                join_key, matched, len(merged),
                100.0 * matched / max(len(merged), 1),
            )
            return merged.drop(columns=["_alternative_data_match"])
    except FileNotFoundError:
        log.warning("Alternative-data file not found; alternative features are unavailable.")
    except Exception as exc:
        log.warning("Alternative-data integration rejected: %s", exc)

    # Preserve the committed feature schema until a properly keyed dataset is
    # supplied and a new model is deliberately trained and evaluated.
    for column in alternative_columns:
        if column not in df.columns:
            df[column] = 0.0
    return df


def load_and_preprocess():
    df = pd.read_csv(PROCESSED_DATA_PATH)
    log.info("Loaded data: %d rows × %d cols", len(df), len(df.columns))

    # Drop high-cardinality columns that explode the feature space after
    # one-hot encoding without adding predictive signal.
    # addr_state → 50 dummy cols;  sub_grade → 35;  date cols → dozens of useless ones.
    HIGH_CARDINALITY = [
        "addr_state", "sub_grade", "emp_title", "url", "desc", "title",
        "zip_code", "earliest_cr_line", "last_pymnt_d", "next_pymnt_d",
        "last_credit_pull_d", "issue_d",
    ]
    drop_cols = [c for c in HIGH_CARDINALITY if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)
        log.info("Dropped high-cardinality columns: %s", drop_cols)

    df = _load_alternative_data(df)
    df = create_features(df)

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    categorical_columns = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    categorical_values = {
        column: [str(value) for value in X[column].dropna().unique()]
        for column in categorical_columns
    }
    X = pd.get_dummies(X, drop_first=True)
    X.columns = sanitize_columns(X.columns)
    X = X.astype("float32")
    log.info("After encoding: %d features", X.shape[1])

    # Do not select features on the complete dataset: doing so leaks
    # information from the held-out test partition into model development.

    return X, y, categorical_values


# ─────────────────────────────────────────────────────────────────────────────
# 2. SPLIT
# ─────────────────────────────────────────────────────────────────────────────

def split(X, y):
    # Reserve test first; it is never used for tuning or threshold selection.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=TEST_SIZE, random_state=RANDOM_STATE,
        stratify=y_dev,
    )
    # Fit imputation statistics on training rows only.
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=X.columns, index=X_train.index)
    X_val = pd.DataFrame(imputer.transform(X_val), columns=X.columns, index=X_val.index)
    X_test = pd.DataFrame(imputer.transform(X_test), columns=X.columns, index=X_test.index)
    return X_train, X_val, X_test, y_train, y_val, y_test, imputer


# ─────────────────────────────────────────────────────────────────────────────
# 3. TRAIN — XGBoost only
# ─────────────────────────────────────────────────────────────────────────────

def train_xgboost(X_train, y_train) -> XGBClassifier:
    """Tune on original training rows; never resample before cross-validation.

    Pre-CV SMOTE leaks information because synthetic neighbors can be split
    across folds. XGBoost scale_pos_weight handles imbalance without leakage.
    """
    counts = Counter(y_train)
    if len(counts) != 2 or counts.get(1, 0) == 0:
        raise ValueError("Training requires both target classes.")
    scale_pos_wt = counts[0] / counts[1]
    log.info("Training class distribution: %s; scale_pos_weight=%.3f", dict(counts), scale_pos_wt)
    xgb_base = XGBClassifier(
        scale_pos_weight=scale_pos_wt, eval_metric="aucpr",
        subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
        random_state=RANDOM_STATE, tree_method="hist", device="cpu",
    )
    param_grid = {"n_estimators": [100, 200, 300], "max_depth": [4, 6]}
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    grid_search = GridSearchCV(
        estimator=xgb_base, param_grid=param_grid, scoring="roc_auc",
        cv=cv, n_jobs=-1, verbose=1, refit=True,
    )
    grid_search.fit(X_train, y_train)
    log.info("Best XGBoost params: %s", grid_search.best_params_)
    log.info("Best training CV ROC-AUC: %.4f", grid_search.best_score_)
    best_model = grid_search.best_estimator_
    # Preserve the CV estimate for comparison with held-out partitions.
    best_model._training_cv_roc_auc = float(grid_search.best_score_)
    return best_model


# ─────────────────────────────────────────────────────────────────────────────
# 4. EVALUATE
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(model: XGBClassifier, X_train, y_train, X_val, y_val, X_test, y_test) -> dict:
    """Choose threshold on validation data; report diagnostics and untouched test performance."""
    train_probs = model.predict_proba(X_train)[:, 1]
    val_probs = model.predict_proba(X_val)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_val, val_probs)
    finite = np.isfinite(thresholds)
    if not finite.any():
        raise ValueError("Could not select a finite decision threshold.")
    valid_indices = np.flatnonzero(finite)
    best_index = valid_indices[(tpr[finite] - fpr[finite]).argmax()]
    best_threshold = float(thresholds[best_index])
    test_probs = model.predict_proba(X_test)[:, 1]
    preds = (test_probs >= best_threshold).astype(int)
    if len(np.unique(y_test)) != 2:
        raise ValueError("Final test partition must contain both target classes.")
    tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
    metrics = {
        "model_name": "xgboost",
        "evaluation_split": "untouched_stratified_test",
        "validation_rows": int(len(y_val)),
        "evaluation_rows": int(len(y_test)),
        "training_cv_roc_auc": round(float(getattr(model, "_training_cv_roc_auc", float("nan"))), 4),
        "train_roc_auc": round(float(roc_auc_score(y_train, train_probs)), 4),
        "validation_roc_auc": round(float(roc_auc_score(y_val, val_probs)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
        "cv_to_test_roc_auc_gap": round(
            float(getattr(model, "_training_cv_roc_auc", roc_auc_score(y_train, train_probs)))
            - float(roc_auc_score(y_test, test_probs)), 4
        ),
        "validation_brier_score": round(float(brier_score_loss(y_val, val_probs)), 4),
        "test_brier_score": round(float(brier_score_loss(y_test, test_probs)), 4),
        "decision_threshold": round(best_threshold, 6),
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    log.info(
        "ROC-AUC diagnostics — CV=%.4f train=%.4f validation=%.4f test=%.4f gap(CV-test)=%.4f",
        metrics["training_cv_roc_auc"], metrics["train_roc_auc"],
        metrics["validation_roc_auc"], metrics["test_roc_auc"],
        metrics["cv_to_test_roc_auc_gap"],
    )
    log.info(
        "Final test — recall=%.4f f1=%.4f roc_auc=%.4f; validation threshold=%.4f",
        metrics["recall"], metrics["f1_score"], metrics["roc_auc"], best_threshold
    )
    log.info("\n%s", classification_report(y_test, preds, zero_division=0))
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# 5. SAVE
# ─────────────────────────────────────────────────────────────────────────────

def save_artifacts(model: XGBClassifier, metrics: dict, feature_names: list, imputer, categorical_values: dict) -> None:
    import pickle

    os.makedirs(os.path.dirname(CHAMPION_MODEL_PATH), exist_ok=True)
    joblib.dump(model, CHAMPION_MODEL_PATH)
    log.info("Champion model saved → %s", CHAMPION_MODEL_PATH)

    os.makedirs(os.path.dirname(FEATURES_PATH), exist_ok=True)
    with open(FEATURES_PATH, "wb") as f:
        pickle.dump(feature_names, f)
    log.info("Feature list saved  → %s", FEATURES_PATH)

    os.makedirs(os.path.dirname(PREPROCESSOR_PATH), exist_ok=True)
    model_digest = hashlib.sha256()
    with open(CHAMPION_MODEL_PATH, "rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            model_digest.update(chunk)
    schema_digest = hashlib.sha256(
        json.dumps(list(feature_names), separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    joblib.dump({
        "imputer": imputer,
        "feature_names": list(feature_names),
        "categorical_values": categorical_values,
        "format_version": 1,
        "model_sha256": model_digest.hexdigest(),
        "feature_schema_sha256": schema_digest,
    }, PREPROCESSOR_PATH)
    log.info("Model-matched preprocessing artifact saved → %s", PREPROCESSOR_PATH)

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=4)
    log.info("Metrics saved       → %s", METRICS_PATH)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Train AegisBank XGBoost Champion Model")
    parser.add_argument("--push-to-hf", action="store_true", help="Push trained model artifacts to Hugging Face Hub")
    parser.add_argument("--hf-repo", type=str, default=None, help="Hugging Face model repository ID")
    parser.add_argument("--hf-token", type=str, default=None, help="Hugging Face Access Token")

    args, _ = parser.parse_known_args()

    X, y, categorical_values = load_and_preprocess()
    X_train, X_val, X_test, y_train, y_val, y_test, imputer = split(X, y)
    model = train_xgboost(X_train, y_train)
    metrics = evaluate(model, X_train, y_train, X_val, y_val, X_test, y_test)

    # Audit available group attributes on the same untouched test rows.
    # They are read separately and are not model inputs.
    from src.fairness_audit import audit_group_fairness, write_fairness_report
    fairness_columns = [
        col.strip() for col in os.environ.get("FAIRNESS_COLUMNS", SENSITIVE_COLUMN).split(",")
        if col.strip()
    ]
    source_groups = pd.read_csv(PROCESSED_DATA_PATH, usecols=lambda col: col in fairness_columns)
    fairness_report = {
        "evaluation_split": "untouched_stratified_test",
        "requested_group_columns": fairness_columns,
        "unavailable_group_columns": [col for col in fairness_columns if col not in source_groups.columns],
        "audits": {},
    }
    test_probabilities = model.predict_proba(X_test)[:, 1]
    for column in fairness_columns:
        if column not in source_groups.columns:
            continue
        aligned_groups = source_groups.loc[X_test.index, column]
        fairness_report["audits"][column] = audit_group_fairness(
            y_test, test_probabilities, aligned_groups,
            threshold=metrics["decision_threshold"],
            min_group_size=int(os.environ.get("FAIRNESS_MIN_GROUP_SIZE", "30")),
        )
    report_path = Path(__file__).resolve().parent.parent / "fairness_report.json"
    write_fairness_report(fairness_report, report_path)
    metrics["fairness_audit"] = {
        "status": "generated" if fairness_report["audits"] else "no_requested_group_columns_available",
        "report": "fairness_report.json",
        "audited_columns": list(fairness_report["audits"]),
    }
    log.info("Group fairness report saved → %s", report_path)
    save_artifacts(model, metrics, list(X.columns), imputer, categorical_values)
    log.info("Training pipeline complete ✅")

    if args.push_to_hf or os.environ.get("HF_AUTO_PUSH", "false").lower() in ("true", "1", "yes"):
        log.info("Pushing model artifacts to Hugging Face Hub...")
        try:
            from utils.hf_hub import upload_model_to_hf
            res = upload_model_to_hf(repo_id=args.hf_repo, token=args.hf_token)
            log.info("Hugging Face upload response: %s", res)
        except Exception as e:
            log.error("Failed to push model to Hugging Face Hub: %s", e)


if __name__ == "__main__":
    main()

