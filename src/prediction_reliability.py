"""Heuristic prediction-reliability checks.

These checks are operational warning signals, not calibrated confidence
intervals, probability guarantees, or a substitute for human underwriting.
"""
import numpy as np
import pandas as pd


def assess_prediction_reliability(
    input_data,
    reference_data,
    model_probability,
    challenger_probability=None,
    decision_threshold=0.5,
    near_threshold_margin=0.05,
    disagreement_threshold=0.15,
    outlier_fraction_threshold=0.20,
    min_reference_rows=30,
):
    probability = float(model_probability)
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("model_probability must be finite and between 0 and 1.")
    threshold = float(decision_threshold)
    if not 0 <= threshold <= 1:
        raise ValueError("decision_threshold must be between 0 and 1.")

    reference = reference_data if isinstance(reference_data, pd.DataFrame) else pd.DataFrame(reference_data)
    numeric_checks, unseen_categories = [], []
    if len(reference) >= min_reference_rows:
        for column, raw_value in input_data.items():
            if column not in reference.columns or raw_value in (None, ""):
                continue
            series = reference[column].dropna()
            if len(series) < min_reference_rows:
                continue
            if pd.api.types.is_numeric_dtype(series):
                try:
                    value = float(raw_value)
                    low, high = series.quantile([0.01, 0.99]).astype(float)
                    numeric_checks.append({
                        "feature": str(column), "outside_reference_range": bool(value < low or value > high),
                        "reference_p01": round(float(low), 4), "reference_p99": round(float(high), 4),
                    })
                except (TypeError, ValueError):
                    continue
            else:
                known = set(series.astype(str).unique())
                if str(raw_value) not in known:
                    unseen_categories.append(str(column))

    outlier_count = sum(item["outside_reference_range"] for item in numeric_checks)
    outlier_fraction = outlier_count / len(numeric_checks) if numeric_checks else None
    near_threshold = abs(probability - threshold) <= near_threshold_margin
    disagreement = None
    if challenger_probability is not None:
        challenger_probability = float(challenger_probability)
        if not np.isfinite(challenger_probability) or not 0 <= challenger_probability <= 1:
            raise ValueError("challenger_probability must be between 0 and 1.")
        disagreement = abs(probability - challenger_probability)

    flags = []
    if len(reference) < min_reference_rows or outlier_fraction is None:
        flags.append("insufficient_reference_data_for_drift_check")
    elif outlier_fraction >= outlier_fraction_threshold:
        flags.append("input_outside_reference_distribution")
    if unseen_categories:
        flags.append("unseen_categorical_values")
    if near_threshold:
        flags.append("prediction_near_decision_threshold")
    if disagreement is not None and disagreement >= disagreement_threshold:
        flags.append("champion_challenger_disagreement")

    review = bool(flags)
    return {
        "status": "REVIEW_RECOMMENDED" if review else "NO_HEURISTIC_WARNING",
        "human_review_recommended": review,
        "model_probability": round(probability, 6),
        "decision_threshold": round(threshold, 6),
        "distance_to_threshold": round(abs(probability - threshold), 6),
        "near_threshold": near_threshold,
        "numeric_features_checked": len(numeric_checks),
        "numeric_outlier_count": int(outlier_count),
        "numeric_outlier_fraction": round(outlier_fraction, 4) if outlier_fraction is not None else None,
        "out_of_range_features": [item["feature"] for item in numeric_checks if item["outside_reference_range"]],
        "unseen_categorical_features": unseen_categories,
        "champion_challenger_disagreement": round(disagreement, 6) if disagreement is not None else None,
        "flags": flags,
        "methodology_note": (
            "Heuristic monitoring only. This is not calibrated predictive uncertainty, "
            "a confidence interval, or a probability that the prediction is correct. "
            "Univariate 1st-99th percentile checks do not detect all multivariate drift."
        ),
    }
