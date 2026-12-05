"""Group-level model fairness diagnostics for held-out loan predictions.

These diagnostics are screening signals, not legal compliance determinations.
Groups such as state can be geographic proxies and must not be treated as
substitutes for legally protected attributes. Small groups are suppressed.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


def audit_group_fairness(y_true, probabilities, groups, threshold=0.5, min_group_size=30):
    y = np.asarray(y_true).astype(int)
    p = np.asarray(probabilities, dtype=float)
    g = pd.Series(groups).reset_index(drop=True)
    if len(y) != len(p) or len(y) != len(g):
        raise ValueError("y_true, probabilities, and groups must have equal lengths.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be finite values between 0 and 1.")
    if not 0 <= float(threshold) <= 1:
        raise ValueError("threshold must be between 0 and 1.")

    pred = (p >= threshold).astype(int)
    overall = {
        "support": int(len(y)),
        "selection_rate": float(pred.mean()) if len(pred) else None,
        "threshold": float(threshold),
    }
    group_results = {}
    suppressed = 0
    for value, indices in g.groupby(g, dropna=False).groups.items():
        idx = np.asarray(list(indices), dtype=int)
        label = "MISSING" if pd.isna(value) else str(value)
        if len(idx) < min_group_size:
            suppressed += 1
            continue
        actual, predicted = y[idx], pred[idx]
        tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
        positive_actual = tp + fn
        negative_actual = tn + fp
        group_results[label] = {
            "support": int(len(idx)),
            "actual_positive_rate": float(actual.mean()),
            "selection_rate": float(predicted.mean()),
            "true_positive_rate": float(tp / positive_actual) if positive_actual else None,
            "false_positive_rate": float(fp / negative_actual) if negative_actual else None,
            "precision": float(tp / (tp + fp)) if (tp + fp) else None,
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }

    rates = [v["selection_rate"] for v in group_results.values()]
    # Descriptive ratio only; not a legal disparate-impact determination.
    selection_rate_ratio = (min(rates) / max(rates)) if rates and max(rates) > 0 else None
    return {
        "purpose": "screening_only_not_legal_compliance",
        "protected_attribute_caveat": (
            "Only supplied group columns are measured. Geographic or other proxy "
            "groups do not establish fairness for race, sex, or other protected classes."
        ),
        "overall": overall,
        "minimum_group_size": int(min_group_size),
        "suppressed_group_count": int(suppressed),
        "selection_rate_min_max_ratio": selection_rate_ratio,
        "groups": group_results,
    }


def write_fairness_report(report, output_path):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path
