"""Population Stability Index monitoring with fixed reference-distribution bins.

PSI thresholds: <0.10 stable, 0.10-0.25 moderate, >=0.25 high drift.
Reference-derived bin edges are reused for current data; distributions are
never independently rescaled. Missingness is measured as an explicit bucket.
"""
import sys
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.config import PROCESSED_DATA_PATH, HISTORY_PATH

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

PSI_LOW = 0.10
PSI_MEDIUM = 0.25
NUM_BINS = 10
MIN_SAMPLE_SIZE = 30
EPSILON = 1e-6

FEATURE_COLUMNS = [
    "loan_amnt", "int_rate", "installment", "annual_inc",
    "dti", "fico_range_low", "open_acc", "revol_bal", "total_acc",
]
STATUS_COLOR = {
    "No Drift": "#22c55e",
    "Moderate Drift": "#f59e0b",
    "High Drift": "#ef4444",
}


def _numeric(values) -> np.ndarray:
    """Convert mixed user/history values to finite numeric values plus NaNs."""
    series = pd.to_numeric(pd.Series(values), errors="coerce")
    return series.replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)


def _reference_edges(reference: np.ndarray, bins: int) -> np.ndarray:
    finite = reference[np.isfinite(reference)]
    if finite.size == 0:
        raise ValueError("Reference feature has no finite observations")
    quantiles = np.linspace(0, 1, max(2, bins + 1))[1:-1]
    edges = np.unique(np.quantile(finite, quantiles))
    if edges.size == 0:
        center = float(finite[0])
        scale = max(abs(center) * 1e-6, 1e-6)
        edges = np.array([center - scale, center + scale], dtype=float)
    return edges


def _distribution(values: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, float]:
    finite = values[np.isfinite(values)]
    missing_rate = float(1.0 - (finite.size / max(values.size, 1)))
    # The final bucket is reserved for missing/non-finite observations.
    counts = np.bincount(np.searchsorted(edges, finite, side="right"),
                         minlength=edges.size + 1).astype(float)
    counts = np.append(counts, float(values.size - finite.size))
    proportions = (counts + EPSILON) / (counts.sum() + EPSILON * counts.size)
    return proportions, missing_rate


def calculate_psi(expected, actual, bins: int = NUM_BINS) -> float:
    """Calculate PSI using quantile cut points learned only from reference data.

    Missing values form a dedicated final bucket. A small additive smoothing
    constant prevents undefined logarithms for empty bins.
    """
    if bins < 2:
        raise ValueError("bins must be at least 2")
    expected_values = _numeric(expected)
    actual_values = _numeric(actual)
    if expected_values.size == 0 or actual_values.size == 0:
        raise ValueError("Both reference and current samples must be non-empty")
    edges = _reference_edges(expected_values, bins)
    expected_pct, _ = _distribution(expected_values, edges)
    actual_pct, _ = _distribution(actual_values, edges)
    return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))


def interpret_psi(value: float) -> str:
    if value < PSI_LOW:
        return "No Drift"
    if value < PSI_MEDIUM:
        return "Moderate Drift"
    return "High Drift"


def build_current_dataframe(history: list, limit: int = 200) -> pd.DataFrame:
    """Build monitoring rows without converting absent fields into fake zeros."""
    rows = []
    for entry in (history or [])[:limit]:
        raw = entry.get("raw_input") or {}
        row = {}
        for column in FEATURE_COLUMNS:
            # Prediction summaries sometimes store loan amount/income/FICO
            # outside raw_input. Only use them when explicitly present.
            value = entry.get(column)
            if value is None and column == "fico_range_low":
                value = entry.get("fico")
            if value is None:
                value = raw.get(column)
            row[column] = pd.to_numeric(value, errors="coerce")
        rows.append(row)
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


class DriftDetector:
    def __init__(self, reference: pd.DataFrame, current: pd.DataFrame):
        self.reference = reference
        self.current = current

    def run(self) -> dict:
        """Compute per-feature PSI and missingness rates."""
        results = {}
        for col in FEATURE_COLUMNS:
            if col not in self.reference.columns or col not in self.current.columns:
                log.warning("Column '%s' missing; skipping drift calculation.", col)
                continue
            ref = _numeric(self.reference[col])
            cur = _numeric(self.current[col])
            try:
                psi = calculate_psi(ref, cur)
            except ValueError as exc:
                log.warning("Cannot calculate PSI for %s: %s", col, exc)
                continue
            ref_missing = float(np.mean(~np.isfinite(ref))) if ref.size else 0.0
            cur_missing = float(np.mean(~np.isfinite(cur))) if cur.size else 0.0
            results[col] = {
                "psi_value": round(psi, 6),
                "drift_status": interpret_psi(psi),
                "reference_missing_rate": round(ref_missing, 4),
                "current_missing_rate": round(cur_missing, 4),
                "missing_rate_change": round(cur_missing - ref_missing, 4),
                "reference_count": int(ref.size),
                "current_count": int(cur.size),
            }
        return results

    @staticmethod
    def overall_alert(results: dict) -> str:
        if not results:
            return "⚪ Insufficient data — drift not evaluated"
        has_high = any(v["drift_status"] == "High Drift" for v in results.values())
        has_moderate = any(v["drift_status"] == "Moderate Drift" for v in results.values())
        if has_high:
            return "🚨 ALERT: Significant Feature Drift Detected"
        if has_moderate:
            return "⚠️ WARNING: Moderate Feature Drift Detected"
        return "✅ System Stable — No Significant Drift"


def save_report(results: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "drift_report.csv"
    pd.DataFrame(results).T.to_csv(csv_path)
    log.info("Drift CSV → %s", csv_path)
    if not results:
        return
    features = list(results)
    values = [results[f]["psi_value"] for f in features]
    colors = [STATUS_COLOR[results[f]["drift_status"]] for f in features]
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(features, values, color=colors, alpha=0.8, edgecolor="black", linewidth=0.5)
    ax.axhline(PSI_LOW, color="#3b82f6", linestyle="--", linewidth=1.5,
               label=f"Moderate threshold ({PSI_LOW})")
    ax.axhline(PSI_MEDIUM, color="#ef4444", linestyle="--", linewidth=1.5,
               label=f"High threshold ({PSI_MEDIUM})")
    ax.set_xlabel("Feature", fontsize=12, fontweight="bold")
    ax.set_ylabel("PSI", fontsize=12, fontweight="bold")
    ax.set_title("Feature Drift Detection (PSI)", fontsize=14, fontweight="bold")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    fig.tight_layout()
    png_path = output_dir / "drift_report.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Drift chart → %s", png_path)


def detect_drift(reference_df: pd.DataFrame, current_df: pd.DataFrame) -> tuple[dict, bool]:
    if reference_df is None or current_df is None:
        return {}, False
    if len(reference_df) < MIN_SAMPLE_SIZE or len(current_df) < MIN_SAMPLE_SIZE:
        log.info("Skipping PSI: need at least %d rows in both samples (reference=%d, current=%d).",
                 MIN_SAMPLE_SIZE, len(reference_df), len(current_df))
        return {}, False
    results = DriftDetector(reference_df, current_df).run()
    drift_detected = any(v["drift_status"] == "High Drift" for v in results.values())
    return results, drift_detected


def run_monitoring(data_path: str = PROCESSED_DATA_PATH) -> dict:
    log.info("Loading reference data from %s …", data_path)
    reference = pd.read_csv(data_path)
    log.info("Loading current data from history %s …", HISTORY_PATH)
    try:
        with open(HISTORY_PATH) as f:
            history = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        history = []
    current = build_current_dataframe(history)
    if len(current) < MIN_SAMPLE_SIZE:
        log.warning("Insufficient real prediction history (%d rows); no drift report generated.", len(current))
        return {}
    results, drift_detected = detect_drift(reference, current)
    for feature, result in results.items():
        log.info("  %-22s PSI=%.4f → %s", feature, result["psi_value"], result["drift_status"])
    output_dir = Path(__file__).resolve().parent.parent / "outputs"
    save_report(results, output_dir)
    if drift_detected:
        log.warning("High drift detected; candidate retraining may be evaluated.")
    log.info("%s", DriftDetector(reference, current).overall_alert(results))
    return results


if __name__ == "__main__":
    run_monitoring()
