import sys
import json
import logging
from pathlib import Path
import pandas as pd
import subprocess

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.config import HISTORY_PATH, PROCESSED_DATA_PATH
from monitoring.drift_detection import build_current_dataframe, detect_drift

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

RETRAIN_ACCURACY_THRESHOLD = 0.80
def monitor_health():
    log.info("🔍 Starting Model Health Check...")
    
    # 1. Load History
    try:
        with open(HISTORY_PATH) as f:
            history = json.load(f)
    except Exception:
        log.warning("No history found. Skipping health check.")
        return False

    if len(history) < 20:
        log.info("Not enough history (%d/20) for health check.", len(history))
        return False

    # 2. Performance Monitoring uses only independently verified outcomes.
    # Compare numeric predicted labels, never human-readable decision strings.
    df = pd.DataFrame(history)
    if {"actual_outcome", "prediction_numeric", "outcome_verified"}.issubset(df.columns):
        valid_df = df[df["outcome_verified"] == True].dropna(
            subset=["actual_outcome", "prediction_numeric"]
        ).copy()
        if len(valid_df) >= 30:
            actual = pd.to_numeric(valid_df["actual_outcome"], errors="coerce")
            predicted = pd.to_numeric(valid_df["prediction_numeric"], errors="coerce")
            valid = actual.isin([0, 1]) & predicted.isin([0, 1])
            if int(valid.sum()) >= 30:
                accuracy = float((actual[valid] == predicted[valid]).mean())
                log.info("Verified-outcome accuracy (%d cases): %.2f%%", int(valid.sum()), accuracy * 100)
                if accuracy < RETRAIN_ACCURACY_THRESHOLD:
                    log.warning(
                        "🚨 Verified-outcome accuracy below threshold (%.2f < %.2f)",
                        accuracy, RETRAIN_ACCURACY_THRESHOLD,
                    )
                    return trigger_retraining("low_accuracy")

    # 3. Drift Monitoring — use reference-derived PSI bins and a real,
    # sufficiently large sample. Never synthesize a fallback current dataset.
    try:
        reference = pd.read_csv(PROCESSED_DATA_PATH)
        current = build_current_dataframe(history, limit=200)
        drift_results, high_drift = detect_drift(reference, current)
        if high_drift:
            high_features = [
                f"{feature} (PSI={result['psi_value']:.4f})"
                for feature, result in drift_results.items()
                if result["drift_status"] == "High Drift"
            ]
            log.warning("🚨 High Drift detected in: %s", ", ".join(high_features))
            return trigger_retraining("data_drift")
        if not drift_results:
            log.info("Drift check skipped: insufficient or unusable current sample.")
    except Exception as e:
        log.error("Error during drift monitoring: %s", e)

    log.info("✅ Model health is within acceptable limits.")
    return False

def trigger_retraining(reason):
    log.info("⚙️ Triggering Automated Retraining (Reason: %s)...", reason)
    retrain_script = Path(__file__).resolve().parent.parent / "webapp" / "retrain.py"
    try:
        # In a real environment, this might be a Celery task or a separate service
        # Here we just run it as a subprocess
        subprocess.Popen([sys.executable, str(retrain_script)], 
                         stdout=subprocess.DEVNULL, 
                         stderr=subprocess.DEVNULL)
        log.info("✅ Retraining process started in background.")
        return True
    except Exception as e:
        log.error("Failed to start retraining: %s", e)
        return False

if __name__ == "__main__":
    monitor_health()
