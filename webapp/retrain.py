"""Guarded model retraining with rollback.

Training writes candidate artifacts to configured champion paths. This wrapper
snapshots the current champion and restores it unless the candidate passes
minimum ROC-AUC and F1 non-regression checks.
"""
from __future__ import annotations
import json, logging, os, subprocess, sys
from pathlib import Path
from utils.config import CHAMPION_MODEL_PATH, METRICS_PATH, FEATURES_PATH, PREPROCESSOR_PATH

log = logging.getLogger(__name__)

def _metric(metrics, key):
    try:
        value = float(metrics[key])
        return value if value == value else None
    except (KeyError, TypeError, ValueError):
        return None

def retrain_model() -> bool:
    root = Path(__file__).resolve().parent.parent
    lock_path = root / ".model_retrain.lock"
    artifacts = [Path(CHAMPION_MODEL_PATH), Path(METRICS_PATH), Path(FEATURES_PATH), Path(PREPROCESSOR_PATH)]
    try:
        lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        log.warning("Retraining already in progress; skipping duplicate request.")
        return False
    backups = {}
    try:
        os.write(lock_fd, str(os.getpid()).encode("ascii"))
        os.close(lock_fd)
        for path in artifacts:
            if path.exists():
                backups[path] = path.read_bytes()
        previous_metrics = {}
        if Path(METRICS_PATH).exists():
            try:
                previous_metrics = json.loads(Path(METRICS_PATH).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                previous_metrics = {}
        log.info("Starting candidate model training.")
        subprocess.run([sys.executable, "-m", "src.train_model"], check=True, cwd=str(root),
                       timeout=int(os.environ.get("MODEL_RETRAIN_TIMEOUT_SECONDS", "7200")))
        candidate_path = Path(METRICS_PATH)
        if not candidate_path.exists():
            raise RuntimeError("Training completed without producing metrics.")
        candidate_metrics = json.loads(candidate_path.read_text(encoding="utf-8"))
        if previous_metrics:
            old_auc, new_auc = _metric(previous_metrics, "roc_auc"), _metric(candidate_metrics, "roc_auc")
            old_f1, new_f1 = _metric(previous_metrics, "f1_score"), _metric(candidate_metrics, "f1_score")
            if None in (old_auc, new_auc, old_f1, new_f1):
                raise RuntimeError("Cannot validate candidate: metrics are incomplete.")
            if new_auc < old_auc - 0.005 or new_f1 < old_f1 - 0.02:
                raise RuntimeError(f"Candidate rejected: ROC-AUC {old_auc:.4f}->{new_auc:.4f}; F1 {old_f1:.4f}->{new_f1:.4f}.")
        log.info("Candidate passed non-regression checks and is now champion.")
        return True
    except Exception:
        log.exception("Retraining failed or candidate rejected; restoring previous champion.")
        for path in artifacts:
            if path in backups:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(backups[path])
            elif path.exists():
                path.unlink()
        return False
    finally:
        try:
            os.close(lock_fd)
        except OSError:
            pass
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            log.exception("Could not remove retraining lock.")
