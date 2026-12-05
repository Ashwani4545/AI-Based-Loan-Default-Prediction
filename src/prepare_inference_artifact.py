"""
Prepare the inference preprocessing artifact for an EXISTING champion model.

This command does not train, tune, evaluate, or replace a model. It repeats
the exact feature construction and deterministic train/validation/test split
used by src.train_model, fits only the train-partition median imputer, and
refuses to write an artifact unless its feature schema matches both the
committed model feature list and the existing champion model.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.config import (  # noqa: E402
    CHAMPION_MODEL_PATH, FEATURES_PATH, PREPROCESSOR_PATH, PROCESSED_DATA_PATH,
)
from src.train_model import load_and_preprocess, split  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("prepare_inference_artifact")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    required = [CHAMPION_MODEL_PATH, FEATURES_PATH, PROCESSED_DATA_PATH]
    missing = [str(path) for path in required if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(f"Required model/data files are missing: {missing}")

    with open(FEATURES_PATH, "rb") as handle:
        committed_features = list(pickle.load(handle))
    if not committed_features:
        raise ValueError("Committed model feature schema is empty.")

    # This imports the existing training pipeline's feature preparation and
    # deterministic split only. It never calls train_xgboost or fits a model.
    X, y, categorical_values = load_and_preprocess()
    if list(X.columns) != committed_features:
        raise ValueError(
            "Dataset-derived feature order differs from utils/model_features.pkl; "
            "refusing to create an incompatible preprocessing artifact."
        )

    X_train, _X_val, _X_test, _y_train, _y_val, _y_test, imputer = split(X, y)

    model = joblib.load(CHAMPION_MODEL_PATH)
    expected_count = getattr(model, "n_features_in_", None)
    if expected_count is not None and int(expected_count) != len(committed_features):
        raise ValueError(
            f"Champion expects {expected_count} features, schema has {len(committed_features)}."
        )
    booster = model.get_booster() if hasattr(model, "get_booster") else None
    booster_names = getattr(booster, "feature_names", None)
    if booster_names is not None and list(booster_names) != committed_features:
        raise ValueError("Champion embedded feature names differ from the committed feature schema.")

    model_hash = sha256_file(CHAMPION_MODEL_PATH)
    feature_hash = hashlib.sha256(
        json.dumps(committed_features, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    artifact = {
        "imputer": imputer,
        "feature_names": committed_features,
        "categorical_values": categorical_values,
        "format_version": 1,
        "model_sha256": model_hash,
        "feature_schema_sha256": feature_hash,
        "source_dataset_sha256": sha256_file(PROCESSED_DATA_PATH),
        "preparation_method": "existing-model-artifact-reconstruction-no-training",
    }

    destination = Path(PREPROCESSOR_PATH)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    joblib.dump(artifact, temporary)
    os.replace(temporary, destination)

    verified = joblib.load(destination)
    if verified.get("model_sha256") != sha256_file(CHAMPION_MODEL_PATH):
        raise RuntimeError("Serialized artifact model hash verification failed.")
    if list(verified.get("feature_names", [])) != committed_features:
        raise RuntimeError("Serialized artifact feature schema verification failed.")
    if len(X_train) == 0:
        raise RuntimeError("Training partition is empty.")

    log.info(
        "Inference artifact prepared without model training: %s (%d features)",
        destination, len(committed_features),
    )


if __name__ == "__main__":
    main()
