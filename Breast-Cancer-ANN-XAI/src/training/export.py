"""Export of the selected model and of everything the web application needs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load_data import CLASS_NAMES, FEATURE_NAMES
from src.data.preprocessing import DataSplits, save_preprocessing_artifacts
from src.explainability.shap_explainer import save_background
from src.models.model_utils import ANNConfig, load_ann, predict_malignant_probability
from src.training.experiment_tracking import save_json
from src.utils.paths import MODELS, PREPROCESSING, SHAP_RESULTS
from src.utils.reproducibility import library_versions

BEST_MODEL_FILE = "best_model.keras"
METADATA_FILE = "model_metadata.json"
BACKGROUND_FILE = "shap_background.npy"
IMPORTANCE_FILE = "global_importance.csv"
REFERENCE_FILE = "feature_reference.json"
EXAMPLES_FILE = "example_samples.json"


def feature_reference(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """Per-feature training range and class quartiles, used to give inputs some context."""
    reference = {}
    for feature in FEATURE_NAMES:
        values = X_train[feature]
        entry = {"min": float(values.min()), "max": float(values.max())}
        for label, name in enumerate(CLASS_NAMES):
            q1, median, q3 = np.quantile(values[y_train == label], [0.25, 0.5, 0.75])
            entry[name.lower()] = {"q1": float(q1), "median": float(median), "q3": float(q3)}
        reference[feature] = entry
    return reference


def example_samples(splits: DataSplits, rows: dict[str, int]) -> list[dict]:
    """Real test-set samples, identified by a description and their dataset row."""
    return [{"label": label, "row_id": int(row),
             "actual_class": CLASS_NAMES[int(splits.y_test.loc[row])],
             "features": {f: float(splits.X_test.loc[row, f]) for f in FEATURE_NAMES}}
            for label, row in rows.items()]


def export_bundle(*, model, config: ANNConfig, splits: DataSplits, threshold: float,
                  background: np.ndarray, importance: pd.DataFrame, examples: dict[str, int],
                  metadata: dict) -> Path:
    """Save the full inference bundle and check that the reloaded model is identical."""
    model_path = MODELS / BEST_MODEL_FILE
    model.save(model_path)
    save_preprocessing_artifacts(splits.scaler)
    save_background(background, SHAP_RESULTS / BACKGROUND_FILE)
    importance.to_csv(SHAP_RESULTS / IMPORTANCE_FILE)
    save_json(feature_reference(splits.X_train, splits.y_train), PREPROCESSING / REFERENCE_FILE)
    save_json(example_samples(splits, examples), PREPROCESSING / EXAMPLES_FILE)
    save_json({"model_name": config.name, "architecture": config.architecture,
               "config": config.to_dict(), "decision_threshold": threshold,
               "positive_class": "Malignant", "n_features": len(FEATURE_NAMES),
               **metadata, "library_versions": library_versions()}, MODELS / METADATA_FILE)
    before = predict_malignant_probability(model, splits.X_test_scaled)
    after = predict_malignant_probability(load_ann(model_path), splits.X_test_scaled)
    if not np.allclose(before, after, atol=1e-7):
        raise RuntimeError("The reloaded model does not reproduce the original predictions")
    return model_path
