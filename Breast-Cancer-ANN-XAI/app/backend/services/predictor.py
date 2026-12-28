"""Inference service: loads the exported bundle once and serves predictions."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import joblib
import numpy as np
import pandas as pd

from src.data.load_data import FEATURE_NAMES
from src.data.preprocessing import scale
from src.explainability.shap_explainer import ANNExplainer
from src.models.model_utils import load_ann, predict_malignant_probability
from src.training.export import (BACKGROUND_FILE, BEST_MODEL_FILE, EXAMPLES_FILE,
                                 IMPORTANCE_FILE, METADATA_FILE, REFERENCE_FILE)
from src.utils.paths import MODELS, PREPROCESSING, SHAP_RESULTS


class ArtifactError(RuntimeError):
    """Raised when an exported artifact is missing or inconsistent."""


@dataclass(frozen=True)
class Prediction:
    """Model output for one sample."""

    predicted_class: str
    probability_malignant: float
    threshold: float
    out_of_range: list[str]

    @property
    def probability_benign(self) -> float:
        """Complement of P(malignant)."""
        return 1.0 - self.probability_malignant


class PredictorService:
    """Scaler + ANN + SHAP explainer, all taken from the exported files."""

    def __init__(self, models: Path = MODELS, preprocessing: Path = PREPROCESSING,
                 shap_results: Path = SHAP_RESULTS) -> None:
        try:
            self.metadata = json.loads((models / METADATA_FILE).read_text())
            self.model = load_ann(models / BEST_MODEL_FILE)
            self.scaler = joblib.load(preprocessing / "scaler.pkl")
            self.feature_names = json.loads((preprocessing / "feature_names.json").read_text())
            self.classes = json.loads(
                (preprocessing / "class_mapping.json").read_text())["index_to_label"]
            self.reference = json.loads((preprocessing / REFERENCE_FILE).read_text())
            self.examples = json.loads((preprocessing / EXAMPLES_FILE).read_text())
            background = np.load(shap_results / BACKGROUND_FILE)
            self.importance = pd.read_csv(shap_results / IMPORTANCE_FILE)
        except FileNotFoundError as error:
            raise ArtifactError(f"Missing artifact: {error}") from error
        if self.feature_names != FEATURE_NAMES:
            raise ArtifactError("feature_names.json does not match the code's feature order")
        if list(self.scaler.feature_names_in_) != FEATURE_NAMES:
            raise ArtifactError("The scaler was fitted with a different feature order")
        self.threshold = float(self.metadata["decision_threshold"])
        self._explainer = ANNExplainer(self.model, background, seed=self.metadata["seed"])
        self._lock = Lock()

    def _scaled(self, features: dict[str, float]) -> np.ndarray:
        # Rebuilding the row from FEATURE_NAMES makes the client's key order irrelevant.
        return scale(self.scaler, pd.DataFrame([features], columns=FEATURE_NAMES))

    def predict(self, features: dict[str, float]) -> Prediction:
        """Classify one sample given in original measurement units."""
        proba = float(predict_malignant_probability(self.model, self._scaled(features))[0])
        outside = [f for f in FEATURE_NAMES if not
                   self.reference[f]["min"] <= features[f] <= self.reference[f]["max"]]
        return Prediction(self.classes[str(int(proba >= self.threshold))], proba,
                          self.threshold, outside)

    def explain(self, features: dict[str, float]) -> tuple[Prediction, float, list[dict]]:
        """Prediction, SHAP base value, and contributions sorted by magnitude."""
        with self._lock:                      # shap uses NumPy's global random state
            explanation = self._explainer.explain(self._scaled(features))
        contributions = [{"feature": f, "value": features[f], "shap_value": float(v)}
                         for f, v in zip(FEATURE_NAMES, explanation.values[0])]
        contributions.sort(key=lambda c: abs(c["shap_value"]), reverse=True)
        return self.predict(features), explanation.base_value, contributions
