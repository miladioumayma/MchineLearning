"""SHAP explanations of P(malignant) for a trained ANN.

Method: ``shap.explainers.Permutation`` with an independent masker over a background sample of
training rows. It is model-agnostic (it only calls the network's prediction function, so it is
not affected by TensorFlow internals), and by construction the base value plus the 30
contributions equals the network's predicted probability.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import shap

from src.data.load_data import CHARACTERISTICS, FEATURE_NAMES, STATISTICS
from src.models.model_utils import predict_malignant_probability

BACKGROUND_SIZE = 100
N_PERMUTATIONS = 50


@dataclass(frozen=True)
class Explanation:
    """SHAP result for a set of rows, in probability units."""

    values: np.ndarray             # (n_rows, 30)
    base_value: float              # mean prediction over the background
    predictions: np.ndarray        # model output P(malignant) for each row

    @property
    def additivity_error(self) -> float:
        """Largest |base + sum(SHAP) - prediction| over the rows."""
        return float(np.abs(self.base_value + self.values.sum(axis=1) - self.predictions).max())

    def to_shap(self, X_display: pd.DataFrame) -> shap.Explanation:
        """Convert to a shap.Explanation showing the original measurement units."""
        return shap.Explanation(values=self.values,
                                base_values=np.full(len(self.values), self.base_value),
                                data=X_display[FEATURE_NAMES].to_numpy(),
                                feature_names=[f.replace("_", " ") for f in FEATURE_NAMES])


def make_background(X_train_scaled: np.ndarray, seed: int,
                    size: int = BACKGROUND_SIZE) -> np.ndarray:
    """Random sample of scaled TRAINING rows used as the reference population."""
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(X_train_scaled), size=min(size, len(X_train_scaled)), replace=False)
    return np.asarray(X_train_scaled)[np.sort(rows)]


class ANNExplainer:
    """Explains individual predictions. The same row always gets the same explanation."""

    def __init__(self, model, background: np.ndarray, seed: int) -> None:
        if background.ndim != 2 or background.shape[1] != len(FEATURE_NAMES):
            raise ValueError(f"Background must have shape (n, {len(FEATURE_NAMES)})")
        self._predict = lambda X: predict_malignant_probability(model, X)
        self._background = background.astype("float64")
        self._seed = seed
        self.base_value = float(self._predict(background).mean())

    def _explain_row(self, row: np.ndarray) -> np.ndarray:
        # A fresh, re-seeded explainer per row makes the result independent of the other rows,
        # so the notebook and the API agree exactly.
        masker = shap.maskers.Independent(self._background, max_samples=len(self._background))
        explainer = shap.explainers.Permutation(self._predict, masker, seed=self._seed)
        budget = N_PERMUTATIONS * (2 * len(FEATURE_NAMES) + 1)
        return explainer(row.reshape(1, -1), max_evals=budget, silent=True).values[0]

    def explain(self, X_scaled: np.ndarray) -> Explanation:
        """SHAP values for one or more scaled rows."""
        X = np.atleast_2d(np.asarray(X_scaled, dtype="float64"))
        if X.shape[1] != len(FEATURE_NAMES):
            raise ValueError(f"Expected {len(FEATURE_NAMES)} features, got {X.shape[1]}")
        values = np.vstack([self._explain_row(row) for row in X])
        return Explanation(values, self.base_value, self._predict(X))


def global_importance(values: np.ndarray) -> pd.DataFrame:
    """Mean |SHAP| per feature, descending, with its share of the total."""
    importance = pd.Series(np.abs(values).mean(axis=0), index=FEATURE_NAMES)
    table = importance.sort_values(ascending=False).rename("mean_abs_shap").to_frame()
    table["share_pct"] = 100 * table["mean_abs_shap"] / table["mean_abs_shap"].sum()
    table.index.name = "feature"
    return table


def family_importance(values: np.ndarray) -> pd.DataFrame:
    """Mean |SHAP| arranged as characteristic (rows) x statistic (columns)."""
    importance = pd.Series(np.abs(values).mean(axis=0), index=FEATURE_NAMES)
    return pd.DataFrame({s: [importance[f"{c}_{s}"] for c in CHARACTERISTICS]
                         for s in STATISTICS}, index=list(CHARACTERISTICS))


def save_background(background: np.ndarray, path: Path) -> None:
    """Persist the background so the API explains against the same reference population."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, background)
