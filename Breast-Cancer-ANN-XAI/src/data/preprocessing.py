"""Leak-free splitting and scaling."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data.load_data import CLASS_MAPPING, CLASS_NAMES, FEATURE_NAMES
from src.utils.paths import PREPROCESSING


@dataclass(frozen=True)
class DataSplits:
    """Raw (unscaled) partitions plus their scaled versions and the fitted scaler."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    scaler: StandardScaler
    X_train_scaled: np.ndarray
    X_val_scaled: np.ndarray
    X_test_scaled: np.ndarray

    def summary(self) -> pd.DataFrame:
        """Sizes and class counts of the three partitions."""
        total = len(self.y_train) + len(self.y_val) + len(self.y_test)
        rows = []
        for name, y in (("Training", self.y_train), ("Validation", self.y_val),
                        ("Test", self.y_test)):
            rows.append({"Partition": name, "Samples": len(y),
                         "Share of data (%)": round(100 * len(y) / total, 1),
                         "Benign": int((y == 0).sum()), "Malignant": int((y == 1).sum()),
                         "Malignant (%)": round(100 * float(y.mean()), 1)})
        return pd.DataFrame(rows).set_index("Partition")


def stratified_split(X: pd.DataFrame, y: pd.Series, seed: int,
                     val_size: float = 0.15, test_size: float = 0.15):
    """Return X_train, X_val, X_test, y_train, y_val, y_test (stratified).

    The held-out counts are computed on the full dataset, so the second split does not
    distort the requested proportions.
    """
    if not 0 < val_size + test_size < 1:
        raise ValueError("val_size + test_size must be strictly between 0 and 1")
    n_test, n_val = round(test_size * len(X)), round(val_size * len(X))
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=n_test, stratify=y, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=n_val, stratify=y_dev, random_state=seed)
    return X_train, X_val, X_test, y_train, y_val, y_test


def fit_scaler(X_train: pd.DataFrame) -> StandardScaler:
    """Fit a StandardScaler on training rows ONLY."""
    return StandardScaler().fit(X_train[FEATURE_NAMES])


def scale(scaler: StandardScaler, X: pd.DataFrame) -> np.ndarray:
    """Apply a fitted scaler, enforcing the canonical feature order."""
    return scaler.transform(X[FEATURE_NAMES]).astype("float32")


def prepare_splits(X: pd.DataFrame, y: pd.Series, seed: int) -> DataSplits:
    """Split 70/15/15, fit the scaler on the training part, transform all three parts."""
    X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(X, y, seed)
    scaler = fit_scaler(X_train)
    return DataSplits(X_train, X_val, X_test, y_train, y_val, y_test, scaler,
                      scale(scaler, X_train), scale(scaler, X_val), scale(scaler, X_test))


def save_processed(splits: DataSplits, folder: Path) -> None:
    """Save the raw-unit partitions with their original row index."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test"):
        frame = getattr(splits, f"X_{name}").copy()
        frame["target"] = getattr(splits, f"y_{name}")
        frame.to_csv(folder / f"{name}.csv", index_label="row_id")


def save_preprocessing_artifacts(scaler: StandardScaler, folder: Path = PREPROCESSING) -> None:
    """Persist the scaler, the ordered feature names and the class mapping."""
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, folder / "scaler.pkl")
    (folder / "feature_names.json").write_text(json.dumps(FEATURE_NAMES, indent=2))
    (folder / "class_mapping.json").write_text(json.dumps(
        {"label_to_index": CLASS_MAPPING,
         "index_to_label": {str(i): n for i, n in enumerate(CLASS_NAMES)},
         "positive_class": "Malignant"}, indent=2))
