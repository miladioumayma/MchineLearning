"""Loading and structural validation of the WDBC dataset.

Two interchangeable sources are supported, and the one used is always reported:

* ``uci``     - the original ``wdbc.data`` file, if the user placed it in ``data/raw/``.
* ``sklearn`` - the copy bundled with scikit-learn, documented there as a copy of the
  UCI WDBC dataset. It has no ID column and codes malignant as 0.

Whatever the source, the returned target is Malignant = 1, Benign = 0.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

from src.utils.paths import DATA_RAW

CHARACTERISTICS: tuple[str, ...] = (
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave_points", "symmetry", "fractal_dimension",
)
STATISTICS: tuple[str, ...] = ("mean", "se", "worst")
FEATURE_NAMES: list[str] = [f"{c}_{s}" for s in STATISTICS for c in CHARACTERISTICS]
CLASS_MAPPING: dict[str, int] = {"Benign": 0, "Malignant": 1}
CLASS_NAMES: list[str] = ["Benign", "Malignant"]
EXPECTED_ROWS = 569
EXPECTED_COUNTS = {"Benign": 357, "Malignant": 212}
UCI_FILENAME = "wdbc.data"


class DatasetError(ValueError):
    """Raised when the dataset does not match the published WDBC structure."""


@dataclass(frozen=True)
class WDBCDataset:
    """The dataset plus provenance information."""

    frame: pd.DataFrame          # optional `id`, `diagnosis` (M/B), then the 30 features
    source: str                  # "uci" or "sklearn"
    source_description: str

    @property
    def features(self) -> pd.DataFrame:
        """The 30 predictors, in canonical order. The ID is never included."""
        return self.frame[FEATURE_NAMES].copy()

    @property
    def target(self) -> pd.Series:
        """Malignant = 1, Benign = 0."""
        return self.frame["diagnosis"].map({"B": 0, "M": 1}).astype(int).rename("target")


def _sklearn_to_canonical(name: str) -> str:
    """'mean concave points' -> 'concave_points_mean'; 'radius error' -> 'radius_se'."""
    if name.startswith("mean "):
        return name.removeprefix("mean ").replace(" ", "_") + "_mean"
    if name.startswith("worst "):
        return name.removeprefix("worst ").replace(" ", "_") + "_worst"
    if name.endswith(" error"):
        return name.removesuffix(" error").replace(" ", "_") + "_se"
    raise DatasetError(f"Unexpected scikit-learn feature name: {name!r}")


def load_from_sklearn() -> pd.DataFrame:
    """Load scikit-learn's copy, checking the class coding instead of assuming it."""
    bunch = load_breast_cancer(as_frame=True)
    frame = bunch.data.rename(columns=_sklearn_to_canonical)
    code_to_letter = {i: {"malignant": "M", "benign": "B"}[str(n)]
                      for i, n in enumerate(bunch.target_names)}
    frame.insert(0, "diagnosis", bunch.target.map(code_to_letter))
    return frame


def load_from_uci(path: Path) -> pd.DataFrame:
    """Load the original comma-separated, header-less UCI file."""
    frame = pd.read_csv(path, header=None)
    if frame.shape[1] != 32:
        raise DatasetError(f"{path.name}: expected 32 columns, found {frame.shape[1]}")
    frame.columns = ["id", "diagnosis", *FEATURE_NAMES]
    return frame


def validate_dataset(frame: pd.DataFrame) -> None:
    """Raise DatasetError if the frame is not the published WDBC dataset."""
    missing = [f for f in FEATURE_NAMES if f not in frame.columns]
    if missing:
        raise DatasetError(f"Missing features: {missing}")
    if len(frame) != EXPECTED_ROWS:
        raise DatasetError(f"Expected {EXPECTED_ROWS} rows, found {len(frame)}")
    counts = frame["diagnosis"].map({"B": "Benign", "M": "Malignant"}).value_counts().to_dict()
    if counts != EXPECTED_COUNTS:
        raise DatasetError(f"Unexpected class counts: {counts}")
    values = frame[FEATURE_NAMES].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise DatasetError("The features contain missing or infinite values")
    # Malignant nuclei are larger on average: this detects an inverted target.
    radius = frame.groupby("diagnosis")["radius_mean"].mean()
    if not radius["M"] > radius["B"]:
        raise DatasetError("Class labels look inverted (malignant radius <= benign radius)")


def load_wdbc(source: str = "auto", raw_dir: Path = DATA_RAW) -> WDBCDataset:
    """Load WDBC. ``auto`` prefers a local UCI file and otherwise uses scikit-learn."""
    if source not in {"auto", "uci", "sklearn"}:
        raise ValueError("source must be 'auto', 'uci' or 'sklearn'")
    uci_path = raw_dir / UCI_FILENAME
    if source == "uci" or (source == "auto" and uci_path.exists()):
        if not uci_path.exists():
            raise FileNotFoundError(f"{uci_path} not found. Download it from UCI dataset 17.")
        frame, used = load_from_uci(uci_path), "uci"
        description = f"Original UCI file ({UCI_FILENAME}), dataset 17, doi:10.24432/C5DW2B"
    else:
        frame, used = load_from_sklearn(), "sklearn"
        description = ("sklearn.datasets.load_breast_cancer, documented by scikit-learn as a "
                       "copy of UCI WDBC (dataset 17, doi:10.24432/C5DW2B); no ID column")
    validate_dataset(frame)
    return WDBCDataset(frame=frame, source=used, source_description=description)


def save_raw_copy(dataset: WDBCDataset, raw_dir: Path = DATA_RAW) -> Path:
    """Write an untouched CSV copy of the loaded data for traceability."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"wdbc_{dataset.source}.csv"
    dataset.frame.to_csv(path, index=False)
    return path
