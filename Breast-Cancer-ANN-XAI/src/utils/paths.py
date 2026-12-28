"""Project paths, all derived from this file's location (no hard-coded local paths)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
PREPROCESSING = ROOT / "preprocessing"
FIGURES = ROOT / "results" / "figures"
METRICS = ROOT / "results" / "metrics"
EXPERIMENTS = ROOT / "results" / "experiments"
SHAP_RESULTS = ROOT / "explainability" / "shap_results"


def ensure_directories() -> None:
    """Create every output directory if it does not exist yet."""
    for path in (DATA_RAW, DATA_PROCESSED, MODELS, PREPROCESSING,
                 FIGURES, METRICS, EXPERIMENTS, SHAP_RESULTS):
        path.mkdir(parents=True, exist_ok=True)
