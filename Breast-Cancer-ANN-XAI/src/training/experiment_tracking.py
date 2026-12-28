"""Minimal file-based experiment tracking (CSV + JSON)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.paths import EXPERIMENTS


class _NumpyEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def save_json(payload: dict | list, path: Path) -> Path:
    """Write JSON, converting NumPy scalars and arrays."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, cls=_NumpyEncoder))
    return path


class ExperimentTracker:
    """Collects one record per training run and writes them to a single CSV."""

    def __init__(self, name: str, folder: Path = EXPERIMENTS) -> None:
        self.path = folder / f"{name}.csv"
        self._records: list[dict] = []

    def log(self, **record) -> None:
        """Add a run. The UTC time of the run is recorded with it."""
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._records.append({**record, "logged_at": stamp})

    @property
    def frame(self) -> pd.DataFrame:
        """All records logged so far."""
        return pd.DataFrame(self._records)

    def save(self) -> Path:
        """Write every record to CSV."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.frame.to_csv(self.path, index=False)
        return self.path
