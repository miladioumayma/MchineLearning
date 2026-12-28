"""Request / response schemas. Invalid input is always rejected, never repaired."""
from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

from src.data.load_data import FEATURE_NAMES


class SampleRequest(BaseModel):
    """The 30 measurements, by name (recommended) or as a list in canonical order."""

    model_config = ConfigDict(extra="forbid")
    features: dict[str, float]

    @field_validator("features", mode="before")
    @classmethod
    def check_features(cls, raw: Any) -> dict[str, float]:
        """Check dimension, names, types, finiteness and sign."""
        if isinstance(raw, list):
            if len(raw) != len(FEATURE_NAMES):
                raise ValueError(f"expected {len(FEATURE_NAMES)} values, got {len(raw)}")
            raw = dict(zip(FEATURE_NAMES, raw))
        if not isinstance(raw, dict):
            raise ValueError("features must be an object or a list of 30 numbers")
        problems = []
        if missing := [f for f in FEATURE_NAMES if f not in raw]:
            problems.append(f"missing features: {', '.join(missing)}")
        if unknown := [str(k) for k in raw if k not in FEATURE_NAMES]:
            problems.append(f"unknown features: {', '.join(unknown)}")
        for name in FEATURE_NAMES:
            if name not in raw:
                continue
            value = raw[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                problems.append(f"{name}: must be a number")
            elif not math.isfinite(value):
                problems.append(f"{name}: must be finite (NaN and infinity are rejected)")
            elif value < 0:
                problems.append(f"{name}: a physical measurement cannot be negative")
        if problems:
            raise ValueError("; ".join(problems))
        return {name: float(raw[name]) for name in FEATURE_NAMES}


class PredictionResponse(BaseModel):
    """Result of a classification."""

    predicted_class: str
    probabilities: dict[str, float]
    decision_threshold: float
    out_of_range_features: list[str]
    disclaimer: str = "Academic prototype. Not a medical device and not a diagnosis."


class Contribution(BaseModel):
    """SHAP contribution of one feature to P(malignant)."""

    feature: str
    value: float
    shap_value: float


class ExplanationResponse(PredictionResponse):
    """A prediction with its SHAP decomposition: base_value + contributions = P(malignant)."""

    base_value: float
    contributions: list[Contribution]


class HealthResponse(BaseModel):
    """Service status."""

    status: str
    model_loaded: bool
    preprocessing_loaded: bool
    explainer_loaded: bool
    model_name: str | None = None
    detail: str | None = None
