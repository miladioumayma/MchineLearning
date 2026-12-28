"""Shared fixtures. Tests marked `artifacts` need the files produced by the notebook."""
from __future__ import annotations

import json

import pytest

from src.data.load_data import load_wdbc
from src.data.preprocessing import prepare_splits
from src.utils.paths import MODELS
from src.utils.reproducibility import SEED, configure_determinism

configure_determinism()
HAS_ARTIFACTS = (MODELS / "model_metadata.json").exists()


def pytest_configure(config):
    config.addinivalue_line("markers", "artifacts: requires the exported model bundle")


def pytest_collection_modifyitems(items):
    if not HAS_ARTIFACTS:
        skip = pytest.mark.skip(reason="run the notebook first to create the artifacts")
        for item in items:
            if "artifacts" in item.keywords:
                item.add_marker(skip)


@pytest.fixture(scope="session")
def dataset():
    return load_wdbc()


@pytest.fixture(scope="session")
def splits(dataset):
    return prepare_splits(dataset.features, dataset.target, SEED)


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from app.backend.main import app
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def metadata():
    return json.loads((MODELS / "model_metadata.json").read_text())


@pytest.fixture
def sample(splits):
    return {k: float(v) for k, v in splits.X_test.iloc[0].items()}
