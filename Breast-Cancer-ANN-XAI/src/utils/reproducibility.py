"""Random-seed control and environment reporting."""
from __future__ import annotations

import os
import platform
from importlib.metadata import PackageNotFoundError, version

# Metal/GPU kernels are not deterministic, and these networks are too small to need a GPU.
# These variables are read when TensorFlow is first imported, so this module
# must be imported before `tensorflow` / `keras`.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

SEED = 42

TRACKED_PACKAGES = ("tensorflow", "tensorflow-cpu", "keras", "scikit-learn", "numpy",
                    "pandas", "shap", "optuna", "matplotlib", "seaborn", "joblib",
                    "fastapi", "pydantic")


def configure_determinism() -> None:
    """Request deterministic, single-threaded TensorFlow ops. Safe to call repeatedly."""
    tf.config.experimental.enable_op_determinism()
    try:
        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        # The TensorFlow runtime is already initialised; op determinism still applies.
        pass


def set_global_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy and TensorFlow in one call."""
    keras.utils.set_random_seed(seed)


def library_versions() -> dict[str, str]:
    """Return the versions of Python and of every tracked library that is installed."""
    versions = {"python": platform.python_version()}
    for package in TRACKED_PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    return versions
