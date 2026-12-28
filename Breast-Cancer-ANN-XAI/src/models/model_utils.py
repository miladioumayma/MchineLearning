"""Shared ANN configuration, construction and prediction helpers."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from src.utils.reproducibility import set_global_seed

import keras  # noqa: E402  (after reproducibility, which sets TensorFlow's env variables)

N_FEATURES = 30
N_CLASSES = 2
MALIGNANT_INDEX = 1


@dataclass(frozen=True)
class ANNConfig:
    """Everything needed to rebuild and retrain one feed-forward classifier."""

    name: str
    hidden_layers: int = 1
    neurons: int = 15
    activation: str = "relu"
    optimizer: str = "adam"
    learning_rate: float = 1e-3
    batch_size: int = 32
    dropout: float = 0.0
    l2: float = 0.0
    max_epochs: int = 100
    patience: int | None = None      # None = no early stopping

    def __post_init__(self) -> None:
        if self.hidden_layers < 1 or self.neurons < 1:
            raise ValueError("hidden_layers and neurons must be >= 1")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.optimizer not in {"adam", "sgd"}:
            raise ValueError("optimizer must be 'adam' or 'sgd'")

    @property
    def architecture(self) -> str:
        """Compact layer sizes, e.g. '30-15-2'."""
        return "-".join(map(str, [N_FEATURES, *[self.neurons] * self.hidden_layers, N_CLASSES]))

    def to_dict(self) -> dict:
        """Plain-dict view for JSON / tables."""
        return asdict(self)

    def with_changes(self, **changes) -> "ANNConfig":
        """Copy with some fields replaced."""
        return replace(self, **changes)


def build_ann(config: ANNConfig, seed: int) -> keras.Model:
    """Build and compile: input(30) -> [dense (+dropout)] x n -> softmax(2)."""
    set_global_seed(seed)
    regularizer = keras.regularizers.l2(config.l2) if config.l2 > 0 else None
    layers: list = [keras.Input(shape=(N_FEATURES,), name="features")]
    for i in range(1, config.hidden_layers + 1):
        layers.append(keras.layers.Dense(config.neurons, activation=config.activation,
                                         kernel_regularizer=regularizer, name=f"hidden_{i}"))
        if config.dropout > 0:
            layers.append(keras.layers.Dropout(config.dropout, name=f"dropout_{i}"))
    layers.append(keras.layers.Dense(N_CLASSES, activation="softmax", name="class_probabilities"))
    model = keras.Sequential(layers, name=config.name)
    optimizer = (keras.optimizers.Adam(config.learning_rate) if config.optimizer == "adam"
                 else keras.optimizers.SGD(config.learning_rate))
    model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def predict_malignant_probability(model: keras.Model, X_scaled: np.ndarray) -> np.ndarray:
    """P(malignant) for already scaled inputs."""
    X = np.atleast_2d(np.asarray(X_scaled, dtype="float32"))
    return keras.ops.convert_to_numpy(model(X, training=False))[:, MALIGNANT_INDEX].astype(float)


def load_ann(path: Path) -> keras.Model:
    """Load a saved .keras model, with an explicit error if it is absent."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Model file not found: {path}. Run the training pipeline first.")
    return keras.models.load_model(path)
