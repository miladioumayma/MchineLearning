"""Model 2 - ANN whose architecture and optimiser are tuned with Optuna."""
from __future__ import annotations

from src.models.model_utils import ANNConfig

SEARCH_SPACE: dict[str, list] = {
    "hidden_layers": [1, 2],
    "neurons": [8, 16, 32, 64],
    "activation": ["relu", "tanh"],
    "optimizer": ["adam", "sgd"],
    "learning_rate": [1e-4, 1e-3, 1e-2],
    "batch_size": [16, 32, 64],
}
# Fixed training budget and no early stopping: Model 2 isolates the effect of the
# architecture / optimiser. Regularisation is studied separately in Model 3.
FIXED_EPOCHS = 100


def optimized_config(params: dict) -> ANNConfig:
    """Build the Model 2 configuration from a set of searched parameters."""
    unknown = set(params) - set(SEARCH_SPACE)
    if unknown:
        raise ValueError(f"Parameters outside the search space: {sorted(unknown)}")
    return ANNConfig(name="optimized_ann", max_epochs=FIXED_EPOCHS, patience=None, **params)
