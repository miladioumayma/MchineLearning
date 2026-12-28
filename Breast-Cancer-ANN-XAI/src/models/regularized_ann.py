"""Model 3 - ANN regularised with dropout, L2 and early stopping."""
from __future__ import annotations

from itertools import product

from src.models.model_utils import ANNConfig

BASE = dict(activation="relu", optimizer="adam", learning_rate=1e-3, batch_size=32)
MAX_EPOCHS = 300
PATIENCE = 10
L2_STRENGTH = 1e-3


def regularized_candidates() -> list[ANNConfig]:
    """All 8 combinations of layers {1,2} x neurons {16,32} x dropout {0.2,0.3}."""
    return [ANNConfig(name="regularized_ann", hidden_layers=h, neurons=n, dropout=d,
                      l2=L2_STRENGTH, max_epochs=MAX_EPOCHS, patience=PATIENCE, **BASE)
            for h, n, d in product([1, 2], [16, 32], [0.2, 0.3])]


def ablation_variants(config: ANNConfig) -> dict[str, ANNConfig]:
    """Switch each technique on alone, then all together, for one architecture."""
    plain = config.with_changes(dropout=0.0, l2=0.0, patience=None)
    return {
        "No regularisation": plain,
        "Dropout only": plain.with_changes(dropout=config.dropout),
        "L2 only": plain.with_changes(l2=config.l2),
        "Early stopping only": plain.with_changes(patience=config.patience),
        "Dropout + L2 + early stopping": config,
    }
