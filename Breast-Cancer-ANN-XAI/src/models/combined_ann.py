"""Model 4 - Model 2's architecture combined with regularisation from Model 3."""
from __future__ import annotations

from src.models.model_utils import ANNConfig


def combined_candidates(optimized: ANNConfig, regularized: ANNConfig) -> dict[str, ANNConfig]:
    """Regularisation subsets applied to the optimised architecture.

    Early stopping is always on (it costs nothing at inference time); dropout and L2 use
    the strengths retained for Model 3 and are switched on separately and together.
    """
    base = optimized.with_changes(name="combined_ann", max_epochs=regularized.max_epochs,
                                  patience=regularized.patience, dropout=0.0, l2=0.0)
    return {
        "Early stopping": base,
        "Early stopping + L2": base.with_changes(l2=regularized.l2),
        "Early stopping + dropout": base.with_changes(dropout=regularized.dropout),
        "Early stopping + L2 + dropout": base.with_changes(l2=regularized.l2,
                                                           dropout=regularized.dropout),
    }
