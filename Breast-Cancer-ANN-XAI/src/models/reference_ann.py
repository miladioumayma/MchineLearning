"""Model 1 - reference ANN after Rahman et al. (2021), PeerJ CS 7:e344."""
from __future__ import annotations

import pandas as pd

from src.models.model_utils import ANNConfig

REFERENCE_CONFIG = ANNConfig(
    name="reference_ann", hidden_layers=1, neurons=15, activation="sigmoid",
    optimizer="sgd", learning_rate=0.1, batch_size=32, max_epochs=500, patience=6)


def provenance_table() -> pd.DataFrame:
    """Where every implementation parameter comes from: the article, or us."""
    rows = [
        ("Hidden layers", "1", "Stated in the article", ""),
        ("Hidden neurons", "15", "Stated in the article", "Its selected value"),
        ("Hidden activation", "sigmoid", "Stated in the article", ""),
        ("Output layer", "2 units, softmax", "Stated in the article", "MATLAB patternnet"),
        ("Loss", "cross-entropy", "Stated in the article", "Figure 5 caption"),
        ("Training algorithm", "mini-batch SGD", "Adapted",
         "Article says 'gradient descent', with no variant named"),
        ("Data split", "70/15/15", "Stated in the article",
         "But also described as a nested 399/170 split"),
        ("Early-stopping patience", "6 epochs", "Inferred",
         "Best epoch 20, training stopped at epoch 26"),
        ("Input features", "30", "Our choice", "Article states 31 inputs, without explanation"),
        ("Feature scaling", "StandardScaler", "Our choice", "Scaling method not described"),
        ("Learning rate", "0.1", "Our choice", "Not reported"),
        ("Batch size", "32", "Our choice", "Not reported"),
        ("Maximum epochs", "500", "Our choice", "Not reported"),
        ("Weight initialisation", "Glorot uniform (Keras default)", "Our choice", "Not reported"),
    ]
    return pd.DataFrame(rows, columns=["Parameter", "Our implementation", "Origin", "Note"])
