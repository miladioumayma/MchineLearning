"""Figures transcribed from Rahman et al. (2021), PeerJ CS 7:e344. Nothing here is ours."""
from __future__ import annotations

import pandas as pd

# Table 2, third partition (70/15/15): accuracy (%) by number of hidden neurons.
TABLE_2_THIRD_PARTITION = pd.DataFrame({
    "neurons": range(10, 21),
    "train_accuracy": [93.6, 94.5, 95.7, 97.2, 98.0, 98.5, 98.3, 97.8, 97.1, 96.8, 96.2],
    "val_accuracy": [93.1, 94.3, 94.9, 96.8, 97.5, 98.3, 98.2, 97.6, 97.1, 96.3, 96.3]})

# Table 3: testing accuracy (%) of the 30 runs.
TABLE_3_TEST_ACCURACY = pd.Series([
    98.7, 98.8, 99.2, 98.5, 98.6, 98.8, 99.2, 98.4, 99.2, 98.8, 98.8, 99.2, 98.6, 98.8, 98.7,
    98.9, 99.2, 99.2, 98.8, 98.9, 98.5, 98.7, 98.8, 98.3, 98.8, 99.0, 99.1, 98.4, 98.9, 98.6],
    index=pd.RangeIndex(1, 31, name="run"), name="test_accuracy")

# Figure 10 (test confusion matrix) with class 1 = normal, class 2 = malignant.
FIGURE_10 = {"normal_correct": 106, "malignant_correct": 62,
             "normal_as_malignant": 1, "malignant_as_normal": 1}

# Table 4, testing dataset (%).
TABLE_4_TEST = {"accuracy": 98.8, "sensitivity": 99.1, "specificity": 98.4, "f_score": 98.8}
REPORTED_TEST_ACCURACY = 98.8
