"""Data loading, feature order, encoding, splitting and scaling."""
import numpy as np
import pandas as pd
import pytest

from src.data.load_data import (FEATURE_NAMES, DatasetError, load_from_sklearn, load_wdbc,
                                validate_dataset)
from src.data.preprocessing import fit_scaler, scale, stratified_split


def test_shape_classes_and_quality(dataset):
    assert dataset.features.shape == (569, 30)
    assert dataset.target.value_counts().to_dict() == {0: 357, 1: 212}
    assert not dataset.features.isna().any().any()
    assert "id" not in dataset.features and "diagnosis" not in dataset.features


def test_feature_order_is_uci_order():
    assert len(set(FEATURE_NAMES)) == 30
    assert FEATURE_NAMES[0] == "radius_mean"
    assert FEATURE_NAMES[10] == "radius_se"
    assert FEATURE_NAMES[29] == "fractal_dimension_worst"


def test_malignant_is_one(dataset):
    means = dataset.features["radius_mean"].groupby(dataset.target).mean()
    assert means[1] > means[0]


def test_inverted_labels_are_detected():
    frame = load_from_sklearn()
    # Negating the radius reverses the class ordering while keeping the published counts.
    frame["radius_mean"] = -frame["radius_mean"]
    with pytest.raises(DatasetError, match="inverted"):
        validate_dataset(frame)


def test_wrong_row_count_is_rejected():
    with pytest.raises(DatasetError, match="rows"):
        validate_dataset(load_from_sklearn().iloc[:-1])


def test_uci_format_gives_the_same_data(tmp_path, dataset):
    """A file in the header-less UCI layout is parsed to the same features and target."""
    frame = load_from_sklearn()
    frame.insert(0, "id", range(len(frame)))
    frame[["id", "diagnosis", *FEATURE_NAMES]].to_csv(tmp_path / "wdbc.data", header=False,
                                                      index=False)
    uci = load_wdbc(raw_dir=tmp_path)
    assert uci.source == "uci"
    pd.testing.assert_frame_equal(uci.features, dataset.features)
    assert (uci.target == dataset.target).all()


def test_split_is_disjoint_stratified_and_reproducible(dataset, splits):
    parts = [set(p.index) for p in (splits.X_train, splits.X_val, splits.X_test)]
    assert [len(p) for p in parts] == [399, 85, 85]
    assert len(set.union(*parts)) == 569
    for y in (splits.y_train, splits.y_val, splits.y_test):
        assert abs(y.mean() - 212 / 569) < 0.01
    again = stratified_split(dataset.features, dataset.target, seed=42)
    assert list(again[2].index) == list(splits.X_test.index)


def test_scaler_uses_training_rows_only(splits):
    np.testing.assert_allclose(splits.scaler.mean_, splits.X_train.mean().to_numpy())
    np.testing.assert_allclose(splits.X_train_scaled.mean(axis=0), 0, atol=1e-5)
    np.testing.assert_allclose(splits.X_train_scaled.std(axis=0), 1, atol=1e-5)
    assert np.abs(splits.X_test_scaled.mean(axis=0)).max() > 1e-3


def test_scale_restores_the_feature_order(splits):
    shuffled = splits.X_test[FEATURE_NAMES[::-1]]
    np.testing.assert_array_equal(scale(fit_scaler(splits.X_train), shuffled),
                                  splits.X_test_scaled)
