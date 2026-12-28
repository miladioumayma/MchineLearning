"""Model construction, the training loop, metrics and the threshold rule."""
import numpy as np
import pytest

from src.evaluation.metrics import (choose_threshold, classification_metrics,
                                    corrected_paired_test, wilson_interval)
from src.models.model_utils import ANNConfig, build_ann, predict_malignant_probability
from src.models.reference_ann import REFERENCE_CONFIG
from src.models.optimized_ann import optimized_config
from src.training import train as train_module
from src.training.train import train_model


def arrays(s):
    return s.X_train_scaled, s.y_train, s.X_val_scaled, s.y_val


def test_reference_architecture():
    model = build_ann(REFERENCE_CONFIG, seed=0)
    assert REFERENCE_CONFIG.architecture == "30-15-2"
    assert model.count_params() == (30 * 15 + 15) + (15 * 2 + 2)
    assert [layer.activation.__name__ for layer in model.layers] == ["sigmoid", "softmax"]


def test_search_space_is_enforced():
    with pytest.raises(ValueError, match="outside"):
        optimized_config({"momentum": 0.9})


@pytest.mark.parametrize("optimizer", ["sgd", "adam"])
def test_training_loop_matches_keras_fit(splits, monkeypatch, optimizer):
    """With the same batch order, our compiled loop and keras fit() give the same weights."""
    config = ANNConfig(name="m", optimizer=optimizer, l2=1e-3, batch_size=64, max_epochs=4,
                       learning_rate=0.01)

    class NoShuffle:
        def permutation(self, n):
            return np.arange(n)

    monkeypatch.setattr(train_module.np.random, "default_rng", lambda seed: NoShuffle())
    ours = train_model(config, *arrays(splits), seed=3).model
    reference = build_ann(config, seed=3)
    reference.fit(splits.X_train_scaled, splits.y_train.to_numpy(), epochs=4, batch_size=64,
                  shuffle=False, verbose=0)
    for a, b in zip(ours.get_weights(), reference.get_weights()):
        np.testing.assert_allclose(a, b, atol=1e-5)


def test_training_is_deterministic(splits):
    config = ANNConfig(name="m", dropout=0.3, max_epochs=5)
    a, b = (train_model(config, *arrays(splits), seed=1) for _ in range(2))
    for x, y in zip(a.model.get_weights(), b.model.get_weights()):
        np.testing.assert_array_equal(x, y)


def test_early_stopping_restores_the_best_weights(splits):
    config = ANNConfig(name="m", neurons=64, learning_rate=0.01, max_epochs=200, patience=5)
    result = train_model(config, *arrays(splits), seed=0)
    assert result.epochs_run == result.best_epoch + 5
    proba = predict_malignant_probability(result.model, splits.X_val_scaled)
    achieved = classification_metrics(splits.y_val, proba)["log_loss"]
    assert achieved == pytest.approx(result.history["val_loss"].min(), abs=1e-4)


def test_metrics_use_malignant_as_positive():
    m = classification_metrics([1, 1, 0, 0, 0], [0.9, 0.2, 0.1, 0.7, 0.3])
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 2)
    assert m["recall"] == 0.5 and m["specificity"] == pytest.approx(2 / 3)


def test_threshold_is_the_highest_that_reaches_the_target():
    y, p = [1, 1, 1, 0, 0], [0.9, 0.6, 0.30, 0.2, 0.1]
    assert choose_threshold(y, p, min_recall=1.0).threshold == 0.30


def test_wilson_interval_known_value():
    low, high = wilson_interval(32, 32)
    assert low == pytest.approx(0.8928, abs=1e-3) and high == 1.0


def test_corrected_test_reduces_to_the_paired_t_test_without_overlap():
    from scipy.stats import ttest_1samp
    d = np.array([0.01, 0.03, -0.01, 0.02, 0.04])
    _, p_plain = corrected_paired_test(d, test_train_ratio=0.0)
    _, p_corrected = corrected_paired_test(d, test_train_ratio=0.25)
    assert p_plain == pytest.approx(ttest_1samp(d, 0).pvalue)
    assert p_corrected > p_plain
