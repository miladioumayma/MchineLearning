"""Training loops: single run, repeated seeds, cross-validation, repeated splits."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from src.data.preprocessing import fit_scaler, prepare_splits, scale
from src.evaluation.metrics import (DEFAULT_THRESHOLD, classification_metrics, composite_score,
                                    selection_score)
from src.models.model_utils import ANNConfig, build_ann, predict_malignant_probability

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

SUMMARY_METRICS = ("accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "log_loss")


@dataclass
class TrainingResult:
    """A trained model with its learning curves."""

    model: keras.Model
    config: ANNConfig
    history: pd.DataFrame
    best_epoch: int              # epoch whose weights the model carries (1-based)

    @property
    def epochs_run(self) -> int:
        """Number of epochs actually executed."""
        return len(self.history)


def _compile_epoch_function(model: keras.Model, X_train, y_train, X_val, y_val,
                            batch_size: int):
    """Compile 'one epoch of mini-batch updates + clean evaluation' into a single graph."""
    x, y = tf.constant(X_train, tf.float32), tf.constant(y_train, tf.int32)
    xv, yv = tf.constant(X_val, tf.float32), tf.constant(y_val, tf.int32)
    n_samples = len(X_train)
    loss_fn = keras.losses.SparseCategoricalCrossentropy()
    model.optimizer.build(model.trainable_variables)

    def evaluate(features, labels):
        proba = model(features, training=False)
        hits = tf.equal(tf.argmax(proba, axis=1, output_type=tf.int32), labels)
        return loss_fn(labels, proba), tf.reduce_mean(tf.cast(hits, tf.float32))

    @tf.function
    def run_epoch(order):
        for start in tf.range(0, n_samples, batch_size):
            rows = order[start:start + batch_size]
            with tf.GradientTape() as tape:
                proba = model(tf.gather(x, rows), training=True)
                loss = loss_fn(tf.gather(y, rows), proba)
                if model.losses:                       # L2 penalties, if any
                    loss += tf.add_n(model.losses)
            gradients = tape.gradient(loss, model.trainable_variables)
            model.optimizer.apply(gradients, model.trainable_variables)
        return (*evaluate(x, y), *evaluate(xv, yv))

    return run_epoch


def train_model(config: ANNConfig, X_train, y_train, X_val, y_val, seed: int) -> TrainingResult:
    """Train one network and return it with its learning curves.

    This performs the same updates as ``keras.Model.fit`` (see tests/test_training.py). It is
    written as an explicit compiled loop for two reasons:

    * ``fit`` spends ~75 ms of overhead per epoch, against 1-2 ms of useful work on 399 rows;
    * ``fit`` reports a training loss with dropout active and the L2 penalty included, but a
      validation loss without them. Here both curves are the plain cross-entropy in inference
      mode, so the gap between them really measures overfitting.

    With early stopping, the weights of the best validation-loss epoch are restored.
    """
    X_train, X_val = np.asarray(X_train), np.asarray(X_val)
    y_train, y_val = np.asarray(y_train), np.asarray(y_val)
    model = build_ann(config, seed)
    run_epoch = _compile_epoch_function(model, X_train, y_train, X_val, y_val, config.batch_size)
    rng = np.random.default_rng(seed)
    history, best_loss, best_epoch, best_weights = [], np.inf, 0, None
    for epoch in range(1, config.max_epochs + 1):
        order = tf.constant(rng.permutation(len(X_train)), tf.int32)
        loss, accuracy, val_loss, val_accuracy = (float(v) for v in run_epoch(order))
        history.append({"loss": loss, "accuracy": accuracy,
                        "val_loss": val_loss, "val_accuracy": val_accuracy})
        if config.patience is None:
            continue
        if val_loss < best_loss:
            best_loss, best_epoch, best_weights = val_loss, epoch, model.get_weights()
        elif epoch - best_epoch >= config.patience:
            break
    if best_weights is not None:
        model.set_weights(best_weights)
    frame = pd.DataFrame(history, index=pd.RangeIndex(1, len(history) + 1, name="epoch"))
    return TrainingResult(model, config, frame, best_epoch or len(frame))


def evaluate_over_seeds(config: ANNConfig, X_train, y_train, X_val, y_val,
                        seeds: list[int]) -> dict:
    """Mean validation metrics over several weight initialisations."""
    runs = []
    for seed in seeds:
        result = train_model(config, X_train, y_train, X_val, y_val, seed)
        val = classification_metrics(y_val, predict_malignant_probability(result.model, X_val))
        train = classification_metrics(y_train,
                                       predict_malignant_probability(result.model, X_train))
        runs.append({**{f"val_{k}": v for k, v in val.items()},
                     "train_log_loss": train["log_loss"], "train_accuracy": train["accuracy"],
                     "score": selection_score(val), "epochs_run": result.epochs_run})
    return pd.DataFrame(runs).mean().to_dict()


def cross_validate_config(config: ANNConfig, X: pd.DataFrame, y: pd.Series, seed: int,
                          n_splits: int = 5, n_repeats: int = 1,
                          threshold: float = DEFAULT_THRESHOLD
                          ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Repeated stratified k-fold CV with all preprocessing refitted inside each fold.

    In each fold, 15% of the fold's training rows are set aside to drive early stopping, so
    the scored rows influence neither the scaler, nor the weights, nor the stopping epoch.
    Returns (per-fold metrics, out-of-fold probabilities: one column per repeat).
    """
    splitter = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    out_of_fold = pd.DataFrame(np.nan, index=X.index, columns=range(n_repeats))
    rows = []
    for i, (fit_idx, score_idx) in enumerate(splitter.split(X, y)):
        X_fit, X_stop, y_fit, y_stop = train_test_split(
            X.iloc[fit_idx], y.iloc[fit_idx], test_size=0.15,
            stratify=y.iloc[fit_idx], random_state=seed + i)
        scaler = fit_scaler(X_fit)
        result = train_model(config, scale(scaler, X_fit), y_fit, scale(scaler, X_stop), y_stop,
                             seed=seed + i)
        proba = predict_malignant_probability(result.model, scale(scaler, X.iloc[score_idx]))
        out_of_fold.iloc[score_idx, i // n_splits] = proba
        metrics = classification_metrics(y.iloc[score_idx], proba, threshold)
        rows.append({"repeat": i // n_splits + 1, "fold": i % n_splits + 1, **metrics,
                     "composite": composite_score(metrics)})
    return pd.DataFrame(rows), out_of_fold


def repeated_random_splits(config: ANNConfig, X: pd.DataFrame, y: pd.Series,
                           n_runs: int, first_seed: int = 0) -> pd.DataFrame:
    """Independent 70/15/15 splits and initialisations (the article's 30-run protocol)."""
    rows = []
    for run in range(n_runs):
        s = prepare_splits(X, y, first_seed + run)
        result = train_model(config, s.X_train_scaled, s.y_train, s.X_val_scaled, s.y_val,
                             seed=first_seed + run)
        record = {"run": run + 1}
        for part, features, target in (("train", s.X_train_scaled, s.y_train),
                                       ("val", s.X_val_scaled, s.y_val),
                                       ("test", s.X_test_scaled, s.y_test)):
            m = classification_metrics(target, predict_malignant_probability(result.model, features))
            record |= {f"{part}_{k}": m[k] for k in ("accuracy", "recall", "f1", "roc_auc", "fn")}
        rows.append(record)
    return pd.DataFrame(rows)
