"""Hyperparameter searches. Only training and validation data are ever passed in."""
from __future__ import annotations

import optuna
import pandas as pd

from src.models.model_utils import ANNConfig
from src.models.optimized_ann import SEARCH_SPACE, optimized_config
from src.training.experiment_tracking import ExperimentTracker
from src.training.train import evaluate_over_seeds


def run_optuna_search(X_train, y_train, X_val, y_val, n_trials: int, seeds: list[int],
                      sampler_seed: int, tracker: ExperimentTracker) -> optuna.Study:
    """TPE search over SEARCH_SPACE; a repeated configuration reuses its cached result."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cache: dict[tuple, dict] = {}

    def objective(trial: optuna.Trial) -> float:
        params = {k: trial.suggest_categorical(k, v) for k, v in SEARCH_SPACE.items()}
        key = tuple(params.values())
        repeated = key in cache
        if not repeated:
            cache[key] = evaluate_over_seeds(optimized_config(params), X_train, y_train,
                                             X_val, y_val, seeds)
        result = cache[key]
        tracker.log(trial=trial.number, **params, repeated=repeated, **result)
        return result["score"]

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=sampler_seed,
                                                                   n_startup_trials=15))
    study.optimize(objective, n_trials=n_trials)
    tracker.save()
    return study


def compare_configs(configs: dict[str, ANNConfig], X_train, y_train, X_val, y_val,
                    seeds: list[int], tracker: ExperimentTracker) -> pd.DataFrame:
    """Evaluate named configurations over the same seeds; returned best first."""
    for label, config in configs.items():
        result = evaluate_over_seeds(config, X_train, y_train, X_val, y_val, seeds)
        tracker.log(variant=label, **config.to_dict(), **result)
    tracker.save()
    return tracker.frame.sort_values("score", ascending=False, kind="stable")


def neuron_sweep(config: ANNConfig, neurons: range, X_train, y_train, X_val, y_val,
                 seeds: list[int], tracker: ExperimentTracker) -> pd.DataFrame:
    """Vary only the hidden-layer width (the factor studied in the reference article)."""
    for n in neurons:
        result = evaluate_over_seeds(config.with_changes(neurons=n), X_train, y_train,
                                     X_val, y_val, seeds)
        tracker.log(**{"neurons": n, "n_seeds": len(seeds), **result})
    tracker.save()
    return tracker.frame
