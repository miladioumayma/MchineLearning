"""All project figures, in one consistent style. Every function returns the Figure."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from src.data.load_data import CHARACTERISTICS, CLASS_NAMES, FEATURE_NAMES, STATISTICS
from src.evaluation.metrics import classification_metrics, predict_labels
from src.utils.paths import FIGURES

INK, MUTED, GRID = "#1d1d2b", "#62627a", "#e6e6ee"
CLASS_COLORS = {"Benign": "#2a78d6", "Malignant": "#c2326f"}
MODEL_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
STATISTIC_LABELS = {"mean": "mean", "se": "standard error", "worst": "worst"}
SEQUENTIAL = LinearSegmentedColormap.from_list("seq", ["#f3f7fd", "#2a78d6", "#123a6b"])
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1d5fb0", "#8fb8ea", "#f0f0f3",
                                                      "#e29ab9", "#a8215a"])


def set_style() -> None:
    """Apply the project's Matplotlib defaults."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
        "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": "#b9b9c8", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
        "lines.linewidth": 2, "figure.constrained_layout.use": True,
    })


def pretty(feature: str) -> str:
    """'concave_points_worst' -> 'concave points (worst)'."""
    base, stat = feature.rsplit("_", 1)
    return f"{base.replace('_', ' ')} ({stat})"


def save_figure(fig: Figure, name: str, folder: Path = FIGURES) -> Path:
    """Save as PNG and return the path."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path)
    return path


# ---------------------------------------------------------------- exploratory analysis
def plot_target_distribution(y: pd.Series) -> Figure:
    """Class counts and shares."""
    counts = [int((y == i).sum()) for i in range(2)]
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    bars = ax.bar(CLASS_NAMES, counts, width=0.55, color=[CLASS_COLORS[c] for c in CLASS_NAMES])
    ax.bar_label(bars, [f"{c} ({c / len(y):.1%})" for c in counts], padding=3)
    ax.set(title="Diagnosis distribution", ylabel="Number of samples", xlabel="Diagnosis",
           ylim=(0, max(counts) * 1.15))
    ax.grid(axis="x", visible=False)
    return fig


def plot_feature_distributions(X: pd.DataFrame, y: pd.Series) -> Figure:
    """Density of the 30 features by class: rows = characteristics, columns = statistics."""
    fig, axes = plt.subplots(10, 3, figsize=(12, 22))
    for row, characteristic in enumerate(CHARACTERISTICS):
        for col, stat in enumerate(STATISTICS):
            ax, values = axes[row, col], X[f"{characteristic}_{stat}"]
            bins = np.histogram_bin_edges(values, bins=28)
            for label, name in enumerate(CLASS_NAMES):
                ax.hist(values[y == label], bins=bins, density=True, alpha=0.55,
                        color=CLASS_COLORS[name], label=name)
            ax.set_title(f"{characteristic.replace('_', ' ')}, {STATISTIC_LABELS[stat]}",
                         fontsize=10)
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel("Density")
    axes[0, 0].legend()
    fig.suptitle("Distribution of the 30 features by diagnosis", fontweight="bold", fontsize=14)
    return fig


def plot_outliers(X: pd.DataFrame, y: pd.Series) -> Figure:
    """Box plots of z-scores, features sorted by median gap between the classes."""
    z = (X - X.mean()) / X.std()
    long = z.assign(Diagnosis=y.map(dict(enumerate(CLASS_NAMES)))).melt(
        "Diagnosis", var_name="feature", value_name="z")
    medians = long.groupby(["feature", "Diagnosis"])["z"].median().unstack()
    order = (medians["Malignant"] - medians["Benign"]).sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.boxplot(long, y="feature", x="z", hue="Diagnosis", order=order, hue_order=CLASS_NAMES,
                palette=CLASS_COLORS, ax=ax, fliersize=2, linewidth=0.8, width=0.75)
    ax.set_yticks(range(len(order)), [pretty(f) for f in order])
    ax.set(title="Spread and outliers of the standardised features", ylabel="",
           xlabel="Standard deviations from the overall mean")
    ax.legend(title=None, loc="lower right")
    return fig


def plot_correlation_heatmap(X: pd.DataFrame) -> Figure:
    """Pearson correlation of the 30 features (lower triangle)."""
    corr = X.corr()
    corr.index = corr.columns = [pretty(c) for c in corr.columns]
    fig, ax = plt.subplots(figsize=(11.5, 9.8))
    sns.heatmap(corr, mask=np.triu(np.ones_like(corr, dtype=bool)), cmap=DIVERGING, vmin=-1,
                vmax=1, square=True, linewidths=0.4, ax=ax,
                cbar_kws={"shrink": 0.7, "label": "Pearson correlation"})
    ax.set_title("Correlation between the 30 features")
    ax.grid(False)
    return fig


def plot_target_correlation(X: pd.DataFrame, y: pd.Series) -> Figure:
    """Point-biserial correlation of each feature with the malignant class."""
    corr = X.corrwith(y).sort_values()
    fig, ax = plt.subplots(figsize=(8, 7.5))
    ax.barh([pretty(f) for f in corr.index], corr, height=0.7,
            color=np.where(corr >= 0, CLASS_COLORS["Malignant"], CLASS_COLORS["Benign"]))
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set(title="Correlation of each feature with malignancy",
           xlabel="Correlation with target (Malignant = 1)")
    ax.grid(axis="y", visible=False)
    return fig


def plot_feature_pairs(X: pd.DataFrame, y: pd.Series, pairs: list[tuple[str, str]]) -> Figure:
    """Scatter plots of selected feature pairs."""
    fig, axes = plt.subplots(1, len(pairs), figsize=(4.4 * len(pairs), 4))
    for ax, (a, b) in zip(np.atleast_1d(axes), pairs):
        for label, name in enumerate(CLASS_NAMES):
            ax.scatter(X.loc[y == label, a], X.loc[y == label, b], s=22, alpha=0.7,
                       color=CLASS_COLORS[name], edgecolor="white", linewidth=0.4, label=name)
        ax.set(xlabel=pretty(a), ylabel=pretty(b), title=f"{pretty(a)}\nvs {pretty(b)}")
    np.atleast_1d(axes)[0].legend()
    return fig


# ---------------------------------------------------------------- modelling
def plot_learning_curves(history: pd.DataFrame, title: str, best_epoch: int | None = None
                         ) -> Figure:
    """Training / validation loss and accuracy (same inference-mode measure for both)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, metric, label in ((axes[0], "loss", "Cross-entropy"),
                              (axes[1], "accuracy", "Accuracy")):
        ax.plot(history.index, history[metric], color=MODEL_COLORS[0], label="Training")
        ax.plot(history.index, history[f"val_{metric}"], color=MODEL_COLORS[1],
                label="Validation")
        if best_epoch is not None:
            ax.axvline(best_epoch, color=MUTED, linestyle=":", linewidth=1.4,
                       label=f"Weights kept (epoch {best_epoch})")
        ax.set(xlabel="Epoch", ylabel=label, title=f"{title}: {label.lower()}")
    axes[0].set_ylim(bottom=0)
    axes[0].legend()
    return fig


def plot_neuron_sweep(sweep: pd.DataFrame, article: pd.DataFrame) -> Figure:
    """Our width sweep next to the article's Table 2 (70/15/15 partition)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    axes[0].plot(article["neurons"], article["train_accuracy"], "o-", color=MODEL_COLORS[0],
                 label="Training")
    axes[0].plot(article["neurons"], article["val_accuracy"], "o-", color=MODEL_COLORS[1],
                 label="Validation")
    axes[0].set_title("Reported in the article (Table 2)")
    axes[1].plot(sweep["neurons"], 100 * sweep["train_accuracy"], "o-", color=MODEL_COLORS[0])
    axes[1].plot(sweep["neurons"], 100 * sweep["val_accuracy"], "o-", color=MODEL_COLORS[1])
    axes[1].set_title("Our reproduction (mean over seeds)")
    for ax in axes:
        ax.axvline(15, color=MUTED, linestyle=":", linewidth=1.4)
        ax.set(xlabel="Neurons in the hidden layer", ylabel="Accuracy (%)", ylim=(92, 100.3))
        ax.set_xticks(range(10, 21))
    axes[0].legend(loc="lower right")
    return fig


def plot_search_history(trials: pd.DataFrame) -> Figure:
    """Score of every Optuna trial and the best score so far."""
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.scatter(trials["trial"], trials["score"], s=34, color=MODEL_COLORS[0], alpha=0.75,
               edgecolor="white", label="Trial")
    ax.plot(trials["trial"], trials["score"].cummax(), color=MODEL_COLORS[1],
            label="Best so far", drawstyle="steps-post")
    ax.set(title="Optuna search history", xlabel="Trial", ylabel="Validation selection score")
    ax.legend(loc="lower right")
    return fig


def plot_hyperparameter_effects(trials: pd.DataFrame, parameters: list[str]) -> Figure:
    """Score of each distinct configuration, grouped by the value of each hyperparameter."""
    unique = trials[~trials["repeated"]]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharey=True)
    rng = np.random.default_rng(0)
    for ax, parameter in zip(axes.ravel(), parameters):
        for i, (value, group) in enumerate(unique.groupby(parameter)):
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(group)), group["score"], s=26,
                       color=MODEL_COLORS[0], alpha=0.55, edgecolor="white", linewidth=0.4)
            ax.hlines(group["score"].median(), i - 0.25, i + 0.25, color=MODEL_COLORS[1],
                      linewidth=2.5)
        values = [str(v) for v in sorted(unique[parameter].unique())]
        ax.set_xticks(range(len(values)), values)
        ax.set_title(parameter.replace("_", " ").capitalize())
        ax.grid(axis="x", visible=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Selection score")
    fig.suptitle("Score by hyperparameter value (orange line = median)", fontweight="bold")
    return fig


def plot_ablation(table: pd.DataFrame, title: str) -> Figure:
    """Validation loss and train/validation loss gap for each regularisation variant."""
    table = table.sort_values("val_log_loss", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(table) + 1.6))
    rows = np.arange(len(table))
    ax.hlines(rows, table["train_log_loss"], table["val_log_loss"], color="#b9b9c8", linewidth=3)
    for column, color, label in (("train_log_loss", MODEL_COLORS[0], "Training"),
                                 ("val_log_loss", MODEL_COLORS[1], "Validation")):
        ax.scatter(table[column], rows, s=70, color=color, zorder=3, label=label)
        for x, r in zip(table[column], rows):
            ax.annotate(f"{x:.3f}", (x, r), textcoords="offset points", xytext=(0, 9),
                        ha="center", fontsize=8.5, color=MUTED)
    ax.set_yticks(rows, table["variant"])
    ax.set(title=title, xlabel="Cross-entropy (mean over seeds, lower is better)", xlim=(0, None),
           ylim=(-0.5, len(table) - 0.4))
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    return fig


# ---------------------------------------------------------------- evaluation
def plot_metric_comparison(table: pd.DataFrame, metrics: dict[str, str], title: str,
                           ylim: tuple[float, float] = (0.85, 1.01)) -> Figure:
    """Dot plot of metrics, one row per model (a truncated axis is legitimate for dots)."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.3 * len(metrics) + 1.2, 2.9),
                             sharey=True, squeeze=False)
    rows = np.arange(len(table))[::-1]
    for ax, (column, label) in zip(axes[0], metrics.items()):
        ax.hlines(rows, ylim[0], table[column], color=GRID, linewidth=4)
        ax.scatter(table[column], rows, s=95, color=MODEL_COLORS[:len(table)], zorder=3)
        for x, r in zip(table[column], rows):
            ax.annotate(f"{x:.3f}", (x, r), textcoords="offset points", xytext=(0, 9),
                        ha="center", fontsize=9)
        ax.set(title=label, xlim=ylim, ylim=(-0.5, len(table) - 0.3))
        ax.grid(axis="y", visible=False)
    axes[0, 0].set_yticks(rows, table.index)
    fig.suptitle(title, fontweight="bold")
    return fig


def plot_roc_curves(y_true, probabilities: dict[str, np.ndarray]) -> Figure:
    """All ROC curves on shared axes, plus a zoom on the informative corner."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5))
    styles = ["-", "--", "-.", ":"]
    for (name, proba), color, style in zip(probabilities.items(), MODEL_COLORS, styles):
        fpr, tpr, _ = roc_curve(y_true, proba)
        for ax in axes:
            ax.plot(fpr, tpr, color=color, linestyle=style,
                    label=f"{name} (AUC = {roc_auc_score(y_true, proba):.4f})")
    axes[0].plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=":", label="Chance")
    axes[0].set(title="ROC curves on the test set", xlim=(-0.01, 1), ylim=(0, 1.01))
    axes[1].set(title="Zoom on the top-left corner", xlim=(-0.005, 0.25), ylim=(0.8, 1.005))
    for ax in axes:
        ax.set(xlabel="False positive rate (1 - specificity)",
               ylabel="True positive rate (malignant recall)")
    axes[0].legend(loc="lower right", fontsize=9)
    return fig


def plot_confusion_matrices(y_true, probabilities: dict[str, np.ndarray],
                            thresholds: dict[str, float] | None = None) -> Figure:
    """One confusion matrix per entry."""
    n = len(probabilities)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 3.5), squeeze=False)
    names = {(0, 0): "true negatives", (0, 1): "false positives",
             (1, 0): "false negatives", (1, 1): "true positives"}
    for ax, (name, proba) in zip(axes[0], probabilities.items()):
        threshold = (thresholds or {}).get(name, 0.5)
        cm = confusion_matrix(y_true, predict_labels(proba, threshold), labels=[0, 1])
        ax.imshow(cm, cmap=SEQUENTIAL, vmin=0, vmax=cm.max())
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, f"{value}\n", ha="center", va="center", fontsize=17,
                    color="white" if value > cm.max() / 3 else INK, fontweight="bold")
            ax.text(j, i + 0.2, names[i, j], ha="center", va="center", fontsize=8,
                    color="white" if value > cm.max() / 3 else MUTED)
        ax.set_xticks([0, 1], CLASS_NAMES)
        ax.set_yticks([0, 1], CLASS_NAMES, rotation=90, va="center")
        ax.set(title=name, xlabel="Predicted", ylabel="Actual")
        ax.grid(False)
    return fig


def plot_cv_scores(folds: pd.DataFrame, metrics: dict[str, str]) -> Figure:
    """Per-fold scores with mean and standard deviation for each model."""
    models = list(folds["model"].unique())
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.7 * len(metrics) + 1.2, 3.3),
                             sharey=True)
    rng = np.random.default_rng(0)
    for ax, (column, label) in zip(axes, metrics.items()):
        for r, (model, color) in enumerate(zip(models, MODEL_COLORS)):
            values, y = folds.loc[folds["model"] == model, column], len(models) - 1 - r
            ax.scatter(values, y + rng.uniform(-0.16, 0.16, len(values)), s=20, color=color,
                       alpha=0.45)
            ax.errorbar(values.mean(), y, xerr=values.std(), fmt="D", color=INK, markersize=6,
                        capsize=4, linewidth=1.5)
            ax.annotate(f"{values.mean():.3f}", (values.mean(), y), textcoords="offset points",
                        xytext=(0, 10), ha="center", fontsize=9)
        ax.set(title=label, ylim=(-0.5, len(models) - 0.3))
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(models))[::-1], models)
    fig.suptitle("Cross-validation on the development data (dots = folds, diamond = mean ± SD)",
                 fontweight="bold")
    return fig


def plot_threshold_curve(y_true, proba, chosen: float) -> Figure:
    """Recall and specificity as functions of the decision threshold."""
    grid = np.round(np.arange(0.02, 0.99, 0.01), 2)
    scores = pd.DataFrame([classification_metrics(y_true, proba, t) for t in grid], index=grid)
    fig, ax = plt.subplots(figsize=(8, 3.9))
    ax.plot(grid, scores["recall"], color=CLASS_COLORS["Malignant"], label="Malignant recall")
    ax.plot(grid, scores["specificity"], color=CLASS_COLORS["Benign"], label="Specificity")
    ax.axvline(chosen, color=INK, linestyle="--", linewidth=1.3,
               label=f"Chosen threshold = {chosen:.2f}")
    ax.axvline(0.5, color=MUTED, linestyle=":", linewidth=1.3, label="Default threshold = 0.50")
    ax.set(title="Choosing the decision threshold on out-of-fold development predictions",
           xlabel="Threshold on P(malignant)", ylabel="Score", ylim=(0.85, 1.005))
    ax.legend(loc="lower center")
    return fig


def plot_repeated_runs(ours: pd.Series, article: pd.Series) -> Figure:
    """Test accuracy of 30 runs: ours and the article's Table 3."""
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    rng = np.random.default_rng(0)
    for row, (values, color, label) in enumerate((
            (100 * ours, MODEL_COLORS[0], "Our reference ANN"),
            (article, MODEL_COLORS[1], "Article (Table 3)"))):
        ax.scatter(values, row + rng.uniform(-0.13, 0.13, len(values)), s=30, color=color,
                   alpha=0.6, edgecolor="white", linewidth=0.4)
        ax.errorbar(values.mean(), row, xerr=values.std(), fmt="D", color=INK, capsize=4,
                    markersize=6)
        ax.annotate(f"{values.mean():.1f} ± {values.std():.1f}", (values.mean(), row),
                    textcoords="offset points", xytext=(0, 20), ha="center", fontsize=9.5)
    ax.set_yticks([0, 1], ["Our reference ANN", "Article (Table 3)"])
    ax.set(title="Test accuracy over 30 random splits", xlabel="Test accuracy (%)",
           ylim=(-0.5, 1.6))
    ax.grid(axis="y", visible=False)
    return fig


# ---------------------------------------------------------------- explainability
def plot_family_importance(families: pd.DataFrame) -> Figure:
    """Importance by nucleus characteristic, split by statistic."""
    data = families.loc[families.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    left = np.zeros(len(data))
    for stat, color in zip(STATISTICS, MODEL_COLORS):
        ax.barh([c.replace("_", " ") for c in data.index], data[stat], left=left, color=color,
                height=0.66, edgecolor="white", linewidth=1.5, label=STATISTIC_LABELS[stat])
        left += data[stat].to_numpy()
    ax.set(title="Global importance grouped by nucleus characteristic",
           xlabel="Sum of mean |SHAP value| (probability units)")
    ax.legend(title="Statistic", loc="lower right")
    ax.grid(axis="y", visible=False)
    return fig


def plot_shap_dependence(shap_values: np.ndarray, X_raw: pd.DataFrame, y: pd.Series,
                         features: list[str]) -> Figure:
    """SHAP value against the measured value for the leading features."""
    fig, axes = plt.subplots(1, len(features), figsize=(3.6 * len(features), 3.6), sharey=True)
    for ax, feature in zip(axes, features):
        j = FEATURE_NAMES.index(feature)
        for label, name in enumerate(CLASS_NAMES):
            rows = (y == label).to_numpy()
            ax.scatter(X_raw.loc[rows, feature], shap_values[rows, j], s=24, alpha=0.75,
                       color=CLASS_COLORS[name], edgecolor="white", linewidth=0.4,
                       label=f"Actually {name.lower()}")
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set(xlabel=pretty(feature), title=pretty(feature))
    axes[0].set_ylabel("SHAP value (change in P(malignant))")
    axes[0].legend(fontsize=8.5)
    return fig
