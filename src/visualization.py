"""
All visualization helpers – EDA, model comparison, feature importance,
confusion matrices, learning curves, and hyperparameter sensitivity.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA

from config import FIGURES_DIR

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ── Palette & style ────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
})
PALETTE = sns.color_palette("muted")


def _savefig(fig: plt.Figure, name: str) -> Path:
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [viz] saved → {path}")
    return path


# ── EDA ────────────────────────────────────────────────────────────────────

def plot_target_distribution(y: np.ndarray, title: str = "Target distribution") -> Path:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(y, bins=40, color=PALETTE[0], edgecolor="white", linewidth=0.4)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Value")
    ax.set_ylabel("Count")
    return _savefig(fig, "eda_target_distribution.png")


def plot_class_distribution(y: np.ndarray, class_names: Sequence[str], title: str = "Class distribution") -> Path:
    counts = pd.Series(y).value_counts().sort_index()
    labels = [class_names[i] for i in counts.index]
    fig, ax = plt.subplots(figsize=(max(8, len(counts) * 0.8), 4))
    bars = ax.bar(labels, counts.values, color=PALETTE[: len(counts)])
    ax.bar_label(bars, padding=3, fontsize=9)
    ax.set_title(title, fontsize=13)
    ax.set_ylabel("Count")
    plt.xticks(rotation=30, ha="right")
    return _savefig(fig, "eda_class_distribution.png")


def plot_correlation_heatmap(X: np.ndarray, feature_names: list[str], top_n: int = 30) -> Path:
    df = pd.DataFrame(X[:, :top_n], columns=feature_names[:top_n])
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0,
                linewidths=0.3, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title(f"Feature correlation (top {top_n})", fontsize=13)
    return _savefig(fig, "eda_correlation_heatmap.png")


def plot_missing_values(X_raw: pd.DataFrame) -> Path:
    missing = X_raw.isnull().mean().sort_values(ascending=False)
    missing = missing[missing > 0]
    if missing.empty:
        print("  [viz] No missing values to plot.")
        return Path()
    fig, ax = plt.subplots(figsize=(10, max(4, len(missing) * 0.3)))
    missing.plot.barh(ax=ax, color=PALETTE[1])
    ax.set_xlabel("Missing ratio")
    ax.set_title("Missing values per feature")
    return _savefig(fig, "eda_missing_values.png")


def plot_pca_variance(pca: PCA) -> Path:
    cum = np.cumsum(pca.explained_variance_ratio_)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(1, len(cum) + 1), cum, marker="o", markersize=3, color=PALETTE[0])
    ax.axhline(0.95, color="red", linestyle="--", label="95% threshold")
    ax.set_xlabel("Number of components")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_title("PCA – Cumulative Explained Variance")
    ax.legend()
    return _savefig(fig, "pca_explained_variance.png")


# ── Model comparison ───────────────────────────────────────────────────────

def plot_regression_comparison(results: dict[str, dict]) -> Path:
    """
    results = {"ModelName": {"MSE": .., "RMSE": .., "MAE": .., "R2": ..}, ...}
    """
    df = pd.DataFrame(results).T.reset_index().rename(columns={"index": "Model"})
    metrics = ["RMSE", "MAE", "R2"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, metric in zip(axes, metrics):
        bars = ax.barh(df["Model"], df[metric], color=PALETTE[: len(df)])
        ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
        ax.set_title(metric, fontsize=12)
        ax.set_xlabel(metric)
    fig.suptitle("Regression Model Comparison (5-fold avg)", fontsize=14, y=1.02)
    return _savefig(fig, "regression_model_comparison.png")


def plot_classification_comparison(results: dict[str, dict]) -> Path:
    """
    results = {"ModelName": {"Accuracy": .., "Macro-F1": .., ...}, ...}
    """
    df = pd.DataFrame(results).T.reset_index().rename(columns={"index": "Model"})
    metrics = ["Accuracy", "Macro-F1", "Weighted-F1"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, metric in zip(axes, metrics):
        bars = ax.barh(df["Model"], df[metric], color=PALETTE[: len(df)])
        ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
        ax.set_xlim(0, 1.08)
        ax.set_title(metric, fontsize=12)
    fig.suptitle("Classification Model Comparison (5-fold avg)", fontsize=14, y=1.02)
    return _savefig(fig, "classification_model_comparison.png")


# ── Confusion matrix ───────────────────────────────────────────────────────

def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    model_name: str = "Model",
    normalize: bool = False,
) -> Path:
    if normalize:
        cm_plot = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        fmt = ".2f"
        suffix = "_normalized"
    else:
        cm_plot = cm
        fmt = "d"
        suffix = ""
    fig, ax = plt.subplots(figsize=(max(8, len(class_names)), max(6, len(class_names) - 1)))
    sns.heatmap(cm_plot, annot=True, fmt=fmt, cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{model_name} – Confusion Matrix{' (normalized)' if normalize else ''}")
    plt.xticks(rotation=30, ha="right")
    fname = f"cm_{model_name.replace(' ', '_')}{suffix}.png"
    return _savefig(fig, fname)


# ── Feature importance ─────────────────────────────────────────────────────

def plot_feature_importance(
    importances: np.ndarray,
    feature_names: list[str],
    title: str = "Feature Importance",
    top_n: int = 20,
) -> Path:
    idx = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(9, max(5, top_n * 0.35)))
    ax.barh([feature_names[i] for i in idx], importances[idx], color=PALETTE[2])
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Importance")
    fname = f"feature_importance_{title.replace(' ', '_').lower()}.png"
    return _savefig(fig, fname)


# ── Hyperparameter sensitivity ─────────────────────────────────────────────

def plot_hyperparam_sensitivity(
    param_values: list,
    metric_values: list[float],
    param_name: str,
    model_name: str,
    metric_name: str = "Metric",
) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(param_values, metric_values, marker="o", color=PALETTE[0])
    ax.set_xlabel(param_name)
    ax.set_ylabel(metric_name)
    ax.set_title(f"{model_name}: {metric_name} vs {param_name}")
    fname = f"hyperparam_{model_name.replace(' ', '_')}_{param_name}.png"
    return _savefig(fig, fname)


# ── Ensemble size vs accuracy ──────────────────────────────────────────────

def plot_ensemble_comparison(results: dict[str, dict]) -> Path:
    """Bar chart comparing ensemble methods on Accuracy, F1, AUC-ROC."""
    df = pd.DataFrame(results).T.reset_index().rename(columns={"index": "Method"})
    metrics = [c for c in ["Accuracy", "Macro-F1", "AUC-ROC"] if c in df.columns]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(df))
    width = 0.25
    for i, m in enumerate(metrics):
        ax.bar(x + i * width, df[m], width, label=m, color=PALETTE[i])
    ax.set_xticks(x + width)
    ax.set_xticklabels(df["Method"])
    ax.set_ylim(0, 1.1)
    ax.set_title("Ensemble Methods Comparison")
    ax.legend()
    return _savefig(fig, "ensemble_comparison.png")
