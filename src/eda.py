"""
Exploratory Data Analysis module.
Generates summary statistics and EDA plots for both tasks.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import FIGURES_DIR, REGRESSION_TARGET, CLASSIFICATION_TARGET
from src.data_loader import load_raw_data, merge_years

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def _savefig(fig: plt.Figure, name: str) -> Path:
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [EDA] saved → {path}")
    return path


def eda_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a descriptive statistics table for numeric columns."""
    num_df = df.select_dtypes(include=[np.number])
    summary = num_df.describe().T
    summary["missing_%"] = df.isnull().mean() * 100
    return summary.round(3)


def plot_yearly_sample_counts(frames: dict) -> Path:
    counts = {yr: len(df) for yr, df in frames.items()}
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(list(counts.keys()), list(counts.values()),
           color=sns.color_palette("muted")[0], edgecolor="white")
    ax.set_xlabel("Year")
    ax.set_ylabel("Sample count")
    ax.set_title("Number of records per year (2015–2019)")
    for x, v in counts.items():
        ax.text(x, v + 50, str(v), ha="center", fontsize=9)
    return _savefig(fig, "eda_yearly_counts.png")


def plot_numeric_distributions(df: pd.DataFrame, max_cols: int = 12) -> Path:
    num_cols = df.select_dtypes(include=[np.number]).columns[:max_cols]
    ncols = 4
    nrows = int(np.ceil(len(num_cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, nrows * 3))
    axes = axes.flatten()
    for i, col in enumerate(num_cols):
        axes[i].hist(df[col].dropna(), bins=30, color=sns.color_palette("muted")[2],
                     edgecolor="white", linewidth=0.3)
        axes[i].set_title(col[:28], fontsize=8)
        axes[i].tick_params(labelsize=7)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle("Numeric feature distributions", fontsize=13)
    fig.tight_layout()
    return _savefig(fig, "eda_feature_distributions.png")


def plot_regression_target_vs_features(df: pd.DataFrame, target: str, top_n: int = 6) -> Path:
    num_cols = df.select_dtypes(include=[np.number]).columns.drop(target, errors="ignore")
    corrs = df[num_cols].corrwith(df[target]).abs().nlargest(top_n)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for i, col in enumerate(corrs.index):
        axes[i].scatter(df[col], df[target], alpha=0.3, s=5,
                        color=sns.color_palette("muted")[i % 6])
        axes[i].set_xlabel(col[:25], fontsize=8)
        axes[i].set_ylabel(target[:25], fontsize=8)
        axes[i].set_title(f"r={corrs[col]:.2f}", fontsize=9)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle(f"Top-{top_n} features correlated with '{target}'", fontsize=12)
    fig.tight_layout()
    return _savefig(fig, "eda_target_vs_features.png")


def run_eda() -> None:
    """Run full EDA and save all figures."""
    print("\n[EDA] Loading data …")
    frames = load_raw_data()

    # Yearly counts
    plot_yearly_sample_counts(frames)

    # Regression target EDA
    df_reg = merge_years(frames, REGRESSION_TARGET)
    print(f"[EDA] Regression dataset: {df_reg.shape}")
    print(eda_summary(df_reg).head(10).to_string())
    plot_numeric_distributions(df_reg)
    plot_regression_target_vs_features(df_reg, REGRESSION_TARGET)

    # Classification target distribution
    df_cls = merge_years(frames, CLASSIFICATION_TARGET)
    print(f"[EDA] Classification dataset: {df_cls.shape}")
    counts = df_cls[CLASSIFICATION_TARGET].value_counts()
    fig, ax = plt.subplots(figsize=(max(8, len(counts) * 0.8), 4))
    bars = ax.bar(counts.index.astype(str), counts.values,
                  color=sns.color_palette("muted")[: len(counts)])
    ax.bar_label(bars, padding=3, fontsize=9)
    ax.set_xlabel(CLASSIFICATION_TARGET)
    ax.set_ylabel("Count")
    ax.set_title("Class distribution – Purpose of Visit")
    plt.xticks(rotation=30, ha="right")
    _savefig(fig, "eda_class_distribution.png")

    print("[EDA] All plots saved to", FIGURES_DIR)


if __name__ == "__main__":
    run_eda()
