"""
TripPrediction-ML – Main entry point.

Usage:
    python main.py [--task all|regression|classification|ensemble|eda|sensitivity|importance]

Defaults to --task all.
"""
from __future__ import annotations

import argparse
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np

from config import REGRESSION_TARGET, CLASSIFICATION_TARGET, FIGURES_DIR
from src.data_loader import load_and_preprocess
from src.models.regression import run_regression, print_regression_table
from src.models.classification import run_classification, print_classification_table
from src.models.ensemble import run_ensemble, print_ensemble_table
from src.visualization import (
    plot_regression_comparison,
    plot_classification_comparison,
    plot_confusion_matrix,
    plot_ensemble_comparison,
    plot_target_distribution,
    plot_class_distribution,
    plot_correlation_heatmap,
)
from src.eda import run_eda
from src.sensitivity import run_sensitivity_analysis
from src.feature_importance import run_feature_importance

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def task_eda():
    run_eda()


def task_regression():
    print("\n" + "=" * 60)
    print("  TASK 1 – Regression: predict 'Number of nights in CITY'")
    print("=" * 60)
    X, y, _, feat_names = load_and_preprocess(REGRESSION_TARGET, task_type="regression")
    plot_target_distribution(y, "Regression target – nights in city")
    plot_correlation_heatmap(X, feat_names)
    results = run_regression(X, y)
    print_regression_table(results)
    plot_regression_comparison(results)
    return X, y, feat_names, results


def task_classification():
    print("\n" + "=" * 60)
    print("  TASK 2 – Classification: predict 'Purpose of visit'")
    print("=" * 60)
    X, y, class_names, feat_names = load_and_preprocess(
        CLASSIFICATION_TARGET, task_type="classification"
    )
    plot_class_distribution(y, class_names)
    results, last_cm = run_classification(X, y, class_names)
    print_classification_table(results)
    plot_classification_comparison(results)
    # Plot confusion matrices for each model
    for model_name, cm in last_cm.items():
        plot_confusion_matrix(cm, class_names, model_name=model_name)
        plot_confusion_matrix(cm, class_names, model_name=model_name, normalize=True)
    return X, y, class_names, feat_names, results


def task_ensemble(X_cls, y_cls, class_names):
    print("\n" + "=" * 60)
    print("  ENSEMBLE – Hard Voting, Soft Voting, Stacking")
    print("=" * 60)
    results, last_cm = run_ensemble(X_cls, y_cls, class_names)
    print_ensemble_table(results)
    plot_ensemble_comparison(results)
    for method_name, cm in last_cm.items():
        plot_confusion_matrix(cm, class_names, model_name=method_name)
    return results


def task_sensitivity(X_cls, y_cls, X_reg, y_reg):
    print("\n" + "=" * 60)
    print("  SENSITIVITY – Hyper-parameter sweep")
    print("=" * 60)
    run_sensitivity_analysis(X_cls, y_cls, X_reg, y_reg)


def task_importance(X_cls, y_cls, X_reg, y_reg, feat_names):
    print("\n" + "=" * 60)
    print("  FEATURE IMPORTANCE – RF + Permutation")
    print("=" * 60)
    run_feature_importance(X_cls, y_cls, X_reg, y_reg, feat_names)


def main():
    parser = argparse.ArgumentParser(description="TripPrediction-ML pipeline")
    parser.add_argument(
        "--task",
        default="all",
        choices=["all", "eda", "regression", "classification", "ensemble",
                 "sensitivity", "importance"],
        help="Which sub-task to run (default: all)",
    )
    args = parser.parse_args()

    if args.task == "eda":
        task_eda()
        return

    # Load data for both tasks (shared)
    X_reg, y_reg, _, feat_names = load_and_preprocess(REGRESSION_TARGET, "regression")
    X_cls, y_cls, class_names, _ = load_and_preprocess(CLASSIFICATION_TARGET, "classification")

    if args.task in ("all", "regression"):
        task_regression()

    if args.task in ("all", "classification"):
        task_classification()

    if args.task in ("all", "ensemble"):
        task_ensemble(X_cls, y_cls, class_names)

    if args.task in ("all", "sensitivity"):
        task_sensitivity(X_cls, y_cls, X_reg, y_reg)

    if args.task in ("all", "importance"):
        task_importance(X_cls, y_cls, X_reg, y_reg, feat_names)

    print("\n[Done] All results saved to", FIGURES_DIR)


if __name__ == "__main__":
    main()
