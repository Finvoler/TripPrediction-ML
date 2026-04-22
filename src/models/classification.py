"""
Classification task: compare multiple models with TimeSeriesSplit + LDA.
"""
from __future__ import annotations

import time
import traceback
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.svm import SVC
from xgboost import XGBClassifier

from config import N_SPLITS, CLASSIFICATION_GRIDS, RANDOM_STATE
from src.feature_engineering import lda_pipeline
from src.evaluation import classification_metrics, aggregate_classification, get_confusion_matrix


def build_classification_models() -> dict:
    base = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest":       RandomForestClassifier(random_state=RANDOM_STATE),
        "SVM":                 SVC(probability=True, random_state=RANDOM_STATE),
        "XGBoost":             XGBClassifier(random_state=RANDOM_STATE, verbosity=0,
                                             eval_metric="logloss"),
    }
    models = {}
    for name, est in base.items():
        grid = CLASSIFICATION_GRIDS.get(name, {})
        if grid:
            models[name] = GridSearchCV(est, grid, cv=3, scoring="accuracy",
                                        n_jobs=-1, refit=True)
        else:
            models[name] = est
    return models


def run_classification(
    X: np.ndarray,
    y: np.ndarray,
    class_names: Optional[np.ndarray] = None,
) -> Dict[str, dict]:
    """
    Run classification pipeline with TimeSeriesSplit (n_splits=N_SPLITS).

    Returns
    -------
    results : {model_name: averaged metric dict}
    """
    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    models = build_classification_models()
    results: Dict[str, dict] = {}
    last_cm: dict[str, np.ndarray] = {}

    for model_name, model in models.items():
        print(f"\n[Classification] Training: {model_name}")
        fold_metrics = []

        for fold, (tr_idx, te_idx) in enumerate(tscv.split(X), 1):
            try:
                X_train, X_test = X[tr_idx], X[te_idx]
                y_train, y_test = y[tr_idx], y[te_idx]

                # LDA feature engineering
                X_tr_fe, X_te_fe, _ = lda_pipeline(X_train, y_train, X_test)

                t0 = time.time()
                model.fit(X_tr_fe, y_train)
                train_time = time.time() - t0

                y_pred = model.predict(X_te_fe)
                y_prob = None
                if hasattr(model, "predict_proba"):
                    try:
                        y_prob = model.predict_proba(X_te_fe)
                    except Exception:
                        pass
                elif hasattr(model, "best_estimator_") and hasattr(model.best_estimator_, "predict_proba"):
                    try:
                        y_prob = model.predict_proba(X_te_fe)
                    except Exception:
                        pass

                m = classification_metrics(y_test, y_pred, y_prob,
                                           classes=class_names)
                fold_metrics.append(m)

                best_params = getattr(model, "best_params_", {})
                print(f"  Fold {fold}/{N_SPLITS} | "
                      f"Acc={m['Accuracy']:.3f}  Macro-F1={m['Macro-F1']:.3f}  "
                      f"({train_time:.1f}s)"
                      + (f" | best={best_params}" if best_params else ""))

                # Keep last-fold confusion matrix for plotting
                if fold == N_SPLITS:
                    last_cm[model_name] = get_confusion_matrix(y_test, y_pred)

            except Exception as exc:
                print(f"  [ERROR] Fold {fold} failed: {exc}")
                traceback.print_exc()

        if fold_metrics:
            avg = aggregate_classification(fold_metrics)
            results[model_name] = avg
            print(f"  → AVG: Acc={avg['Accuracy']:.3f}  "
                  f"Macro-F1={avg['Macro-F1']:.3f}  "
                  f"Weighted-F1={avg['Weighted-F1']:.3f}")

    return results, last_cm


def print_classification_table(results: Dict[str, dict]) -> None:
    df = pd.DataFrame(results).T.round(4)
    print("\n" + "=" * 55 + " Classification Results " + "=" * 55)
    print(df.to_string())
    print("=" * 130)
