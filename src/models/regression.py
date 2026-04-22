"""
Regression task: compare multiple models with TimeSeriesSplit + PCA.
"""
from __future__ import annotations

import time
import traceback
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.svm import SVR
from xgboost import XGBRegressor

from config import N_SPLITS, REGRESSION_GRIDS, RANDOM_STATE
from src.feature_engineering import pca_pipeline
from src.evaluation import regression_metrics, aggregate_regression


def build_regression_models() -> dict:
    base = {
        "Linear Regression": LinearRegression(),
        "Random Forest":     RandomForestRegressor(random_state=RANDOM_STATE),
        "SVR":               SVR(),
        "XGBoost":           XGBRegressor(random_state=RANDOM_STATE, verbosity=0),
    }
    models = {}
    for name, est in base.items():
        grid = REGRESSION_GRIDS.get(name, {})
        if grid:
            models[name] = GridSearchCV(est, grid, cv=3, scoring="neg_mean_squared_error",
                                        n_jobs=-1, refit=True)
        else:
            models[name] = est
    return models


def run_regression(X: np.ndarray, y: np.ndarray) -> Dict[str, dict]:
    """
    Run regression pipeline with TimeSeriesSplit (n_splits=N_SPLITS).

    Returns
    -------
    results : {model_name: averaged metric dict}
    """
    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    models = build_regression_models()
    results: Dict[str, dict] = {}

    for model_name, model in models.items():
        print(f"\n[Regression] Training: {model_name}")
        fold_metrics = []

        for fold, (tr_idx, te_idx) in enumerate(tscv.split(X), 1):
            try:
                X_train, X_test = X[tr_idx], X[te_idx]
                y_train, y_test = y[tr_idx], y[te_idx]

                # PCA feature engineering
                X_tr_fe, X_te_fe, pca = pca_pipeline(X_train, X_test)
                n_comp = X_tr_fe.shape[1]

                t0 = time.time()
                model.fit(X_tr_fe, y_train)
                train_time = time.time() - t0

                y_pred = model.predict(X_te_fe)
                m = regression_metrics(y_test, y_pred)
                fold_metrics.append(m)

                best_params = getattr(model, "best_params_", {})
                print(f"  Fold {fold}/{N_SPLITS} | PCA→{n_comp}d | "
                      f"RMSE={m['RMSE']:.3f}  R²={m['R2']:.3f}  "
                      f"({train_time:.1f}s)"
                      + (f" | best={best_params}" if best_params else ""))
            except Exception as exc:
                print(f"  [ERROR] Fold {fold} failed: {exc}")
                traceback.print_exc()

        if fold_metrics:
            avg = aggregate_regression(fold_metrics)
            results[model_name] = avg
            print(f"  → AVG: RMSE={avg['RMSE']:.3f}  MAE={avg['MAE']:.3f}  R²={avg['R2']:.3f}")

    return results


def print_regression_table(results: Dict[str, dict]) -> None:
    df = pd.DataFrame(results).T.round(4)
    print("\n" + "=" * 55 + " Regression Results " + "=" * 55)
    print(df.to_string())
    print("=" * 130)
