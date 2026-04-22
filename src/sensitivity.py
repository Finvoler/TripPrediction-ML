"""
Hyperparameter sensitivity analysis module.
Sweeps a single hyper-parameter over a range while keeping others fixed,
using TimeSeriesSplit for evaluation.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, r2_score
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier, XGBRegressor

from config import N_SPLITS, PCA_VARIANCE, RANDOM_STATE
from src.visualization import plot_hyperparam_sensitivity


def _cv_score_cls(model, X, y, n_splits=N_SPLITS):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = []
    for tr, te in tscv.split(X):
        lda = LDA()
        X_tr = lda.fit_transform(X[tr], y[tr])
        X_te = lda.transform(X[te])
        model.fit(X_tr, y[tr])
        scores.append(f1_score(y[te], model.predict(X_te), average="macro", zero_division=0))
    return float(np.mean(scores))


def _cv_score_reg(model, X, y, n_splits=N_SPLITS):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = []
    for tr, te in tscv.split(X):
        pca = PCA(n_components=PCA_VARIANCE)
        X_tr = pca.fit_transform(X[tr])
        X_te = pca.transform(X[te])
        model.fit(X_tr, y[tr])
        scores.append(r2_score(y[te], model.predict(X_te)))
    return float(np.mean(scores))


def sensitivity_rf_n_estimators(X: np.ndarray, y: np.ndarray,
                                 task: str = "classification") -> pd.DataFrame:
    values = [10, 30, 50, 100, 200]
    scores = []
    for n in values:
        if task == "classification":
            m = RandomForestClassifier(n_estimators=n, random_state=RANDOM_STATE)
            s = _cv_score_cls(m, X, y)
        else:
            m = RandomForestRegressor(n_estimators=n, random_state=RANDOM_STATE)
            s = _cv_score_reg(m, X, y)
        scores.append(s)
        print(f"  RF n_estimators={n:>4} → score={s:.4f}")
    plot_hyperparam_sensitivity(values, scores, "n_estimators", "Random Forest",
                                "Macro-F1" if task == "classification" else "R²")
    return pd.DataFrame({"n_estimators": values, "score": scores})


def sensitivity_xgb_learning_rate(X: np.ndarray, y: np.ndarray,
                                   task: str = "classification") -> pd.DataFrame:
    values = [0.001, 0.01, 0.05, 0.1, 0.2, 0.3]
    scores = []
    for lr in values:
        if task == "classification":
            m = XGBClassifier(learning_rate=lr, n_estimators=50, verbosity=0,
                              eval_metric="logloss", random_state=RANDOM_STATE)
            s = _cv_score_cls(m, X, y)
        else:
            m = XGBRegressor(learning_rate=lr, n_estimators=50, verbosity=0,
                             random_state=RANDOM_STATE)
            s = _cv_score_reg(m, X, y)
        scores.append(s)
        print(f"  XGB learning_rate={lr} → score={s:.4f}")
    plot_hyperparam_sensitivity(values, scores, "learning_rate", "XGBoost",
                                "Macro-F1" if task == "classification" else "R²")
    return pd.DataFrame({"learning_rate": values, "score": scores})


def sensitivity_lr_C(X: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    values = [1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100]
    scores = []
    for c in values:
        m = LogisticRegression(C=c, max_iter=1000, random_state=RANDOM_STATE)
        s = _cv_score_cls(m, X, y)
        scores.append(s)
        print(f"  LR C={c} → score={s:.4f}")
    import numpy as np
    plot_hyperparam_sensitivity(
        [str(v) for v in values], scores, "C (log scale)", "Logistic Regression", "Macro-F1"
    )
    return pd.DataFrame({"C": values, "score": scores})


def run_sensitivity_analysis(X_cls: np.ndarray, y_cls: np.ndarray,
                              X_reg: np.ndarray, y_reg: np.ndarray) -> None:
    print("\n[Sensitivity] RF n_estimators (classification) …")
    sensitivity_rf_n_estimators(X_cls, y_cls, task="classification")

    print("\n[Sensitivity] XGB learning_rate (classification) …")
    sensitivity_xgb_learning_rate(X_cls, y_cls, task="classification")

    print("\n[Sensitivity] LR C sweep (classification) …")
    sensitivity_lr_C(X_cls, y_cls)

    print("\n[Sensitivity] RF n_estimators (regression) …")
    sensitivity_rf_n_estimators(X_reg, y_reg, task="regression")

    print("\n[Sensitivity] XGB learning_rate (regression) …")
    sensitivity_xgb_learning_rate(X_reg, y_reg, task="regression")
