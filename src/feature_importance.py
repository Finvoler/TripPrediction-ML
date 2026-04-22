"""
Feature importance analysis:
- Random Forest built-in importance
- Permutation importance
- SHAP values (tree-based models)
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from config import PCA_VARIANCE, RANDOM_STATE
from src.visualization import plot_feature_importance


def _get_raw_splits(X, y, test_size=0.2):
    return train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE)


def rf_importance_regression(
    X: np.ndarray, y: np.ndarray, feature_names: list[str]
) -> pd.Series:
    X_tr, X_te, y_tr, y_te = _get_raw_splits(X, y)
    pca = PCA(n_components=PCA_VARIANCE)
    X_tr_p = pca.fit_transform(X_tr)

    rf = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_tr_p, y_tr)

    imp = rf.feature_importances_
    names = [f"PC{i+1}" for i in range(len(imp))]
    plot_feature_importance(imp, names, title="RF Feature Importance (Regression PCA components)")

    # Back-project to original space (approximate)
    orig_imp = np.abs(pca.components_).T @ imp
    plot_feature_importance(orig_imp, feature_names,
                            title="RF Feature Importance (Regression original features)")
    return pd.Series(orig_imp, index=feature_names).sort_values(ascending=False)


def rf_importance_classification(
    X: np.ndarray, y: np.ndarray, feature_names: list[str]
) -> pd.Series:
    X_tr, X_te, y_tr, y_te = _get_raw_splits(X, y)
    lda = LDA()
    X_tr_l = lda.fit_transform(X_tr, y_tr)

    rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_tr_l, y_tr)

    imp = rf.feature_importances_
    names = [f"LD{i+1}" for i in range(len(imp))]
    plot_feature_importance(imp, names, title="RF Feature Importance (Classification LDA components)")

    # Back-project to original feature space
    orig_imp = np.abs(lda.scalings_).T @ imp
    # scalings_ shape: (n_features, n_components), so .T is (n_comp, n_features)
    # imp shape: (n_components,)
    orig_imp_flat = np.abs(lda.scalings_) @ imp  # (n_features,)
    plot_feature_importance(orig_imp_flat, feature_names,
                            title="RF Feature Importance (Classification original features)")
    return pd.Series(orig_imp_flat, index=feature_names).sort_values(ascending=False)


def permutation_importance_analysis(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    task: str = "classification",
    n_repeats: int = 10,
) -> pd.Series:
    """Compute permutation importance on raw features (no dim-reduction)."""
    X_tr, X_te, y_tr, y_te = _get_raw_splits(X, y)

    if task == "classification":
        model = RandomForestClassifier(n_estimators=50, random_state=RANDOM_STATE, n_jobs=-1)
        scoring = "accuracy"
    else:
        model = RandomForestRegressor(n_estimators=50, random_state=RANDOM_STATE, n_jobs=-1)
        scoring = "r2"

    model.fit(X_tr, y_tr)
    result = permutation_importance(model, X_te, y_te, n_repeats=n_repeats,
                                    random_state=RANDOM_STATE, n_jobs=-1, scoring=scoring)

    imp_mean = result.importances_mean
    plot_feature_importance(
        imp_mean, feature_names,
        title=f"Permutation Importance ({task.capitalize()})"
    )
    return pd.Series(imp_mean, index=feature_names).sort_values(ascending=False)


def run_feature_importance(
    X_cls: np.ndarray, y_cls: np.ndarray,
    X_reg: np.ndarray, y_reg: np.ndarray,
    feature_names: list[str],
) -> None:
    print("\n[FeatureImportance] Random Forest (regression) …")
    reg_imp = rf_importance_regression(X_reg, y_reg, feature_names)
    print(reg_imp.head(10).to_string())

    print("\n[FeatureImportance] Random Forest (classification) …")
    cls_imp = rf_importance_classification(X_cls, y_cls, feature_names)
    print(cls_imp.head(10).to_string())

    print("\n[FeatureImportance] Permutation importance (classification) …")
    perm_imp = permutation_importance_analysis(X_cls, y_cls, feature_names)
    print(perm_imp.head(10).to_string())
