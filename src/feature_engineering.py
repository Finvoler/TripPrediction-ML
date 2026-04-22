"""
Feature engineering pipelines.

Provides:
- pca_pipeline  : PCA reduction (regression)
- lda_pipeline  : LDA reduction (classification)
- select_k_best : univariate feature selection wrapper
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.feature_selection import SelectKBest, f_classif, f_regression

from config import PCA_VARIANCE


def pca_pipeline(
    X_train: np.ndarray,
    X_test: np.ndarray,
    variance: float = PCA_VARIANCE,
) -> Tuple[np.ndarray, np.ndarray, PCA]:
    """Fit PCA on X_train, transform both splits."""
    pca = PCA(n_components=variance, random_state=0)
    X_tr = pca.fit_transform(X_train)
    X_te = pca.transform(X_test)
    return X_tr, X_te, pca


def lda_pipeline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, LDA]:
    """Fit LDA on (X_train, y_train), transform both splits."""
    lda = LDA()
    X_tr = lda.fit_transform(X_train, y_train)
    X_te = lda.transform(X_test)
    return X_tr, X_te, lda


def select_k_best_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    k: int = 20,
) -> Tuple[np.ndarray, np.ndarray, SelectKBest]:
    """ANOVA F-value based univariate selection (regression)."""
    selector = SelectKBest(f_regression, k=k)
    X_tr = selector.fit_transform(X_train, y_train)
    X_te = selector.transform(X_test)
    return X_tr, X_te, selector


def select_k_best_classification(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    k: int = 20,
) -> Tuple[np.ndarray, np.ndarray, SelectKBest]:
    """ANOVA F-value based univariate selection (classification)."""
    selector = SelectKBest(f_classif, k=k)
    X_tr = selector.fit_transform(X_train, y_train)
    X_te = selector.transform(X_test)
    return X_tr, X_te, selector
