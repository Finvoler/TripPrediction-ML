"""
Data loading and preprocessing utilities.
"""
from __future__ import annotations

import warnings
from functools import reduce
from pathlib import Path
from typing import Literal, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from config import DATA_DIR, YEARS, REGRESSION_TARGET, CLASSIFICATION_TARGET


def load_raw_data(years: list[int] = YEARS) -> dict[int, pd.DataFrame]:
    """Load one Excel file per year and return a dict keyed by year."""
    frames: dict[int, pd.DataFrame] = {}
    for year in years:
        path = DATA_DIR / f"{year}.xlsx"
        if not path.exists():
            warnings.warn(f"[DataLoader] File not found: {path}", stacklevel=2)
            continue
        frames[year] = pd.read_excel(path)
    if not frames:
        raise FileNotFoundError(
            f"No dataset files found in {DATA_DIR}. "
            "Please place 2015.xlsx … 2019.xlsx inside data/raw/."
        )
    return frames


def merge_years(frames: dict[int, pd.DataFrame], target_col: str) -> pd.DataFrame:
    """Merge yearly frames on the common column intersection, drop rows missing target."""
    dfs = [df.dropna(subset=[target_col]) for df in frames.values()]
    common_cols = list(reduce(lambda a, b: set(a) & set(b), [df.columns for df in dfs]))
    df_all = pd.concat([df[common_cols] for df in dfs], ignore_index=True)
    df_all = df_all.dropna(axis=1, how="all")
    return df_all


def build_features(
    df: pd.DataFrame,
    target_col: str,
    task_type: Literal["regression", "classification"] = "regression",
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Extract X (numeric features), y (target), and optional class_names.

    Returns
    -------
    X          : float32 ndarray, shape (n_samples, n_features)
    y          : ndarray
    class_names: class label array for classification, else None
    """
    df = df.copy()

    # Encode target
    class_names = None
    if task_type == "classification":
        le = LabelEncoder()
        y = le.fit_transform(df[target_col])
        class_names = le.classes_
    else:
        y = df[target_col].values.astype(float)

    # Feature matrix – keep numeric only, impute with column means
    X_raw = df.drop(columns=[target_col]).select_dtypes(include=[np.number])
    X_raw = X_raw.replace(" ", np.nan)
    X_raw = X_raw.fillna(X_raw.mean())
    X = X_raw.values.astype(np.float32)

    return X, y, class_names


def load_and_preprocess(
    target_col: str,
    task_type: Literal["regression", "classification"] = "regression",
    scale: bool = True,
    years: list[int] = YEARS,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], list[str]]:
    """
    End-to-end pipeline: load → merge → feature matrix → optional scaling.

    Returns
    -------
    X_out      : (scaled) feature array
    y          : target array
    class_names: class label array or None
    feature_names: list of feature column names
    """
    frames = load_raw_data(years)
    df = merge_years(frames, target_col)

    X, y, class_names = build_features(df, target_col, task_type)
    feature_names = (
        df.drop(columns=[target_col])
        .select_dtypes(include=[np.number])
        .columns.tolist()
    )

    if scale:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

    return X, y, class_names, feature_names
