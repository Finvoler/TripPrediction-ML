"""
Global configuration for TripPrediction-ML.
Adjust paths, model hyper-parameters, and evaluation settings here.
"""
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT_DIR   = Path(__file__).resolve().parent
DATA_DIR   = ROOT_DIR / "data" / "raw"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# ── Data ───────────────────────────────────────────────────────────────────
YEARS = list(range(2015, 2020))
REGRESSION_TARGET  = "Number of nights in CITY"
CLASSIFICATION_TARGET = "Purpose of visit to CITY"

# ── Cross-validation ───────────────────────────────────────────────────────
N_SPLITS = 5          # TimeSeriesSplit folds

# ── PCA (regression feature engineering) ──────────────────────────────────
PCA_VARIANCE = 0.95   # explained-variance threshold

# ── Grid-search param grids ───────────────────────────────────────────────
REGRESSION_GRIDS = {
    "Linear Regression": {},
    "Random Forest": {
        "n_estimators": [40, 80],
        "max_depth": [None, 5, 10],
    },
    "SVR": {
        "C": [0.1, 1, 5],
        "kernel": ["rbf"],
    },
    "XGBoost": {
        "n_estimators": [50, 100],
        "learning_rate": [0.01, 0.05, 0.1],
        "max_depth": [3, 6],
    },
}

CLASSIFICATION_GRIDS = {
    "Logistic Regression": {"C": [0.01, 0.1, 1, 10]},
    "Random Forest": {"n_estimators": [50, 100], "max_depth": [10, 20, None]},
    "SVM": {"C": [0.1, 1, 10], "kernel": ["rbf"], "gamma": ["scale"]},
    "XGBoost": {
        "n_estimators": [50],
        "learning_rate": [0.01, 0.1, 0.3],
        "max_depth": [4, 6],
        "subsample": [0.8, 1.0],
    },
}

# ── Random seed ────────────────────────────────────────────────────────────
RANDOM_STATE = 42
