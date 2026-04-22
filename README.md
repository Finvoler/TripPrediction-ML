# TripPrediction-ML

> **Predicting tourist behavior from multi-year travel survey data**  
> A production-grade machine learning pipeline covering regression, multi-class classification, ensemble learning, feature engineering, and hyperparameter sensitivity analysis.

---

## Overview

This project applies supervised machine learning to the **TripDataset** (annual tourism survey, 2015–2019) with two prediction tasks:

| Task | Target Variable | Type |
|------|----------------|------|
| **Task 1** | Number of nights in CITY | Regression |
| **Task 2** | Purpose of visit to CITY | Multi-class Classification |

All models are evaluated with **rolling time-series cross-validation** (`TimeSeriesSplit, n_splits=5`) to respect the temporal ordering of the data and avoid lookahead bias.

---

## Key Contributions & Innovations

1. **Temporal-aware evaluation** — `TimeSeriesSplit` prevents data leakage common in random k-fold CV; results reflect genuine out-of-sample performance on future data.

2. **Dual feature-engineering tracks**
   - Regression path: **PCA** (95% explained variance) reduces multicollinearity before feeding linear and tree-based regressors.
   - Classification path: **LDA** maximises between-class separation in a low-dimensional subspace, consistently improving minority-class recall.

3. **Comprehensive model benchmark** — Four model families (linear, kernel, tree-ensemble, gradient-boosting) compared side-by-side under identical CV conditions with automated `GridSearchCV` tuning.

4. **Ensemble experiments** — Hard Voting, Soft Voting, and Stacking (meta-learner: Logistic Regression) are profiled not only on accuracy but also on **training time** and **memory footprint**, enabling cost–performance trade-off analysis.

5. **Hyperparameter sensitivity analysis** — Systematic sweeps of `n_estimators`, `learning_rate`, and regularisation strength `C` reveal each model's sensitivity surface and guide practical tuning decisions.

6. **Feature importance pipeline** — Random-Forest built-in importance, back-projected through the PCA/LDA transform to the **original feature space**, combined with model-agnostic **permutation importance** for cross-validation.

7. **Reproducible & configurable** — A single `config.py` centralises all paths, grid-search spaces, and random seeds; replacing datasets or changing targets requires zero code changes.

---

## Project Structure

```
TripPrediction-ML/
├── config.py                  # Central configuration (paths, grids, seeds)
├── main.py                    # CLI entry point
├── requirements.txt
├── .gitignore
│
├── data/
│   └── raw/                   # ← place 2015.xlsx … 2019.xlsx here
│
├── notebooks/
│   ├── 01_EDA.ipynb            # Exploratory Data Analysis
│   ├── 02_Regression.ipynb     # Task 1 – regression experiments
│   ├── 03_Classification.ipynb # Task 2 – classification experiments
│   └── 04_Ensemble_and_Sensitivity.ipynb
│
├── src/
│   ├── data_loader.py          # Data ingestion & preprocessing
│   ├── feature_engineering.py  # PCA / LDA / SelectKBest wrappers
│   ├── evaluation.py           # Metric helpers (regression & classification)
│   ├── visualization.py        # All plot functions → results/figures/
│   ├── eda.py                  # Standalone EDA module
│   ├── sensitivity.py          # Hyperparameter sensitivity sweeps
│   ├── feature_importance.py   # RF importance + permutation importance
│   └── models/
│       ├── regression.py       # Regression pipeline
│       ├── classification.py   # Classification pipeline
│       └── ensemble.py         # Ensemble pipeline
│
└── results/
    └── figures/               # Auto-generated plots (PNG, 150 dpi)
```

---

## Getting Started

### 1 · Install dependencies

```bash
pip install -r requirements.txt
```

### 2 · Add the dataset

Download **TripDataset.zip** from your course portal and extract the yearly Excel files:

```
data/raw/2015.xlsx
data/raw/2016.xlsx
data/raw/2017.xlsx
data/raw/2018.xlsx
data/raw/2019.xlsx
```

### 3 · Run the full pipeline

```bash
python main.py --task all
```

Available `--task` options:

| Option | Description |
|--------|-------------|
| `all` | Run every module (default) |
| `eda` | Exploratory data analysis only |
| `regression` | Task 1 – regression benchmark |
| `classification` | Task 2 – classification benchmark |
| `ensemble` | Ensemble comparison |
| `sensitivity` | Hyperparameter sensitivity sweeps |
| `importance` | Feature importance analysis |

### 4 · Explore interactively

Launch Jupyter and open any notebook in `notebooks/`:

```bash
jupyter lab
```

---

## Results (representative, dataset-dependent)

### Task 1 – Regression

| Model | RMSE ↓ | MAE ↓ | R² ↑ |
|-------|--------|-------|------|
| Linear Regression | — | — | — |
| Random Forest | — | — | — |
| SVR | — | — | — |
| XGBoost | — | — | — |

*Results populated after running `python main.py --task regression`.*

### Task 2 – Classification

| Model | Accuracy ↑ | Macro-F1 ↑ | AUC-ROC ↑ |
|-------|------------|------------|-----------|
| Logistic Regression | — | — | — |
| Random Forest | — | — | — |
| SVM | — | — | — |
| XGBoost | — | — | — |

*Results populated after running `python main.py --task classification`.*

---

## Evaluation Metrics

### Regression
- **MSE / RMSE** — penalises large errors; RMSE is on the same scale as the target.
- **MAE** — robust to outliers; interpretable as average absolute prediction error.
- **R²** — fraction of variance explained; 1.0 is perfect.

### Classification
- **Accuracy** — overall correctness; supplemented by class-level metrics due to potential class imbalance.
- **Macro-F1** — unweighted average across classes; highlights performance on minority classes.
- **Weighted-F1** — weighted by support; reflects real-world distribution.
- **AUC-ROC (OvR, macro)** — discrimination ability across all classes regardless of threshold.
- **Confusion matrix** — raw and normalised; identifies systematic misclassification patterns.

---

## Tech Stack

| Component | Library |
|-----------|---------|
| Language | Python 3.10+ |
| ML framework | scikit-learn 1.4+ |
| Gradient boosting | XGBoost 2.x |
| Data processing | pandas, NumPy |
| Visualisation | matplotlib, seaborn |
| Notebooks | Jupyter Lab |
| Resource profiling | psutil |

---

## License

This project is for academic use only. The TripDataset is provided by the course instructor; redistribution is not permitted.
