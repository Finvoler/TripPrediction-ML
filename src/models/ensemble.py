"""
Ensemble learning: Hard Voting, Soft Voting, and Stacking.
Also measures training time and memory footprint per method.
"""
from __future__ import annotations

import time
import traceback
from typing import Dict, Optional

import numpy as np
import pandas as pd
import psutil
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import (
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import label_binarize
from sklearn.svm import SVC
from xgboost import XGBClassifier

from config import N_SPLITS, RANDOM_STATE
from src.evaluation import classification_metrics, aggregate_classification, get_confusion_matrix


# ── Base learners shared by all ensemble methods ───────────────────────────
def _base_estimators():
    return [
        ("lr",  LogisticRegression(max_iter=200, n_jobs=-1, random_state=RANDOM_STATE)),
        ("rf",  RandomForestClassifier(n_estimators=50, n_jobs=-1, random_state=RANDOM_STATE)),
        ("xgb", XGBClassifier(n_estimators=50, eval_metric="logloss",
                               n_jobs=-1, random_state=RANDOM_STATE, verbosity=0)),
        ("svm", SVC(probability=True, random_state=RANDOM_STATE)),
    ]


def _build_ensembles() -> dict:
    return {
        "Hard Voting": VotingClassifier(estimators=_base_estimators(),
                                        voting="hard", n_jobs=-1),
        "Soft Voting": VotingClassifier(estimators=_base_estimators(),
                                        voting="soft", n_jobs=-1),
        "Stacking":    StackingClassifier(
            estimators=_base_estimators(),
            final_estimator=LogisticRegression(max_iter=200, n_jobs=-1,
                                               random_state=RANDOM_STATE),
            cv=3, n_jobs=-1,
        ),
    }


def run_ensemble(
    X: np.ndarray,
    y: np.ndarray,
    class_names: Optional[np.ndarray] = None,
) -> Dict[str, dict]:
    """
    Evaluate ensemble classifiers via TimeSeriesSplit.

    Returns
    -------
    results : {method_name: {metric: value, 'time': s, 'memory': MB}}
    """
    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    ensembles = _build_ensembles()
    results: Dict[str, dict] = {}
    last_cm: Dict[str, np.ndarray] = {}

    process = psutil.Process()

    for method_name, ensemble in ensembles.items():
        print(f"\n[Ensemble] Training: {method_name}")
        fold_metrics = []
        time_list: list[float] = []
        mem_list: list[float] = []

        for fold, (tr_idx, te_idx) in enumerate(tscv.split(X), 1):
            try:
                X_train, X_test = X[tr_idx], X[te_idx]
                y_train, y_test = y[tr_idx], y[te_idx]

                # LDA feature reduction
                lda = LDA()
                X_tr_fe = lda.fit_transform(X_train, y_train)
                X_te_fe = lda.transform(X_test)

                mem_before = process.memory_info().rss / 1024 ** 2
                t0 = time.time()
                ensemble.fit(X_tr_fe, y_train)
                elapsed = time.time() - t0
                mem_after = process.memory_info().rss / 1024 ** 2

                y_pred = ensemble.predict(X_te_fe)
                y_prob = None
                if method_name != "Hard Voting":
                    try:
                        y_prob = ensemble.predict_proba(X_te_fe)
                    except AttributeError:
                        pass

                m = classification_metrics(y_test, y_pred, y_prob,
                                           classes=class_names)
                fold_metrics.append(m)
                time_list.append(elapsed)
                mem_list.append(max(0.0, mem_after - mem_before))

                print(f"  Fold {fold}/{N_SPLITS} | Acc={m['Accuracy']:.3f} "
                      f"Macro-F1={m['Macro-F1']:.3f}  "
                      f"({elapsed:.1f}s, Δmem={mem_list[-1]:.0f}MB)")

                if fold == N_SPLITS:
                    last_cm[method_name] = get_confusion_matrix(y_test, y_pred)

            except Exception as exc:
                print(f"  [ERROR] Fold {fold} failed: {exc}")
                traceback.print_exc()

        if fold_metrics:
            avg = aggregate_classification(fold_metrics)
            avg["time_s"]   = float(np.mean(time_list))
            avg["memory_MB"] = float(np.mean(mem_list))
            results[method_name] = avg
            print(f"  → AVG: Acc={avg['Accuracy']:.3f}  "
                  f"Macro-F1={avg['Macro-F1']:.3f}  "
                  f"AUC={avg['AUC-ROC']:.3f}  "
                  f"time={avg['time_s']:.1f}s")

    return results, last_cm


def print_ensemble_table(results: Dict[str, dict]) -> None:
    cols = ["Accuracy", "Macro-F1", "Weighted-F1", "AUC-ROC", "time_s", "memory_MB"]
    df = pd.DataFrame(results).T[cols].round(4)
    print("\n" + "=" * 55 + " Ensemble Results " + "=" * 55)
    print(df.to_string())
    print("=" * 130)
