"""Supporting check for the model choice (§5.2): candidate families on Set C, same CV folds.

This is not the baseline comparison (that is P4's §7.1, which uses Set A for the
strong baseline). It only documents why a gradient-boosted tree with native
missing-value support was chosen over a linear model and a random forest, and
what the native NaN handling buys compared with median imputation.

Run from the repository root:  python -m model.main.model_family
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model.main.common import FOLDS, OUT, TAB, fold_data, load_json, make_model, scores


def candidates():
    best = load_json(OUT / "selected_params.json")["selected"]["C"]["params"]
    return {
        "Logistic regression (median impute + scale, C=1)": lambda: make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)),
        "Random forest (500 trees, min_samples_leaf=20)": lambda: RandomForestClassifier(
            n_estimators=500, min_samples_leaf=20, max_features="sqrt", n_jobs=-1, random_state=0),
        "HGB, P2 proxy setting (untuned)": lambda: HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0,
            early_stopping=False, random_state=0),
        "HGB tuned, median imputation instead of native NaN": lambda: make_pipeline(
            SimpleImputer(strategy="median"), make_model(best)),
        "HGB tuned (main model)": lambda: make_model(best),
    }


def main():
    rows = []
    for name, factory in candidates().items():
        for fold in FOLDS:
            X_tr, X_va, y_tr, y_va, _ = fold_data(fold, "C")
            t = time.perf_counter()
            p = factory().fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
            rows.append(dict(model=name, fold=fold, fit_seconds=time.perf_counter() - t, **scores(y_va, p, 0.5)))
        print(name, flush=True)
    folds = pd.DataFrame(rows)
    summary = folds.groupby("model", sort=False).agg(
        ap_mean=("ap", "mean"), ap_std=("ap", "std"), roc_auc_mean=("roc_auc", "mean"),
        brier_mean=("brier", "mean"), fit_seconds=("fit_seconds", "mean")).reset_index()
    folds.to_csv(TAB / "model_family_folds.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(TAB / "model_family_summary.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string())


if __name__ == "__main__":
    main()
