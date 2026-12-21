"""Step 3 - the one official evaluation on the 2025 holdout.

Run only after tune.py and ablation.py: the model, its hyperparameters, the
feature set (C v1) and the decision thresholds are all read from files that were
written from 2021-2024 data alone. Nothing here feeds back into any choice.

The main model is refit on P1's `final` training rows (2021-2024, 16,480 rows)
and scored once on 2025 (4,108 rows). Sets A and B are refit the same way
with their own tuned settings, so P5 can run the slice analysis of §7.2 on the
test year; they are supplementary, not a second chance for model selection.

Run from the repository root:  python -m model.main.final_test
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data.load_data import load_daily_data
from EDA import feature_pipeline as fp
from model.main.common import (FEATURE_SETS, OUT, PRED, TAB, fast_ap, load_json, make_model, save_json, scores,
                               BLOCK_DAYS, N_BOOT, SEED)


def test_resamples(dates, block_days=BLOCK_DAYS, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    day = ((dates - dates.min()) / np.timedelta64(1, "D")).astype(int)
    block = day // block_days
    members = [np.flatnonzero(block == b) for b in np.unique(block)]
    return [np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))]) for _ in range(n_boot)]


def fit_final(feature_set="C", table=None):
    """Refit the main model on 2021-2024 and return (model, X_train, X_test, y_train, y_test, names).

    For P5: permutation importance / SHAP / error analysis on the exact final model
    (deterministic, about 2 s), without storing pickles in the repository.
    """
    sel = load_json(OUT / "selected_params.json")["selected"]
    table = fp.load_feature_table(include_test=True) if table is None else table
    X_tr, X_te, y_tr, y_te, names = fp.get_fold_data("final", feature_set, table=table)
    return make_model(sel[feature_set]["params"]).fit(X_tr, y_tr), X_tr, X_te, y_tr, y_te, names


def main():
    sel = load_json(OUT / "selected_params.json")["selected"]
    thresholds = load_json(OUT / "thresholds.json")["thresholds"]
    table = fp.load_feature_table(include_test=True)          # rebuilt in memory, never saved with 2025 rows
    full = load_daily_data(include_test=True).set_index("row_id")
    probs, names_by_set = {}, {}
    for fs in FEATURE_SETS:
        model, X_tr, X_te, y_tr, y_te, names = fit_final(fs, table)
        probs[fs] = model.predict_proba(X_te)[:, 1]
        names_by_set[fs] = names
        print(fs, len(X_tr), len(X_te), names if fs == "B" else len(names), flush=True)
    y = y_te.to_numpy()
    out = pd.DataFrame({"row_id": X_te.index}).join(full[["site_id", "target_date", "prediction_date"]], on="row_id")
    out["target"] = y
    for fs in FEATURE_SETS:
        out[f"prob_set_{fs}"] = probs[fs]
    for name, t in thresholds.items():
        out[f"pred_C_{name}"] = (probs["C"] >= t).astype(int)
    out["abs_error_C"] = np.abs(y - probs["C"])
    out.to_csv(PRED / "test_predictions_2025.csv", index=False, encoding="utf-8-sig")

    rows = [dict(feature_set=fs, threshold_name=n, threshold=t, **scores(y, probs[fs], t))
            for fs in FEATURE_SETS for n, t in thresholds.items()]
    metrics = pd.DataFrame(rows)
    # weekly block bootstrap on the test year
    res = test_resamples(out.target_date.to_numpy())
    boot = {fs: np.array([fast_ap(y[i], probs[fs][i]) for i in res]) for fs in FEATURE_SETS}
    ci = {fs: np.percentile(boot[fs], [2.5, 97.5]) for fs in FEATURE_SETS}
    metrics["ap_ci_low"] = metrics.feature_set.map(lambda f: ci[f][0])
    metrics["ap_ci_high"] = metrics.feature_set.map(lambda f: ci[f][1])
    metrics.to_csv(TAB / "test_metrics_2025.csv", index=False, encoding="utf-8-sig")
    diffs = []
    for a, b in [("C", "A"), ("C", "B"), ("A", "B")]:
        d = boot[a] - boot[b]
        lo, hi = np.percentile(d, [2.5, 97.5])
        diffs.append(dict(comparison=f"{a} - {b}", delta_ap=fast_ap(y, probs[a]) - fast_ap(y, probs[b]),
                          ci_low=lo, ci_high=hi, boot_share_positive=(d > 0).mean()))
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(TAB / "test_ablation_2025.csv", index=False, encoding="utf-8-sig")

    save_json({"set_b_features_final": names_by_set["B"], "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
               "test_positive_rate": float(y.mean())}, OUT / "final_fit_info.json")
    print(metrics.round(4).to_string())
    print(diffs.round(4).to_string())


if __name__ == "__main__":
    main()
