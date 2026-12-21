"""Step 1 - hyperparameter tuning of the main model by time-ordered CV (2021-2024 only).

The same tuning procedure is applied to every feature set A, B and C:
  * the same 60 random configurations (fixed seed) plus P2's proxy setting,
  * the same three expanding-window folds from P1,
  * the same selection rule: highest mean validation AP over the three folds.
So the only thing that differs between the ablation arms is the feature set.

For Set C we additionally sweep one hyperparameter at a time around the selected
setting, which gives the tuning curves for the report (fig P3_02).

Run from the repository root:  python -m model.main.tune
Outputs: results/main/tables/tuning_trials.csv, tuning_sweeps.csv,
         results/main/selected_params.json, results/main/figures/P3_02_tuning_curves.png
"""
from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd

from model.main.common import (FEATURE_SETS, FOLDS, OUT, SEED, TAB, FIG, fast_ap, fold_data, make_model,
                               save_json, style, BLUE, MUTED, SOFT)

SPACE = {
    "learning_rate": [0.02, 0.03, 0.05, 0.08, 0.12],
    "max_iter": [100, 200, 300, 500, 800],
    "max_leaf_nodes": [7, 15, 31, 63],
    "max_depth": [3, 5, 8, None],
    "min_samples_leaf": [20, 40, 80, 160, 320],
    "l2_regularization": [0.0, 0.1, 1.0, 3.0, 10.0],
    "max_features": [0.5, 0.75, 1.0],
}
N_RANDOM = 60
# P2's untuned proxy model, kept as trial 0 so the tuning gain can be read directly.
PROXY = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, max_depth=None, min_samples_leaf=40,
             l2_regularization=1.0, max_features=1.0)


def configurations():
    grid = list(itertools.product(*SPACE.values()))
    rng = np.random.default_rng(SEED)
    picks = rng.choice(len(grid), size=N_RANDOM, replace=False)
    configs = [PROXY] + [dict(zip(SPACE, grid[i])) for i in picks]
    return configs


def cv_ap(params, feature_set):
    out = []
    for fold in FOLDS:
        X_tr, X_va, y_tr, y_va, _ = fold_data(fold, feature_set)
        p = make_model(params).fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
        out.append(fast_ap(y_va.to_numpy(), p))
    return out


def random_search():
    rows = []
    configs = configurations()
    for fs in FEATURE_SETS:
        for trial, params in enumerate(configs):
            t = time.perf_counter()
            ap = cv_ap(params, fs)
            rows.append(dict(feature_set=fs, trial=trial, **{k: ("None" if v is None else v) for k, v in params.items()},
                             ap_fold1=ap[0], ap_fold2=ap[1], ap_fold3=ap[2], ap_mean=np.mean(ap), ap_std=np.std(ap, ddof=1),
                             seconds=time.perf_counter() - t))
            print(f"{fs} trial {trial:2d}  AP {np.mean(ap):.4f}  ({time.perf_counter() - t:.1f}s)", flush=True)
    return pd.DataFrame(rows)


def as_params(row):
    params = {k: row[k] for k in SPACE}
    params["max_depth"] = None if params["max_depth"] in ("None", None) or pd.isna(params["max_depth"]) else int(params["max_depth"])
    for k in ("max_iter", "max_leaf_nodes", "min_samples_leaf"):
        params[k] = int(params[k])
    for k in ("learning_rate", "l2_regularization", "max_features"):
        params[k] = float(params[k])
    return params


SWEEPS = {
    "max_leaf_nodes": [3, 7, 15, 31, 63, 127],
    "max_depth": [2, 3, 4, 5, 6, 8, None],
    "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2],
    "max_iter": [50, 100, 200, 300, 500, 800, 1200],
    "min_samples_leaf": [10, 20, 40, 80, 160, 320, 640],
    "l2_regularization": [0.0, 0.1, 1.0, 3.0, 10.0, 30.0],
}


def sweeps(best):
    rows = []
    for name, values in SWEEPS.items():
        for v in values:
            params = {**best, name: v}
            ap = cv_ap(params, "C")
            rows.append(dict(parameter=name, value="None" if v is None else v, selected=(v == best[name]),
                             ap_fold1=ap[0], ap_fold2=ap[1], ap_fold3=ap[2], ap_mean=np.mean(ap), ap_std=np.std(ap, ddof=1)))
            print(f"sweep {name}={v}: {np.mean(ap):.4f}", flush=True)
    return pd.DataFrame(rows)


def plot_sweeps(sw):
    import matplotlib.pyplot as plt
    style()
    names = list(SWEEPS)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.4), sharey=True)
    for ax, name in zip(axes.flat, names):
        part = sw[sw.parameter == name].reset_index(drop=True)
        x = np.arange(len(part))
        ax.fill_between(x, part.ap_mean - part.ap_std, part.ap_mean + part.ap_std, color=SOFT, alpha=0.5, lw=0)
        ax.plot(x, part.ap_mean, "-o", color=BLUE, ms=5, mec="white", mew=1.2)
        sel = part.index[part.selected]
        ax.plot(sel, part.ap_mean[sel], "o", ms=10, mfc="none", mec="#f47230", mew=2)
        ax.set_xticks(x, [str(v) for v in part.value])
        ax.set_title(name)
        ax.grid(axis="x", visible=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("CV average precision")
    fig.suptitle("Set C: one hyperparameter varied at a time around the selected setting (orange ring). "
                 "Line = mean of 3 folds, band = ± 1 std.", x=0.01, ha="left", fontsize=8.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(FIG / "P3_02_tuning_curves.png")
    fig.savefig(FIG / "P3_02_tuning_curves.pdf")
    plt.close(fig)


def main():
    start = time.perf_counter()
    trials = random_search()
    trials.to_csv(TAB / "tuning_trials.csv", index=False, encoding="utf-8-sig")
    selected = {}
    for fs in FEATURE_SETS:
        part = trials[trials.feature_set == fs]
        best = part.loc[part.ap_mean.idxmax()]
        selected[fs] = dict(trial=int(best.trial), params=as_params(best), cv_ap_mean=float(best.ap_mean),
                            cv_ap_std=float(best.ap_std), proxy_ap_mean=float(part[part.trial == 0].ap_mean.iloc[0]))
        print(fs, selected[fs])
    save_json({"space": {k: [("None" if v is None else v) for v in vals] for k, vals in SPACE.items()},
               "n_random": N_RANDOM, "seed": SEED, "selection_rule": "max mean validation AP over folds 1-3",
               "fixed": {"early_stopping": False, "random_state": 0}, "selected": selected},
              OUT / "selected_params.json")
    sw = sweeps(selected["C"]["params"])
    sw.to_csv(TAB / "tuning_sweeps.csv", index=False, encoding="utf-8-sig")
    plot_sweeps(sw)
    print(f"done in {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
