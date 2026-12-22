"""§8.1 - effect and uncertainty of every feature in the final model (Set C v1, 30 features).

1. Permutation importance: drop in average precision (AP) when a feature is shuffled across rows,
   mean of 20 shuffles, with a weekly block-bootstrap 95% CI. Done on the 2025 test year with the
   final model (primary) and on the three CV validation years with the fold models (replication).
2. The same for whole groups, shuffled together. PM2.5 features are strongly correlated, so a single
   shuffled column is covered by its neighbours and looks unimportant; the group result is not.
3. Direction in target units: change of the mean predicted probability (percentage points) when a
   feature is moved from its 10th to its 90th training percentile, all else fixed. Rain is zero on most
   days, so rain features go from the 10th to the 99th percentile. The interval only covers resampling of
   test rows for the fitted model; it is not the uncertainty of refitting.
4. VIF on complete training rows and the most correlated partner of each feature. upwind_local_pm25_diff
   = wind_aware_upwind_pm25 - pm25 exactly, so it is left out of the VIF (its VIF is infinite).

Run from the repository root:  python -m analysis.feature_effects
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from analysis.common import (BLUE, FOLDS, MUTED, SEED, SOFT, block_weights, boot_ap, ci, fast_ap, fold_data, fp,
                             make_model, save, savefig, selected_params, style)

N_REPEATS = 20
G = fp.FEATURE_GROUPS | fp.CANDIDATE_GROUPS
RAW_WEATHER = ["wind_speed", "wind_direction", "temperature", "rh", "rainfall"]
GROUPS = {
    "All PM2.5 level (pm25 + G1)": ["pm25", *G["G1"]],
    "G1 PM2.5 history": G["G1"],
    "G3 weather history": G["G3"],
    "G5s station coordinates": G["G5s"],
    "G5w wind-conditioned neighbours": G["G5w"],
    "Raw weather at 16:00": RAW_WEATHER,
    "All weather (raw + G3)": RAW_WEATHER + G["G3"],
    "Raw co-pollutants": ["pm10", "o3", "no2", "so2", "co"],
    "Calendar": ["month", "weekday"],
}
HYPOTHESIS = {f: fp.GROUP_HYPOTHESIS[g] for g in fp.SET_C_GROUPS for f in G[g]}     # raw columns carry no hypothesis
RAIN = {"rainfall", "rainfall_sum_24h"}                 # >= 90% zeros: use the 99th percentile as 'high'
NON_MONOTONE = {"month", "weekday", "wind_direction"}      # cyclic or categorical: a low-to-high shift has no meaning


def permutation_unit(model, X, y, w, base, boot_base, columns, seed):
    """AP drop for one feature or group. Returns (mean drop over shuffles, bootstrap drops)."""
    rng = np.random.default_rng(seed)
    pos = [X.columns.get_loc(c) for c in columns]
    drops, boots = [], []
    for _ in range(N_REPEATS):
        values = X.to_numpy(float, copy=True)
        values[:, pos] = values[rng.permutation(len(X))][:, pos]    # the whole group moves together
        p = model.predict_proba(pd.DataFrame(values, columns=X.columns, index=X.index))[:, 1]
        drops.append(base - fast_ap(y, p))
        boots.append(boot_base - boot_ap(y, p, w))
    return np.mean(drops), np.mean(boots, axis=0)


def shifted(X, changes):
    """Copy of X with columns set to fixed values where they were observed (missing stays missing)."""
    Z = X.copy()
    for c, v in changes.items():
        Z[c] = Z[c].astype(float).where(Z[c].isna(), v)
    if {"wind_aware_upwind_pm25", "pm25"} & set(changes):            # keep the identity diff = upwind - local
        Z["upwind_local_pm25_diff"] = Z["wind_aware_upwind_pm25"] - Z["pm25"]
    return Z


def direction(model, X_train, X, w, columns):
    q = X_train[columns].quantile([0.1, 0.9])
    for c in set(columns) & RAIN:
        q.loc[0.9, c] = X_train[c].quantile(0.99)
    lo, hi = q.iloc[0].to_dict(), q.iloc[1].to_dict()
    d = 100 * (model.predict_proba(shifted(X, hi))[:, 1] - model.predict_proba(shifted(X, lo))[:, 1])
    a, b = ci(w @ d / w.sum(axis=1))
    return dict(low=lo[columns[0]], high=hi[columns[0]], delta_prob_pp=d.mean(), delta_pp_ci_low=a, delta_pp_ci_high=b)


def collinearity(X_train):
    Z = X_train.dropna()                                             # complete rows: no imputation artefacts
    C = Z.corr()
    A = C.abs().where(~np.eye(len(C), dtype=bool))
    V = Z.drop(columns="upwind_local_pm25_diff")                     # exact linear identity, VIF would be infinite
    vif = pd.Series(np.diag(np.linalg.inv(V.corr().to_numpy())), V.columns).reindex(C.index, fill_value=np.inf)
    return pd.DataFrame({"vif": vif, "closest_feature": A.idxmax(),
                         "corr_with_closest": [C.loc[c, A[c].idxmax()] for c in C]}, index=C.index)


def main():
    from model.main.final_test import fit_final
    model, X_tr, X_te, _, y_te, names = fit_final("C")
    dates = pd.to_datetime(pd.Series(X_te.index).str.extract(r"(\d{4}-?\d{2}-?\d{2})")[0]).to_numpy()
    data = {"test": (model, X_te, y_te.to_numpy(), block_weights(dates))}
    rng = np.random.default_rng(SEED)
    for f in FOLDS:
        a, b, c, d, _ = fold_data(f, "C")
        day = pd.to_datetime(pd.Series(b.index).str.extract(r"(\d{4}-?\d{2}-?\d{2})")[0]).to_numpy()
        data[f] = (make_model(selected_params("C")).fit(a, c), b, d.to_numpy(), block_weights(day, rng))
    base = {k: (fast_ap(y, m.predict_proba(X)[:, 1])) for k, (m, X, y, w) in data.items()}
    boot_base = {k: boot_ap(y, m.predict_proba(X)[:, 1], w) for k, (m, X, y, w) in data.items()}
    print("AP", {k: round(v, 4) for k, v in base.items()}, flush=True)

    units = {**{n: [n] for n in names}, **GROUPS}
    jobs = [(k, u) for k in data for u in units]
    res = Parallel(n_jobs=max(1, min(6, (os.cpu_count() or 2) - 2)), backend="loky")(
        delayed(permutation_unit)(*data[k], base[k], boot_base[k], units[u], SEED + 97 * i)
        for i, (k, u) in enumerate(jobs))
    res = dict(zip(jobs, res))

    vif, rows = collinearity(X_tr), []
    group_of = {c: g for g in fp.SET_C_GROUPS for c in G[g]}
    for u, cols in units.items():
        single = u in names
        lo, hi = ci(res[("test", u)][1])
        cv = np.array([res[(f, u)][0] for f in FOLDS])
        clo, chi = ci(np.mean([res[(f, u)][1] for f in FOLDS], axis=0))
        row = dict(kind="feature" if single else "group", name=u, group=group_of.get(u, "raw") if single else "",
                   hypothesis=HYPOTHESIS.get(u, "") if single else "", n_features=len(cols),
                   test_ap_drop=res[("test", u)][0], test_ci_low=lo, test_ci_high=hi,
                   cv_ap_drop=cv.mean(), cv_ci_low=clo, cv_ci_high=chi, cv_folds_positive=int((cv > 0).sum()))
        if not (set(cols) & NON_MONOTONE) and u != "upwind_local_pm25_diff":
            m, X, y, w = data["test"]
            row.update(direction(m, X_tr, X, w, cols))
        if single:
            row.update(vif.loc[u].to_dict())
        rows.append(row)
    out = pd.DataFrame(rows)
    out["test_ci_excludes_0"] = (out.test_ci_low > 0) | (out.test_ci_high < 0)
    out["cv_ci_excludes_0"] = (out.cv_ci_low > 0) | (out.cv_ci_high < 0)
    out = out.sort_values(["kind", "test_ap_drop"], ascending=[True, False])
    save(out[out.kind == "feature"].drop(columns="kind"), "feature_importance.csv")
    save(out[out.kind == "group"].drop(columns=["kind", "group", "hypothesis", "vif", "closest_feature",
                                               "corr_with_closest"]), "group_importance.csv")
    plot(out)
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_rows", 60):
        print(out.drop(columns=["group", "n_features"]).round(4).to_string(index=False))


def forest(ax, part, title):
    pos = np.arange(len(part))
    ax.axvline(0, color=MUTED, lw=1, ls=(0, (6, 4)))
    ax.hlines(pos, part.test_ci_low, part.test_ci_high, color=SOFT, lw=3)
    colors = [BLUE if s else MUTED for s in part.test_ci_excludes_0]
    ax.scatter(part.cv_ap_drop, pos, marker="D", s=20, facecolor="white", edgecolor=MUTED, lw=1.1, zorder=3)
    ax.scatter(part.test_ap_drop, pos, s=42, color=colors, edgecolor="white", lw=1, zorder=4)
    ax.set_yticks(pos, part.name)
    ax.set_ylim(len(part) - 0.4, -0.6)
    ax.grid(axis="y", visible=False)
    ax.set(title=title, xlabel="AP lost when shuffled")


def plot(out):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    style()
    f, g = (out[out.kind == k].rename(columns={"name": "label"}).assign(name=lambda d: d.label) for k in ("feature", "group"))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.4), gridspec_kw={"width_ratios": [1.1, 1]})
    forest(axes[0], f, "(a) Single features (30)")
    forest(axes[1], g, "(b) Groups shuffled together")
    handles = [Line2D([], [], marker="o", ls="", color=BLUE, ms=7, label="2025 test, 95% CI excludes 0"),
               Line2D([], [], marker="o", ls="", color=MUTED, ms=7, label="2025 test, 95% CI includes 0"),
               Line2D([], [], marker="D", ls="", mfc="white", mec=MUTED, ms=5, label="CV mean (2022-2024)"),
               Line2D([], [], color=SOFT, lw=3, label="95% CI (weekly block bootstrap)")]
    fig.tight_layout()
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=8)
    savefig(fig, "P5_01_feature_importance")


if __name__ == "__main__":
    main()
