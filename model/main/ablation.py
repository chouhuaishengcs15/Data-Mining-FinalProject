"""Step 2 - feature ablation A / B / C with the tuned main model (CV, 2021-2024 only).

Fixed across arms: the model family (HistGradientBoosting), the folds (P1's three
expanding windows), the tuning procedure (tune.py, same 61 configurations), the
metrics and the bootstrap replicates. Only the feature set changes.

Two views are reported:
  * "tuned per set"  - each set gets its own best configuration from the same search (primary),
  * "fixed params"   - every set uses Set C's configuration (sensitivity check),
plus the optional leave-one-group-out from Set C.

Also writes the out-of-fold (OOF) predictions of every arm, and the decision
thresholds derived from Set C's OOF predictions (never from 2025).

Run from the repository root:  python -m model.main.ablation
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from EDA import feature_pipeline as fp
from model.main.common import (FEATURE_SETS, FOLDS, OUT, PRED, SET_LABEL, TAB, FIG, boot_ap, daily, fold_data,
                               load_json, make_model, make_resamples, save_json, scores, style, threshold_for_recall,
                               threshold_max_f1, BLUE, MUTED, SOFT, ORANGE)


def run_arm(feature_set, params, arm):
    """Fit on each fold's training rows, predict its validation rows."""
    rows, preds, ys, oof = [], {}, {}, []
    for fold in FOLDS:
        X_tr, X_va, y_tr, y_va, names = fold_data(fold, feature_set)
        p = make_model(params).fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
        preds[fold], ys[fold] = p, y_va.to_numpy()
        rows.append(dict(arm=arm, feature_set=feature_set, fold=fold, n_features=len(names),
                         features=", ".join(names), **scores(ys[fold], p, 0.5)))
        oof.append(pd.DataFrame({"row_id": X_va.index, "fold": fold, "target": ys[fold], "prob": p}))
    return pd.DataFrame(rows), preds, ys, pd.concat(oof, ignore_index=True)


def summarize(folds, boot, ys):
    out = []
    for (arm, fs), part in folds.groupby(["arm", "feature_set"], sort=False):
        row = dict(arm=arm, feature_set=fs, label=SET_LABEL.get(fs, fs), n_features=int(part.n_features.iloc[0]))
        for m in ("ap", "roc_auc", "brier", "f1", "precision", "recall"):
            row[f"{m}_mean"], row[f"{m}_std"] = part[m].mean(), part[m].std(ddof=1)
        for f in FOLDS:
            row[f"ap_fold{f}"] = float(part.loc[part.fold == f, "ap"].iloc[0])
        out.append(row)
    return pd.DataFrame(out)


def compare(folds, boot, arm, a, b):
    """Set a minus set b: per-fold AP differences and the weekly block-bootstrap 95% interval."""
    fa = folds[(folds.arm == arm) & (folds.feature_set == a)].set_index("fold").ap
    fb = folds[(folds.arm == arm) & (folds.feature_set == b)].set_index("fold").ap
    diff = fa - fb
    delta = (boot[(arm, a)] - boot[(arm, b)]).mean(axis=0)
    lo, hi = np.percentile(delta, [2.5, 97.5])
    # fold-to-fold variation of the compared sets, to answer "is the gap larger than the fold noise?"
    noise = max(fa.std(ddof=1), fb.std(ddof=1))
    return dict(arm=arm, comparison=f"{a} - {b}", delta_fold1=diff[1], delta_fold2=diff[2], delta_fold3=diff[3],
                delta_mean=diff.mean(), delta_std=diff.std(ddof=1), folds_improved=int((diff > 0).sum()),
                fold_std_of_sets=noise, gap_over_fold_std=diff.mean() / noise,
                ci_low=lo, ci_high=hi, boot_share_positive=(delta > 0).mean())


def plot(summary, comp):
    import matplotlib.pyplot as plt
    style()
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.0), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    part = summary[summary.arm == "tuned"].set_index("feature_set").loc[list(FEATURE_SETS)]
    pos = np.arange(len(part))
    ax.hlines(pos, part.ap_mean - part.ap_std, part.ap_mean + part.ap_std, color=SOFT, lw=3)
    for f, marker in zip(FOLDS, ("^", "s", "D")):
        ax.scatter(part[f"ap_fold{f}"], pos, s=14, marker=marker, color=MUTED, alpha=0.7, zorder=2,
                   label=f"fold {f} ({2021 + f})")
    ax.scatter(part.ap_mean, pos, s=70, color=[MUTED, MUTED, BLUE], edgecolor="white", linewidth=1.5, zorder=3)
    for p, (m, s) in enumerate(zip(part.ap_mean, part.ap_std)):
        ax.text(m + s + 0.004, p, f"{m:.3f} ± {s:.3f}", va="center", fontsize=8)
    ax.set_yticks(pos, [SET_LABEL[f] for f in part.index])
    ax.set_ylim(len(part) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), fontsize=7, ncol=3, handletextpad=0.2)
    ax.set(title="(a) CV average precision, tuned HGB", xlabel="AP (big dot = mean, bar = ± 1 std over 3 folds)", xlim=(0.64, 0.765))
    ax = axes[1]
    c = comp[comp.arm == "tuned"].set_index("comparison").loc[["C - A", "C - B", "A - B"]]
    pos = np.arange(len(c))
    ax.hlines(pos, c.ci_low, c.ci_high, color=SOFT, lw=3)
    ax.plot(c.delta_mean, pos, "o", ms=7, color=BLUE, mec="white", mew=1.5)
    ax.axvline(0, color=MUTED, lw=1.2, ls=(0, (6, 4)))
    for p, (v, hi) in enumerate(zip(c.delta_mean, c.ci_high)):
        ax.text(hi + 0.003, p, f"{v:+.3f}", va="center", fontsize=8)
    ax.set_yticks(pos, [f"Set {s}" for s in c.index])
    ax.set_ylim(len(c) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.set(title="(b) Paired AP difference", xlabel="Δ AP (dot = mean of 3 folds, bar = weekly block bootstrap 95% CI)")
    fig.tight_layout()
    fig.savefig(FIG / "P3_03_ablation_abc.png")
    fig.savefig(FIG / "P3_03_ablation_abc.pdf")
    plt.close(fig)


def main():
    sel = load_json(OUT / "selected_params.json")["selected"]
    resamples = make_resamples()
    folds, boot, oofs, ys = [], {}, {}, None
    arms = [("tuned", fs, sel[fs]["params"]) for fs in FEATURE_SETS]
    arms += [("fixed_C_params", fs, sel["C"]["params"]) for fs in FEATURE_SETS]
    arms += [("proxy_untuned", fs, {"learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 15,
                                    "min_samples_leaf": 40, "l2_regularization": 1.0}) for fs in FEATURE_SETS]
    for arm, fs, params in arms:
        f, preds, ys, oof = run_arm(fs, params, arm)
        folds.append(f)
        boot[(arm, fs)] = boot_ap(ys, preds, resamples)
        oofs[(arm, fs)] = oof
        print(arm, fs, f.ap.round(4).tolist(), flush=True)
    # leave one engineered group out of Set C (same tuned C params)
    for g in fp.SET_C_GROUPS:
        names = fp.compose_features(tuple(x for x in fp.SET_C_GROUPS if x != g), fp.SET_C_EXCLUDE)
        f, preds, ys, _ = run_arm(names, sel["C"]["params"], "logo")
        f["feature_set"] = f"C - {g}"
        folds.append(f)
        boot[("logo", f"C - {g}")] = boot_ap(ys, preds, resamples)
        print("without", g, f.ap.round(4).tolist(), flush=True)
    folds = pd.concat(folds, ignore_index=True)
    folds.to_csv(TAB / "ablation_folds.csv", index=False, encoding="utf-8-sig")
    summary = summarize(folds, boot, ys)
    summary.to_csv(TAB / "ablation_summary.csv", index=False, encoding="utf-8-sig")
    comp = [compare(folds, boot, arm, a, b) for arm in ("tuned", "fixed_C_params", "proxy_untuned")
            for a, b in [("C", "A"), ("C", "B"), ("A", "B")]]
    boot_logo = {}
    for g in fp.SET_C_GROUPS:
        tag = f"C - {g}"
        boot_logo[("logo", tag)] = boot[("logo", tag)]
        folds_g = folds[folds.feature_set.isin([tag])].assign(arm="tuned", feature_set=tag)
        both = pd.concat([folds[(folds.arm == "tuned") & (folds.feature_set == "C")], folds_g])
        row = compare(both, {("tuned", "C"): boot[("tuned", "C")], ("tuned", tag): boot[("logo", tag)]}, "tuned", "C", tag)
        row.update(arm="logo", comparison=f"C - ({tag}) = AP lost without {g} ({fp.GROUP_HYPOTHESIS[g]})")
        comp.append(row)
    comp = pd.DataFrame(comp)
    comp.to_csv(TAB / "ablation_comparisons.csv", index=False, encoding="utf-8-sig")

    # OOF predictions of the primary arm (all three sets in one wide table for P4 / P5)
    wide = oofs[("tuned", "A")][["row_id", "fold", "target"]].copy()
    for fs in FEATURE_SETS:
        wide[f"prob_set_{fs}"] = oofs[("tuned", fs)].prob.to_numpy()
    meta = daily().set_index("row_id")[["site_id", "target_date", "prediction_date"]]
    wide = wide.join(meta, on="row_id")[["row_id", "site_id", "target_date", "prediction_date", "fold", "target",
                                         "prob_set_A", "prob_set_B", "prob_set_C"]]
    wide.to_csv(PRED / "cv_oof_predictions.csv", index=False, encoding="utf-8-sig")

    # decision thresholds, from Set C's OOF predictions only (dev years 2022-2024)
    y, p = wide.target.to_numpy(), wide.prob_set_C.to_numpy()
    thresholds = {"default_0.5": 0.5, "max_f1_oof": threshold_max_f1(y, p), "recall_0.80_oof": threshold_for_recall(y, p, 0.80)}
    save_json({"source": "Set C tuned HGB, pooled out-of-fold predictions of folds 1-3 (2022-2024)",
               "note": "P4 owns the official decision threshold; recompute threshold metrics from the saved probabilities if it differs.",
               "thresholds": thresholds,
               "oof_scores": {k: scores(y, p, t) for k, t in thresholds.items()}}, OUT / "thresholds.json")
    op = []
    for fs in FEATURE_SETS:
        for name, t in thresholds.items():
            for fold in FOLDS:
                m = wide.fold == fold
                op.append(dict(feature_set=fs, threshold_name=name, threshold=t, fold=fold,
                               **scores(wide.target[m], wide[f"prob_set_{fs}"][m], t)))
    pd.DataFrame(op).to_csv(TAB / "ablation_operating_points.csv", index=False, encoding="utf-8-sig")
    plot(summary, comp)
    print(summary[["arm", "feature_set", "ap_mean", "ap_std", "roc_auc_mean", "brier_mean"]].to_string())
    print(comp[["arm", "comparison", "delta_mean", "folds_improved", "gap_over_fold_std", "ci_low", "ci_high"]].to_string())
    print(thresholds)


if __name__ == "__main__":
    main()
