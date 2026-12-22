"""§7.2 (cost) - what the engineered features buy, and what they need.

Benefit: false alarms at the same recall, Set A against Set C, from P3's saved probabilities. The cut-off is
set inside each year and each set to reach that recall, so this compares ranking quality at matched recall;
it is not a deployable threshold and not P4's official one.
Cost: P2's timing and data-source table, P3's leave-one-group-out AP. CI: weekly block bootstrap, paired.

Run from the repository root:  python -m analysis.cost_benefit
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.common import FOLDS, MAIN_OUT, ROOT, SEED, block_weights, ci, fp, save, saved_predictions


def false_alarms(y, p, w, recall):
    """False alarms (weighted) at the highest cut-off that reaches `recall`, one value per row of w."""
    order = np.argsort(-p, kind="mergesort")
    y, p, w = y[order], p[order], w[:, order]
    last = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]
    hits, seen = np.cumsum(w * y, axis=1)[:, last], np.cumsum(w, axis=1)[:, last]
    k = (hits >= recall * hits[:, -1:] - 1e-9).argmax(axis=1)
    r = np.arange(len(w))
    return seen[r, k] - hits[r, k], hits[r, k]


def main():
    rows = []
    for which, folds in (("cv", FOLDS), ("test", ("test",))):
        d, rng = saved_predictions(which), np.random.default_rng(SEED)
        parts = {f: (d[d.fold == f], block_weights(d.target_date[d.fold == f], rng)) for f in folds}
        for recall in (0.6, 0.7, 0.8, 0.9):
            fa, boot, tp, n = {}, {}, {}, len(d)
            for s in "AC":
                pt, bt, hit = 0.0, 0.0, 0.0
                for part, w in parts.values():
                    y, p = part.target.to_numpy(float), part[f"prob_set_{s}"].to_numpy()
                    a, h = false_alarms(y, p, np.ones((1, len(y))), recall)
                    pt, hit, bt = pt + a[0], hit + h[0], bt + false_alarms(y, p, w, recall)[0]
                fa[s], boot[s], tp[s] = pt, bt, hit
            cut = 100 * (1 - boot["C"] / boot["A"])
            lo, hi = ci(cut)
            rows.append(dict(period=which, recall=recall, station_days=n, false_alarms_A=int(fa["A"]), false_alarms_C=int(fa["C"]),
                             precision_A=tp["A"] / (tp["A"] + fa["A"]), precision_C=tp["C"] / (tp["C"] + fa["C"]),
                             fewer_false_alarms_pct=100 * (1 - fa["C"] / fa["A"]), ci_low=lo, ci_high=hi))
    ben = pd.DataFrame(rows)
    save(ben, "false_alarms_at_matched_recall.csv")
    print(ben.round(3).to_string(index=False))

    comp = pd.read_csv(MAIN_OUT / "tables" / "ablation_comparisons.csv")
    logo = comp[comp.arm == "logo"].assign(group=lambda x: x.comparison.str.extract(r"without (\w+)")[0]).set_index("group")
    cost = pd.read_csv(ROOT / "results" / "EDA" / "tables" / "feature_group_cost.csv").set_index("group")
    imp = pd.read_csv(ROOT / "results" / "analysis" / "tables" / "group_importance.csv")
    imp.index = imp.name.str.split().str[0]
    note = {"G1": "easy: past PM2.5 levels in ug/m3", "G3": "easy: 24 h weather summaries",
            "G5s": "easy to read, but a location proxy: cannot be extrapolated to new stations",
            "G5w": "harder: depends on wind angle, distance and which stations report"}
    table = pd.DataFrame([dict(group=g, n_features=int(cost.n_features[g]), extra_data=cost.extra_data[g],
                               compute_seconds_dev=cost.seconds[g], max_missing_rate=cost.max_missing_rate_dev[g],
                               ap_lost_if_removed_and_refit=logo.delta_mean[g], logo_ci_low=logo.ci_low[g], logo_ci_high=logo.ci_high[g],
                               ap_lost_if_shuffled_test=imp.test_ap_drop[g], interpretability=note[g]) for g in fp.SET_C_GROUPS])
    save(table, "feature_group_cost_benefit.csv")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
