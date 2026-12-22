"""§7.2 (slices) - where do the engineered features help or hurt? Set C against Set A and B.

Uses P3's saved probabilities only. CV: AP per validation year, then the mean of the three years.
Test: AP on 2025. CI: weekly block bootstrap on the same replicates for every set (paired).
AP rises with the event rate, so compare C with A inside a slice, not AP levels between slices.

Run from the repository root:  python -m analysis.slices
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from analysis.common import (BLUE, FOLDS, MUTED, ORANGE, SEED, SOFT, ZONE_EN, ZONES, block_weights, boot_ap, ci,
                             fast_ap, fp, save, saved_predictions, savefig, style)


def slice_table():
    """row_id -> slice labels. Every label is known at prediction time."""
    t = fp.load_feature_table(include_test=True)
    zone = fp.load_station_metadata().set_index("site_id").air_quality_zone.map(ZONE_EN)
    today = t.pm25_daytime_exceeded.map({1.0: "Today exceeded", 0.0: "Today not exceeded"})
    rain = pd.Series(np.where(t.rainfall_sum_24h > 0, "Rain in last 24 h", "Dry last 24 h"), t.index).where(t.rainfall_sum_24h.notna())
    return pd.DataFrame({
        "row_id": t.row_id, "Air-quality zone": t.site_id.map(zone),
        "Season": np.where(t.target_date.dt.month <= 4, "Jan-Apr", "Oct-Dec"),
        "Today's status": today, "Rain": rain,
        "Upwind station": np.where(t.wind_aware_upwind_pm25.notna(), "Upwind station exists", "No upwind station"),
    })


ORDER = {"Overall": ["All rows"], "Air-quality zone": ZONES, "Season": ["Jan-Apr", "Oct-Dec"],
         "Today's status": ["Today exceeded", "Today not exceeded"], "Rain": ["Dry last 24 h", "Rain in last 24 h"],
         "Upwind station": ["Upwind station exists", "No upwind station"]}


def evaluate(d, weights, mask):
    """Mean over the periods in d (3 CV years, or the single test year)."""
    point, boot, auc = {}, {}, {}
    for s in "ABC":
        ap_, bt_, au_ = [], [], []
        for f, w in weights.items():
            idx = (d.fold == f).to_numpy()
            m = mask[idx]
            y, p = d.target.to_numpy()[idx][m], d[f"prob_set_{s}"].to_numpy()[idx][m]
            ap_.append(fast_ap(y, p)); bt_.append(boot_ap(y, p, w[:, m])); au_.append(roc_auc_score(y, p))
        point[s], boot[s], auc[s] = np.array(ap_), np.mean(bt_, axis=0), np.mean(au_)
    out = dict(n=int(mask.sum()), n_events=int(d.target[mask].sum()), event_rate=d.target[mask].mean())
    out.update({f"ap_{s}": point[s].mean() for s in "ABC"})
    out.update({f"auc_{s}": auc[s] for s in "AC"})
    for ref in "AB":
        lo, hi = ci(boot["C"] - boot[ref])
        diff = point["C"] - point[ref]
        out.update({f"C_minus_{ref}": diff.mean(), f"C_minus_{ref}_low": lo, f"C_minus_{ref}_high": hi,
                    f"C_minus_{ref}_periods_positive": f"{int((diff > 0).sum())}/{len(diff)}"})
    return out


def main():
    labels, rows = slice_table(), []
    for which in ("cv", "test"):
        d = saved_predictions(which).merge(labels, on="row_id", how="left", validate="1:1")
        d["Overall"] = "All rows"
        d["Station"] = d.site_id
        rng = np.random.default_rng(SEED)
        weights = {f: block_weights(d.target_date[d.fold == f], rng) for f in (FOLDS if which == "cv" else ("test",))}
        for dim, values in {**ORDER, "Station": fp.load_station_metadata().site_id.tolist()}.items():
            for v in values:
                rows.append(dict(period=which, dimension=dim, slice=v, **evaluate(d, weights, (d[dim] == v).to_numpy())))
    out = pd.DataFrame(rows)
    save(out[out.dimension != "Station"], "slice_metrics.csv")
    save(out[out.dimension == "Station"], "slice_metrics_by_station.csv")
    plot(out[out.dimension != "Station"])
    cols = ["period", "slice", "n", "n_events", "event_rate", "ap_A", "ap_B", "ap_C", "auc_A", "auc_C", "C_minus_A",
            "C_minus_A_low", "C_minus_A_high", "C_minus_A_periods_positive"]
    print(out[cols].round(3).to_string(index=False))


def plot(out):
    import matplotlib.pyplot as plt
    style()
    order = [(dim, s) for dim, values in ORDER.items() for s in values]
    pos, y, prev = [], 0.0, None
    for dim, _ in order:
        y += 0 if prev is None else (1.0 if dim == prev else 1.6)
        pos.append(y); prev = dim
    pos = np.array(pos)
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    ax.axvline(0, color=MUTED, lw=1, ls=(0, (6, 4)))
    for which, off, color, marker, label in (("cv", -0.17, BLUE, "o", "CV 2022-2024 (mean of 3 years)"),
                                              ("test", 0.17, ORANGE, "s", "Test 2025")):
        part = out[out.period == which].set_index("slice").loc[[s for _, s in order]]
        ax.hlines(pos + off, part.C_minus_A_low, part.C_minus_A_high, color=SOFT, lw=3)
        ax.scatter(part.C_minus_A, pos + off, s=38, marker=marker, color=color, edgecolor="white", lw=1, zorder=3, label=label)
    test = out[out.period == "test"].set_index("slice")
    ax.set_yticks(pos, [f"{s}  (n={test.n[s]:,})" for _, s in order])
    ax.set_ylim(pos[-1] + 0.7, -0.7)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="AP of Set C minus Set A  (bar = weekly block-bootstrap 95% CI; n = 2025 rows)",
           title="Gain from the engineered features by slice")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.11), ncol=2, fontsize=8)
    savefig(fig, "P5_02_slices")


if __name__ == "__main__":
    main()
