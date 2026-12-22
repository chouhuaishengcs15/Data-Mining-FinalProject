"""§8.2 - where the final model fails on the 2025 test year, and what the failures share.

The next-day PM2.5 maximum and the target-day weather are read here only to explain errors after
the fact. They are not known at 18:00 and are not model inputs.
Cut-off: P4's official one for the main model (80% recall on 2022-2024 out-of-fold rows, 0.3916),
which is P3's recall_0.80_oof value; main() checks that the two agree.

Run from the repository root:  python -m analysis.error_cases
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.common import (BLUE, MAIN_OUT, MUTED, ORANGE, ROOT, SOFT, ZONE_EN, fp, load_json, save, saved_predictions,
                             savefig, style)

LIMIT = fp.THRESHOLD                                   # 30.5 ug/m3
THRESHOLD_NAME = "recall_0.80_oof"
BINS = [0, 15, 20, 25.5, 30.5, 35.5, 40.5, 50.5, np.inf]
BIN_LABELS = ["<15", "15-19", "20-25", "26-30", "31-35", "36-40", "41-50", ">50"]


def outcome_table():
    from data.load_data import load_hourly_data
    h = load_hourly_data(include_test=True)
    h = h[(h.timestamp >= "2024-12-31") & h.timestamp.dt.hour.between(8, 16)]
    h = h.assign(target_date=h.timestamp.dt.normalize(), hot=h.pm25 >= LIMIT)
    day = h.groupby(["site_id", "target_date"]).agg(
        next_day_max=("pm25", "max"), hours_over=("hot", "sum"), next_day_wind=("wind_speed", "mean")).reset_index()
    d = saved_predictions("test").merge(day, on=["site_id", "target_date"], how="left", validate="1:1")
    x = fp.load_feature_table(include_test=True).drop(columns=["site_id", "target_date", "prediction_date", "feature_cutoff"])
    d = d.merge(x, on="row_id", how="left", validate="1:1")
    meta = fp.load_station_metadata().set_index("site_id")
    d["site_en"], d["zone"] = d.site_id.map(meta.site_name_en), d.site_id.map(meta.air_quality_zone).map(ZONE_EN)
    d["stations_over_that_day"] = d.groupby("target_date").target.transform("sum")
    assert ((d.next_day_max >= LIMIT).astype(int) == d.target).all()          # the label is reproduced
    return d


def main():
    cut = load_json(MAIN_OUT / "thresholds.json")["thresholds"][THRESHOLD_NAME]
    assert cut == load_json(ROOT / "results" / "baselines" / "settings.json")["thresholds"]["HGB (Set C)"]
    d = outcome_table()
    d["error"] = d.target - d.prob_set_C
    d["wrong"] = ((d.prob_set_C >= cut).astype(int) != d.target)
    d["near_limit"] = d.next_day_max.between(LIMIT - 5, LIMIT + 5)

    # --- cases: the three largest errors overall, plus the largest false alarm
    cols = ["row_id", "site_en", "zone", "target_date", "target", "prob_set_C", "prob_set_A", "error", "next_day_max", "hours_over",
            "stations_over_that_day", "next_day_wind", "pm25", "pm25_mean_6h", "pm25_mean_24h", "pm25_mean_72h",
            "wind_aware_upwind_pm25", "wind_speed", "wind_direction", "temperature_diff_24h", "rainfall_sum_24h"]
    top = d.assign(a=d.error.abs()).sort_values("a", ascending=False)
    save(top[cols].head(50), "largest_errors_top50.csv")
    cases = pd.concat([top.head(3), top[top.target == 0].head(1)])[cols]
    save(cases, "error_cases.csv")
    print(cases.round(3).T.to_string())

    # --- shared patterns
    rows = []
    d["bin"] = pd.cut(d.next_day_max, BINS, labels=BIN_LABELS, right=False)
    d["month"] = d.target_date.dt.month
    # pm25_daytime_exceeded = today's label: a miss after a clean day is a missed onset
    d["transition"] = np.select([d.pm25_daytime_exceeded.eq(0) & d.target.eq(1), d.pm25_daytime_exceeded.eq(1) & d.target.eq(1),
                                 d.pm25_daytime_exceeded.eq(1) & d.target.eq(0), d.pm25_daytime_exceeded.eq(0) & d.target.eq(0)],
                                ["onset (clean -> event)", "persists (event -> event)", "clears (event -> clean)", "stays clean"], "today unknown")
    for by in ("bin", "transition", "month", "zone"):
        for k, g in d.groupby(by, observed=True):
            rows.append(dict(dimension=by, value=k, n=len(g), event_rate=g.target.mean(), mean_predicted=g.prob_set_C.mean(),
                             error_rate=g.wrong.mean(), mean_abs_error=g.error.abs().mean(),
                             share_of_all_wrong=g.wrong.sum() / d.wrong.sum()))
    pat = pd.DataFrame(rows)
    # same breakdown for P4's baselines at P4's official cut-offs: is the pattern specific to our model?
    p4 = pd.read_csv(ROOT / "results" / "baselines" / "predictions" / "test_predictions_2025.csv", encoding="utf-8-sig")
    p4 = p4.merge(d[["row_id", "transition"]], on="row_id", validate="m:1").assign(wrong=lambda x: x.alert != x.target)
    base = p4[p4.method != "HGB (Set C)"].pivot_table(index="transition", columns="method", values="wrong", aggfunc="mean")
    base.columns = [f"error_rate_{c}" for c in base.columns]
    pat = pat.merge(base, left_on="value", right_index=True, how="left")
    save(pat, "error_patterns.csv")
    print(pat.round(3).to_string(index=False))
    t100 = top.head(100)
    t100 = t100.assign(near=t100.near_limit)
    facts = dict(cutoff=cut, n=len(d), n_wrong=int(d.wrong.sum()), error_rate=d.wrong.mean(),
                 near_limit_share_of_rows=d.near_limit.mean(), near_limit_error_rate=d[d.near_limit].wrong.mean(),
                 far_error_rate=d[~d.near_limit].wrong.mean(), near_limit_share_of_wrong=d[d.wrong].near_limit.mean(),
                 top100_missed_events=int(t100.target.sum()), top100_near_limit=int(t100.near.sum()),
                 top100_distinct_days=int(t100.target_date.nunique()),
                 missed_events=int((d.wrong & d.target.eq(1)).sum()), false_alarms=int((d.wrong & d.target.eq(0)).sum()),
                 events_over_by_at_most_5=float((d[d.target == 1].next_day_max <= LIMIT + 5).mean()),
                 events_one_hour_only=float((d[d.target == 1].hours_over == 1).mean()),
                 missed_events_one_hour_only=float((d[d.wrong & d.target.eq(1)].hours_over == 1).mean()))
    save(pd.Series(facts, name="value").rename_axis("quantity").reset_index(), "error_facts.csv")
    print(pd.Series(facts).round(4).to_string())
    plot(d, pat, cut, cases)


def plot(d, pat, cut, cases):
    import matplotlib.pyplot as plt
    style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), gridspec_kw={"width_ratios": [1.45, 1]})
    ax, p = axes[0], pat[pat.dimension == "bin"].set_index("value").loc[BIN_LABELS]
    x = np.arange(len(p))
    colors = [ORANGE if b in ("26-30", "31-35") else SOFT for b in BIN_LABELS]
    ax.bar(x, 100 * p.error_rate, width=0.72, color=colors)
    for i, (v, n) in enumerate(zip(100 * p.error_rate, p.n)):
        ax.text(i, v + 1.2, f"{v:.0f}%", ha="center", fontsize=8.5)
    ax.axvline(3.5, color=MUTED, lw=1.2, ls=(0, (6, 4)))
    ax.text(3.45, 74, "no event", ha="right", fontsize=8, color=MUTED)
    ax.text(3.55, 74, "event", ha="left", fontsize=8, color=MUTED)
    ax.set_xticks(x, [f"{b}\nn={n:,}" for b, n in zip(BIN_LABELS, p.n)], fontsize=7.5)
    ax.set_ylim(0, 80)
    ax.grid(axis="x", visible=False)
    ax.set(title="(a) Wrong decisions peak next to the 30.5 µg/m³ limit", ylabel="Wrong decisions (%)",
           xlabel="Observed next-day maximum PM2.5, 08:00-16:00 (µg/m³)")
    ax, m = axes[1], pat[pat.dimension == "month"].set_index("value").loc[[1, 2, 3, 4, 10, 11, 12]]
    x = np.arange(len(m))
    ax.plot(x[:4], 100 * m.mean_predicted.iloc[:4], "-o", color=BLUE, ms=6, mec="white", label="Mean predicted risk")
    ax.plot(x[4:], 100 * m.mean_predicted.iloc[4:], "-o", color=BLUE, ms=6, mec="white")
    ax.plot(x[:4], 100 * m.event_rate.iloc[:4], "-s", color=ORANGE, ms=6, mec="white", label="Observed event rate")
    ax.plot(x[4:], 100 * m.event_rate.iloc[4:], "-s", color=ORANGE, ms=6, mec="white")
    ax.set_xticks(x, ["Jan", "Feb", "Mar", "Apr", "Oct", "Nov", "Dec"])
    ax.set_ylim(0, 60)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8, loc="lower left")
    ax.set(title="(b) 2025 risk is over-predicted, most in Mar-Apr", ylabel="Station-days (%)", xlabel="Target month (2025)")
    fig.tight_layout()
    savefig(fig, "P5_03_error_patterns")


if __name__ == "__main__":
    main()
