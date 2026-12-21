"""Run P4 development, then apply the frozen settings to the 2025 holdout."""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data.load_data import load_daily_data
from EDA import feature_pipeline as fp
from model.main.common import (
    BLOCK_DAYS, FOLDS, N_BOOT, PRED, ROOT, SEED, fast_ap, load_json, save_json,
    scores, style, threshold_for_recall,
)
from model.main.final_test import test_resamples

OUT = ROOT / "results" / "baselines"
TABLES = OUT / "tables"
PREDICTIONS = OUT / "predictions"
FIGURES = OUT / "figures"
CONFIG = OUT / "settings.json"
GOAL = 0.80
PERSISTENCE = "Persistence"
SIMPLE = "PM2.5 logistic"
STRONG = "Random forest (Set A)"
MAIN = "HGB (Set C)"
METHODS = [PERSISTENCE, SIMPLE, STRONG, MAIN]
METRICS = ["ap", "precision", "recall", "alert_rate"]
TODAY = "pm25_daytime_exceeded"
GRID = list(ParameterGrid({"max_depth": [5, 10, None], "min_samples_leaf": [5, 20, 50]}))
RF_FIXED = {"n_estimators": 200, "max_features": "sqrt", "random_state": SEED, "n_jobs": 4}


def forest(params, fixed):
    return make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(**fixed, **params))


def fold_data(fold, table, daily):
    x_train, x_eval, y_train, y_eval, _ = fp.get_fold_data(fold, [*fp.SET_A, TODAY], table=table)
    expected = daily.loc[x_eval.index, ["site_id", "target_date", "target"]].reset_index()
    if not np.array_equal(y_eval, expected.target):
        raise ValueError(f"Validation labels are not aligned for {fold}")
    expected["fold"] = fold
    return x_train, x_eval, y_train, expected


def predict(fold, table, daily, p3_predictions, rf_grid, rf_fixed):
    x_train, x_eval, y_train, expected = fold_data(fold, table, daily)
    keys = ["row_id", "site_id", "target_date", "target", "fold"]
    joined = expected.merge(p3_predictions, on=keys, how="outer", validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError(f"P3 prediction rows disagree with P1 for {fold}")
    expected = expected.merge(joined[keys + ["prob_set_C"]], on=keys, validate="one_to_one", sort=False)
    if not expected["prob_set_C"].between(0, 1).all():
        raise ValueError(f"Invalid P3 scores for {fold}")
    simple = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression())
    simple.fit(x_train[["pm25"]], y_train)
    vectors = {
        PERSISTENCE: x_eval[TODAY].fillna(y_train.mean()).to_numpy(),
        SIMPLE: simple.predict_proba(x_eval[["pm25"]])[:, 1],
        MAIN: expected.pop("prob_set_C").to_numpy(),
    }
    rf_prob = [forest(params, rf_fixed).fit(x_train[fp.SET_A], y_train).predict_proba(x_eval[fp.SET_A])[:, 1]
               for params in rf_grid]
    return expected, vectors, rf_prob


def read_p3(filename):
    return pd.read_csv(PRED / filename, parse_dates=["target_date"], float_precision="round_trip")


def record_predictions(frame, vectors, thresholds):
    return pd.concat(
        [frame.assign(method=method, score=vectors[method], threshold=thresholds[method],
                      alert=(vectors[method] >= thresholds[method]).astype(int)) for method in METHODS],
        ignore_index=True,
    )


def metric_rows(predictions, group_by):
    rows = []
    for key, rows_for_method in predictions.groupby(group_by, sort=False):
        values = key if isinstance(key, tuple) else (key,)
        cutoff = rows_for_method.threshold.iloc[0]
        rows.append({
            **dict(zip(group_by, values)),
            "n": len(rows_for_method),
            **scores(rows_for_method.target, rows_for_method.score, cutoff),
        })
    return pd.DataFrame(rows)


def write_csv(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def develop():
    daily = load_daily_data().set_index("row_id")
    table = fp.load_feature_table()
    p3 = read_p3("cv_oof_predictions.csv")
    if set(p3.fold) != set(FOLDS):
        raise ValueError("Unexpected folds in P3 development predictions")
    runs = [predict(fold, table, daily, p3.loc[p3.fold.eq(fold)], GRID, RF_FIXED) for fold in FOLDS]
    tuning = pd.DataFrame(GRID)
    for fold, (frame, _, candidates) in zip(FOLDS, runs):
        tuning[f"ap_fold_{fold}"] = [fast_ap(frame.target, vector) for vector in candidates]
    tuning["ap_mean"] = tuning[[f"ap_fold_{fold}" for fold in FOLDS]].mean(axis=1)
    best = int(tuning.ap_mean.idxmax())
    tuning["selected"] = tuning.index == best
    write_csv(tuning, TABLES / "rf_tuning.csv")
    bases = []
    for frame, vectors, candidates in runs:
        bases.append(frame.assign(**{**vectors, STRONG: candidates[best]}))
    oof = pd.concat(bases, ignore_index=True)
    thresholds = {method: threshold_for_recall(oof.target, oof[method], target=GOAL)
                  for method in METHODS}
    predictions = record_predictions(
        oof.drop(columns=METHODS), {method: oof[method].to_numpy() for method in METHODS}, thresholds,
    )
    fold_metrics = metric_rows(predictions, ["method", "fold"])
    cv = fold_metrics.groupby("method", sort=False)[METRICS].agg(["mean", "std"])
    cv.columns = ["_".join(pair) for pair in cv.columns]
    strongest = cv.drop(index=MAIN)["ap_mean"].idxmax()

    write_csv(predictions, PREDICTIONS / "cv_oof_predictions.csv")
    write_csv(fold_metrics, TABLES / "cv_fold_metrics.csv")
    write_csv(cv.reset_index(), TABLES / "cv_summary.csv")
    write_csv(metric_rows(predictions, ["method"]), TABLES / "cv_pooled_operating_points.csv")
    save_json({
        "rf_fixed": RF_FIXED, "rf_selected": GRID[best], "strongest_baseline_by_cv_ap": strongest,
        "target_recall": GOAL, "thresholds": thresholds, "bootstrap_block_days": BLOCK_DAYS,
        "bootstrap_replicates": N_BOOT, "bootstrap_seed": SEED,
    }, CONFIG)
    print(cv.round(4).to_string())


def compare(predictions, config):
    strongest = config["strongest_baseline_by_cv_ap"]
    block_days = config["bootstrap_block_days"]
    replicates = config["bootstrap_replicates"]
    scores_by_method = predictions.pivot(index="row_id", columns="method", values="score")
    outcomes = predictions.loc[predictions.method.eq(MAIN)].set_index("row_id").loc[scores_by_method.index]
    y = outcomes.target.to_numpy()
    main = scores_by_method[MAIN].to_numpy()
    baseline = scores_by_method[strongest].to_numpy()
    resamples = test_resamples(outcomes.target_date.to_numpy(), block_days, replicates, config["bootstrap_seed"])
    delta = np.array([fast_ap(y[i], main[i]) - fast_ap(y[i], baseline[i]) for i in resamples])
    low, high = np.percentile(delta, [2.5, 97.5])
    return pd.DataFrame([{
        "main": MAIN, "baseline": strongest, "delta_ap": fast_ap(y, main) - fast_ap(y, baseline),
        "ci_low": low, "ci_high": high, "block_days": block_days, "replicates": replicates,
    }])


def plot_results(cv, test, goal, comparison):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    style()

    labels = ["Persistence", "PM2.5 logistic", "RF (Set A)", "HGB (Set C)"]
    titles = ["Average precision", "Precision", "Recall", "Alert rate"]
    positions = np.arange(len(labels))
    cv = cv.set_index("method").loc[METHODS]
    test = test.set_index("method").loc[METHODS]

    chart, axes = plt.subplots(2, 2, figsize=(9.7, 6.6), layout="constrained")
    for ax, metric, title in zip(axes.flat, METRICS, titles):
        cv_bars = ax.bar(positions - 0.18, cv[f"{metric}_mean"], 0.36,
                         yerr=cv[f"{metric}_std"], capsize=3, color="#8eb6df")
        test_bars = ax.bar(positions + 0.18, test[metric], 0.36, color="#005b74")
        ax.bar_label(test_bars, labels=[f"{value:.3f}" if metric == "ap" else f"{value:.1%}"
                                       for value in test[metric]], padding=3, fontsize=8)
        ax.set(xticks=positions, xticklabels=labels, ylim=(0, 1.12),
               yticks=np.linspace(0, 1, 6), title=title)
        ax.xaxis.grid(False)
        if metric != "ap":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        if metric == "ap":
            bars = [cv_bars, test_bars]
        if metric == "recall":
            target = ax.axhline(goal, color="#b95825", linestyle="--", linewidth=1.4)
    chart.legend([*bars, target], ["2022–24 CV mean ± SD", "2025 test", f"{goal:.0%} recall target"],
                 loc="outside upper center", ncol=3)

    summary, panels = plt.subplots(2, 1, figsize=(10.5, 4.6))
    summary.subplots_adjust(left=0.035, right=0.98, bottom=0.18, top=0.94, hspace=0.32)
    cv_cells = []
    test_cells = []
    for method in METHODS:
        cv_cells.append([method, f"{cv.at[method, 'ap_mean']:.3f} ± {cv.at[method, 'ap_std']:.3f}", *[
            f"{cv.at[method, f'{metric}_mean']:.1%} ± {cv.at[method, f'{metric}_std'] * 100:.1f} pp"
            for metric in METRICS[1:]
        ]])
        test_cells.append([method, f"{test.at[method, 'ap']:.3f}", *[
            f"{test.at[method, metric]:.1%}" for metric in METRICS[1:]
        ], "Yes" if test.at[method, "recall_target_met"] else "No"])

    headers = ["Method", "AP", "Precision", "Recall", "Alert rate"]
    for ax, cells, columns, widths, title in (
        (panels[0], cv_cells, headers, [0.28, 0.18, 0.18, 0.18, 0.18],
         "2022–24 Cross-validation · mean ± sample SD"),
        (panels[1], test_cells, [*headers, f"{goal:.0%} recall met"],
         [0.28, 0.12, 0.14, 0.14, 0.14, 0.18], "2025 Holdout · 4,108 station-days"),
    ):
        ax.set_axis_off()
        ax.set_title(title, pad=5, fontsize=12)
        table = ax.table(cellText=cells, colLabels=columns, colWidths=widths,
                         cellLoc="center", bbox=(0, 0, 1, 0.93))
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        for (row, col), cell in table.get_celld().items():
            cell.set_edgecolor("white")
            cell.set_facecolor("#005b74" if row == 0 else "#e1f0f3" if row == len(METHODS) else "#f1f4f6")
            if row == 0:
                cell.set_text_props(color="white", weight="bold")
            elif row == len(METHODS):
                cell.set_text_props(weight="bold")
            if col == 0:
                cell.get_text().set_ha("left")

    summary.text(0.035, 0.105,
                 f"Test AP gap (HGB vs. {comparison.baseline}): {comparison.delta_ap:+.3f}  "
                 f"·  95% paired block-bootstrap CI [{comparison.ci_low:+.3f}, {comparison.ci_high:+.3f}]",
                 fontsize=9)
    summary.text(0.035, 0.065,
                 "Persistence reaches the recall target by alerting on every station-day. "
                 "CV threshold metrics describe the development operating point.", fontsize=8.5)
    for extension in ("pdf", "png"):
        chart.savefig(FIGURES / f"P4_01_model_comparison.{extension}")
        summary.savefig(FIGURES / f"P4_02_results_table.{extension}")
    plt.close(chart)
    plt.close(summary)


def final():
    config = load_json(CONFIG)
    table = fp.load_feature_table(include_test=True)
    daily = load_daily_data(include_test=True).set_index("row_id")
    p3 = read_p3("test_predictions_2025.csv").assign(fold="final")
    frame, vectors, rf_prob = predict("final", table, daily, p3, [config["rf_selected"]], config["rf_fixed"])
    vectors[STRONG] = rf_prob[0]
    predictions = record_predictions(frame, vectors, config["thresholds"])
    result = metric_rows(predictions, ["method"])
    result["recall_target_met"] = result.recall.ge(config["target_recall"])
    comparison = compare(predictions, config)
    write_csv(predictions, PREDICTIONS / "test_predictions_2025.csv")
    write_csv(result, TABLES / "test_metrics_2025.csv")
    write_csv(comparison, TABLES / "test_ap_delta_bootstrap.csv")
    cv = pd.read_csv(TABLES / "cv_summary.csv")
    main_table = cv.merge(result[["method", *METRICS, "recall_target_met"]], on="method", validate="one_to_one")
    write_csv(main_table.rename(columns={metric: f"test_{metric}" for metric in METRICS}),
              TABLES / "main_comparison.csv")
    plot_results(cv, result, config["target_recall"], comparison.iloc[0])
    print(result[["method", *METRICS, "recall_target_met"]].round(4).to_string(index=False))
    print(comparison.round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["cv", "final"])
    phase = parser.parse_args().phase
    for directory in (TABLES, PREDICTIONS, FIGURES):
        directory.mkdir(parents=True, exist_ok=True)
    if phase == "cv":
        develop()
    else:
        final()


if __name__ == "__main__":
    main()
