"""Full method flow chart (fig P3_01), with each stage's input and output.

Top row: the data-to-prediction pipeline (same stages as P2's figR2, with the
Model stage filled in). Bottom row: the experimental workflow of P3 - tuning,
ablation, refit and the single test-set evaluation. Numbers are read from the
result files, so run this after tune.py / ablation.py / final_test.py.

Run from the repository root:  python -m model.main.pipeline_figure
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from model.main.common import FIG, OUT, BLUE, MUTED, load_json, style

GREY, WHITE, INK = "#c9ced6", "#ffffff", "#191919"


def box(ax, x, y, w, h, title, body, out, color=GREY):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=color, ec="none"))
    tc = WHITE if color == BLUE else INK
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=9.5, weight="bold", color=tc)
    ax.text(x + w / 2, y + h / 2 - 0.12, body, ha="center", va="center", fontsize=7.6, color=tc, linespacing=1.45)
    if out:
        ax.text(x + w / 2, y - 0.12, out, ha="center", va="top", fontsize=7.4, color=MUTED, linespacing=1.35)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, color=MUTED, lw=1.4))


def main():
    style()
    sel = load_json(OUT / "selected_params.json")
    p = sel["selected"]["C"]["params"]
    thr = load_json(OUT / "thresholds.json")["thresholds"]
    depth = "none" if p["max_depth"] is None else p["max_depth"]
    fig, ax = plt.subplots(figsize=(13, 5.6))
    ax.set(xlim=(0, 13.25), ylim=(0, 5.6))
    ax.axis("off")
    w, h, gap = 2.3, 1.55, 0.36
    xs = [0.15 + i * (w + gap) for i in range(5)]
    y1 = 3.55
    ax.text(0.15, 5.45, "(a) From raw data to a next-day warning", fontsize=10, weight="bold", va="top")
    top = [
        ("Raw data", "MOENV hourly records\n20 stations × 11 variables\n2021–2025", "out: hourly table, 876,480 rows"),
        ("Preprocessing (P1)", "invalid values → NaN\nlabel: 08–16 h max ≥ 30.5\nexpanding-window folds", "out: 16,499 dev rows\n(station × target day)"),
        ("Features (P2)", "only hours ≤ 16:00 on day D\nA: 13 raw · B: top-6 MI\nC v1: A+G1+G3+G5s+G5w (30)", "out: feature matrix\n(NaN kept)"),
        ("Model (P3)", f"HistGradientBoosting\nnative NaN · {p['max_iter']} trees · lr {p['learning_rate']}\n"
                       f"{p['max_leaf_nodes']} leaves · depth {depth} · leaf ≥{p['min_samples_leaf']}",
         "out: P(event) per row_id"),
        ("Warning & evaluation", "issued 18:00 on day D\nfor 08:00–16:00 on day D+1\nalert if P ≥ threshold", "out: AP, ROC-AUC, Brier,\nP / R / F1, per-row predictions"),
    ]
    for i, (t, b, o) in enumerate(top):
        box(ax, xs[i], y1, w, h, t, b, o, BLUE if i == 3 else GREY)
        if i:
            arrow(ax, xs[i - 1] + w + 0.04, y1 + h / 2, xs[i] - 0.04, y1 + h / 2)

    y2 = 0.75
    ax.text(0.15, 2.55, "(b) P3 experimental workflow (2025 is touched only in the last step)", fontsize=10, weight="bold", va="top")
    n_trials = sel["n_random"] + 1
    bottom = [
        ("Dev data 2021–2024", "3 folds, train → validate\n2021→2022 · ≤2022→2023\n≤2023→2024", "same row indices\nfor every method"),
        ("Tuning", f"{n_trials} configs (random + proxy)\n7 hyperparameters\nmax mean CV AP", "out: one setting per set\n(selected_params.json)"),
        ("Ablation A / B / C", "same model, folds, search\nonly the feature set changes\nweekly block bootstrap", "out: per-fold AP, Δ AP + 95% CI\nOOF predictions"),
        ("Threshold", f"from Set C OOF only\nmax-F1: {thr['max_f1_oof']:.3f}\nrecall ≥ 0.8: {thr['recall_0.80_oof']:.3f}", "out: thresholds.json"),
        ("Refit & test once", "train 2021–2024 (16,480)\npredict 2025 (4,108)\nno feedback to any choice", "out: test_predictions_2025.csv"),
    ]
    for i, (t, b, o) in enumerate(bottom):
        box(ax, xs[i], y2, w, h, t, b, o, BLUE if i in (1, 2) else GREY)
        if i:
            arrow(ax, xs[i - 1] + w + 0.04, y2 + h / 2, xs[i] - 0.04, y2 + h / 2)
    fig.savefig(FIG / "P3_01_method_pipeline.png")
    fig.savefig(FIG / "P3_01_method_pipeline.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
