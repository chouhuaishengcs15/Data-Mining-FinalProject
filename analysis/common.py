"""P5 shared helpers: P3's exact models, fold/test rows, and a fast weekly block bootstrap.

Nothing in analysis/ chooses a model, a feature or a threshold. Models, settings and
saved probabilities come from model/main (P3); features come from EDA (P2).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from EDA import feature_pipeline as fp  # noqa: E402
from data.load_data import load_daily_data  # noqa: E402
from model.main.common import (BLUE, FOLDS, INK, MUTED, ORANGE, SOFT, fast_ap, fold_data, load_json,  # noqa: E402,F401
                               make_model, style)
from model.main.common import OUT as MAIN_OUT  # noqa: E402

OUT = ROOT / "results" / "analysis"
TAB, FIG = OUT / "tables", OUT / "figures"
for _d in (TAB, FIG):
    _d.mkdir(parents=True, exist_ok=True)

SEED, N_BOOT, BLOCK_DAYS = 20261221, 1000, 7
ZONE_EN = {"北部空品區": "North (Taoyuan only)", "竹苗空品區": "Hsinchu-Miaoli", "中部空品區": "Central",
           "雲嘉南空品區": "Yunlin-Chiayi-Tainan", "高屏空品區": "Kaohsiung-Pingtung"}
ZONES = list(ZONE_EN.values())


def selected_params(feature_set="C"):
    return load_json(MAIN_OUT / "selected_params.json")["selected"][feature_set]["params"]


def saved_predictions(which):
    """P3's per-row probabilities: 'cv' (2022-2024 out-of-fold) or 'test' (2025)."""
    name = {"cv": "cv_oof_predictions.csv", "test": "test_predictions_2025.csv"}[which]
    d = pd.read_csv(MAIN_OUT / "predictions" / name, parse_dates=["target_date", "prediction_date"])
    if which == "test":
        d["fold"] = "test"
    return d


def block_weights(dates, rng=None, n_boot=N_BOOT, block_days=BLOCK_DAYS):
    """(n_boot, n_rows) counts: how often each row is drawn when whole 7-day blocks are resampled.

    Same draws as P3: a fresh SEED generator for the test year; for CV pass one generator through folds 1-3.
    """
    rng = np.random.default_rng(SEED) if rng is None else rng
    dates = pd.to_datetime(pd.Series(np.asarray(dates))).to_numpy()
    day = ((dates - dates.min()) / np.timedelta64(1, "D")).astype(int)
    _, code = np.unique(day // block_days, return_inverse=True)
    k = code.max() + 1
    counts = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(n_boot)])
    return counts[:, code].astype(np.float64)


def boot_ap(y, p, w):
    """Average precision of every bootstrap replicate (rows of w). Equals fast_ap on the resampled rows."""
    y, p = np.asarray(y, float), np.asarray(p)
    order = np.argsort(-p, kind="mergesort")
    y, p, w = y[order], p[order], w[:, order]
    last = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]           # ties share one cut-off
    hits, seen = np.cumsum(w * y, axis=1)[:, last], np.cumsum(w, axis=1)[:, last]
    total = hits[:, -1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        gain = np.diff(hits, axis=1, prepend=0) / total
        return np.where(total[:, 0] > 0, np.sum(gain * np.where(seen > 0, hits / seen, 0), axis=1), np.nan)


def ci(values):
    return np.nanpercentile(values, [2.5, 97.5])


def save(frame, name):
    frame.to_csv(TAB / name, index=False, encoding="utf-8-sig")


def savefig(fig, name):
    import matplotlib.pyplot as plt
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
