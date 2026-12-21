"""P3 shared helpers: the main model, fold data, metrics and the weekly block bootstrap.

Everything in model/main imports from here, so the model, the folds, the metrics
and the resampling scheme are identical for tuning, the A/B/C ablation and the
final test.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.load_data import load_daily_data  # noqa: E402
from data.make_split import get_cv_splits  # noqa: E402
from EDA import feature_pipeline as fp  # noqa: E402

OUT = ROOT / "results" / "main"
TAB = OUT / "tables"
FIG = OUT / "figures"
PRED = OUT / "predictions"
for _d in (TAB, FIG, PRED):
    _d.mkdir(parents=True, exist_ok=True)

FOLDS = (1, 2, 3)
FEATURE_SETS = ("A", "B", "C")
SET_LABEL = {"A": "Set A · raw (13)", "B": "Set B · top-6 MI (6)", "C": f"Set C · ours {fp.SET_C_VERSION} (30)"}
SEED = 20261221
N_BOOT, BLOCK_DAYS = 1000, 7

# Hyperparameters that are fixed (not tuned). early_stopping=False because the
# built-in early stopping draws a *random* 10% of the training rows, which would
# leak neighbouring days of the same week into the stopping set; the number of
# trees is tuned by the time-ordered CV instead.
FIXED = dict(early_stopping=False, random_state=0)


def make_model(params: dict):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(**FIXED, **params)


# ------------------------------- data ----------------------------------------
_CACHE: dict = {}


def daily():
    if "daily" not in _CACHE:
        _CACHE["daily"] = load_daily_data()
    return _CACHE["daily"]


def table():
    if "table" not in _CACHE:
        _CACHE["table"] = fp.load_feature_table()
    return _CACHE["table"]


def fold_data(fold, feature_set):
    """(X_train, X_val, y_train, y_val, names) for a CV fold; cached because Set B re-ranks MI."""
    key = (fold, feature_set if isinstance(feature_set, str) else tuple(feature_set))
    if key not in _CACHE:
        _CACHE[key] = fp.get_fold_data(fold, feature_set, table=table())
    return _CACHE[key]


# ------------------------------ metrics --------------------------------------
def fast_ap(y, p):
    """Average precision, identical to sklearn's average_precision_score (step-wise; ties share a threshold)."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(-p, kind="mergesort")
    y, p = y[order], p[order]
    last = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]
    hits = np.cumsum(y)[last]
    return float(np.sum(np.diff(np.r_[0, hits / hits[-1]]) * hits / (last + 1)))


def scores(y, p, threshold):
    from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
    y, p = np.asarray(y), np.asarray(p)
    d = p >= threshold
    return dict(ap=fast_ap(y, p), roc_auc=roc_auc_score(y, p), brier=brier_score_loss(y, p),
                precision=precision_score(y, d, zero_division=0), recall=recall_score(y, d),
                f1=f1_score(y, d), alert_rate=d.mean(), positive_rate=y.mean())


def threshold_max_f1(y, p):
    """Probability cut-off that maximises F1 on the given rows (used only on CV out-of-fold rows)."""
    from sklearn.metrics import precision_recall_curve
    precision, recall, cut = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(cut[np.argmax(f1[:-1])])


def threshold_for_recall(y, p, target=0.80):
    """Highest cut-off whose recall on the given rows is still >= target."""
    from sklearn.metrics import precision_recall_curve
    _, recall, cut = precision_recall_curve(y, p)
    ok = np.flatnonzero(recall[:-1] >= target)
    return float(cut[ok.max()])


# ----------------------------- bootstrap -------------------------------------
def make_resamples(block_days=BLOCK_DAYS, n_boot=N_BOOT, seed=SEED):
    """Row positions (within each fold's validation rows) of every bootstrap replicate.

    Same scheme as P2_03: validation days are cut into calendar blocks of
    `block_days` days, and whole blocks (all 20 stations of those days) are drawn
    with replacement. Every feature set is scored on the same replicates, so the
    difference between two sets is a paired difference.
    """
    rng = np.random.default_rng(seed)
    d = daily()
    out = {}
    for fold, (_, val) in zip(FOLDS, get_cv_splits(d)):
        dates = d.target_date.to_numpy()[val]
        day = ((dates - dates.min()) / np.timedelta64(1, "D")).astype(int)
        block = day // block_days
        members = [np.flatnonzero(block == b) for b in np.unique(block)]
        out[fold] = [np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
                     for _ in range(n_boot)]
    return out


def boot_ap(y_by_fold, p_by_fold, resamples):
    """AP of each replicate, per fold: array (3, n_boot)."""
    return np.array([[fast_ap(y_by_fold[f][i], p_by_fold[f][i]) for i in resamples[f]] for f in FOLDS])


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding="utf-8")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight", "font.size": 9,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#666666", "text.color": "#191919",
        "legend.frameon": False, "lines.linewidth": 2, "xtick.major.size": 0, "ytick.major.size": 0,
    })


BLUE, ORANGE, AQUA, INK, MUTED, SOFT = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#c9ced6"
