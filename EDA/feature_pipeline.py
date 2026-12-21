"""P2 shared feature pipeline: the single source of truth for Set A / B / C.

Every engineered feature of a sample (one station x one target day) is computed
from hourly observations with ``timestamp <= feature_cutoff`` (16:00 on the day
before the target day). The hourly table is pivoted to a wide (time x station)
grid, so each station is a separate column and every operation is a backward
``shift`` / right-aligned ``rolling`` on a complete hourly index. Nothing here
fits a parameter on data, except ``select_top_k`` (Set B), which must be called
with the training rows of one fold only.

Quick start (run from the repository root)::

    from EDA.feature_pipeline import get_fold_data
    X_train, X_val, y_train, y_val, names = get_fold_data(fold=1, feature_set="C")

The notebooks in this folder import these functions instead of redefining them.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.load_data import OBS, SET_A, load_daily_data, load_hourly_data  # noqa: E402
from data.make_split import get_cv_splits, get_train_test_split  # noqa: E402

PIPELINE_VERSION = "1.0.0"
HERE = Path(__file__).resolve().parent
FEATURE_DIR = HERE / "features"
STATION_FILE = HERE / "metadata" / "station_metadata.csv"

# ---- fixed design constants (chosen before any model was run) ----------------
THRESHOLD = 30.5            # P1's single-hour peak threshold, ug/m3 (not an official AQI rule)
CUTOFF_HOUR = 16            # P1: observations after 16:00 on the prediction day are not available
DAYTIME_HOURS = (8, 16)     # same clock window as the label, but on the prediction day
DAYTIME_MIN_VALID = 8       # P1's label rule: at least 8 of the 9 hourly values
MIN_VALID_FRACTION = 0.75   # rolling windows need >= 75% valid hours, otherwise NaN
CALM_WIND_THRESHOLD = 1.0   # m/s; an operational definition for this study, not an official one
N_NEIGHBORS = 3
NEIGHBOR_MIN_VALID = 2      # nearest-3 aggregates need >= 2 valid neighbours
IDW_POWER = 2
IDW_MIN_WEIGHT_SHARE = 0.5  # valid stations must carry >= 50% of the inverse-distance weight
RATIO_CAP = 2.0             # PM2.5 is a subset of PM10, so ratios far above 1 are sensor noise
EARTH_RADIUS_KM = 6371.0088
TOP_K = 6                   # Set B keeps about half of the 13 raw columns
MI_NEIGHBORS = 3
# The kNN mutual-information estimator breaks ties at random, and hourly readings are
# full of ties (PM2.5 is reported in whole ug/m3). One seed can therefore swap the
# features around rank k; the mean over ten fixed seeds is reproducible and stable.
MI_SEEDS = tuple(range(10))
DISCRETE_FEATURES = ("month", "weekday")

META = ["row_id", "site_id", "target_date", "prediction_date", "feature_cutoff"]
TARGET = "target"

FEATURE_GROUPS = {
    "G1": ["pm25_lag_1h", "pm25_lag_6h", "pm25_lag_24h", "pm25_lag_48h",
           "pm25_mean_6h", "pm25_mean_24h", "pm25_mean_72h", "pm25_max_24h"],
    "G2": ["pm25_diff_6h", "pm25_diff_24h", "pm25_std_24h", "pm25_anomaly_72h"],
    "G3": ["wind_speed_mean_24h", "rainfall_sum_24h", "rh_mean_24h",
           "temperature_diff_24h", "calm_wind_ratio_24h"],
    "G4": ["wind_direction_sin", "wind_direction_cos"],
    "G5": ["nearest3_pm25_mean", "nearest3_pm25_max", "nearest3_pm25_mean_24h",
           "spatial_idw_pm25", "neighbor_local_pm25_diff"],
    "G6": ["pm25_daytime_max", "pm25_daytime_mean", "pm25_exceed_hours_24h",
           "pm25_exceed_ratio_72h", "pm25_peak_margin", "pm25_peak_to_mean",
           "pm25_daytime_exceeded"],
    "G7": ["pm25_pm10_ratio", "pm10_mean_24h", "co_mean_24h", "no2_mean_24h",
           "o3_mean_24h", "pm25_x_rh"],
}
# Optional extensions. They are screened separately so that their effect is
# never mixed into the hypothesis groups above.
CANDIDATE_GROUPS = {
    "G1x": ["pm25_lag_12h", "pm25_mean_168h", "pm25_ewm_24h"],
    "G2x": ["pm25_slope_6h", "pm25_slope_12h"],
    "G4x": ["wind_from_east", "wind_from_north"],
    "G5w": ["wind_aware_upwind_pm25", "upwind_local_pm25_diff"],
    "G5s": ["station_latitude", "station_longitude"],
}
ALL_GROUPS = {**FEATURE_GROUPS, **CANDIDATE_GROUPS}
GROUP_HYPOTHESIS = {"G1": "H1", "G2": "H2", "G3": "H3", "G4": "H4", "G5": "H5", "G6": "H6", "G7": "H7",
                    "G1x": "H1", "G2x": "H2", "G4x": "H4", "G5w": "H5", "G5s": "H5"}
# Groups whose features replace a raw column instead of only adding to Set A.
REPLACES = {"G4": ["wind_direction"]}
# pm25_peak_margin = pm25_daytime_max - 30.5 is an exact linear copy, so it stays
# in the table for interpretation but never enters a model matrix.
MODEL_EXCLUDE = ["pm25_peak_margin"]

# ---- Set C (locked). Changing any of these three lines changes Set C: bump the
# version and tell P3/P4. The evidence is in P2_03_Feature_Group_Ablation.ipynb.
SET_C_VERSION = "v1"
SET_C_GROUPS = ("G1", "G3", "G5s", "G5w")     # persistence + weather history + static geographic context + wind-conditioned neighbours
SET_C_EXCLUDE: tuple[str, ...] = ()


# =============================== hourly grid =================================
def to_wide(hourly: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Pivot hourly rows to one (time x station) frame per variable.

    The index is re-built as a gap-free hourly range, so shifting by k rows is
    exactly a k-hour lag and an N-row rolling window is exactly N hours.
    """
    if hourly.duplicated(["site_id", "timestamp"]).any():
        raise ValueError("Duplicate (site_id, timestamp) rows in the hourly table")
    grid = hourly.pivot(index="timestamp", columns="site_id", values=OBS)
    full = pd.date_range(grid.index.min(), grid.index.max(), freq="h", name="timestamp")
    grid = grid.reindex(full)
    return {name: grid[name] for name in OBS}


def _min_valid(window: int) -> int:
    return math.ceil(MIN_VALID_FRACTION * window)


def _roll(frame: pd.DataFrame, window: int):
    """Right-aligned window over (t - window, t]: it never reaches past t."""
    return frame.rolling(window, min_periods=_min_valid(window))


# ============================ station geometry ===============================
def load_station_metadata() -> pd.DataFrame:
    """MOENV AQX_P_07 snapshot of the 20 project stations (see EDA/metadata)."""
    return pd.read_csv(STATION_FILE)


def station_geometry(stations: pd.DataFrame, sites=None) -> dict:
    """Haversine distance (km), initial bearing (deg) and nearest neighbours.

    ``bearing.loc[a, b]`` is the compass direction in which station ``b`` lies
    when standing at station ``a`` (0 = north, 90 = east).
    """
    geo = stations.set_index("site_id")[["latitude", "longitude"]].astype(float)
    if sites is not None:
        geo = geo.loc[list(sites)]
    lat = np.deg2rad(geo.latitude.to_numpy())
    lon = np.deg2rad(geo.longitude.to_numpy())
    dlat = lat[None, :] - lat[:, None]
    dlon = lon[None, :] - lon[:, None]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    dist = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))
    east = np.sin(dlon) * np.cos(lat[None, :])
    north = np.cos(lat[:, None]) * np.sin(lat[None, :]) - np.sin(lat[:, None]) * np.cos(lat[None, :]) * np.cos(dlon)
    bearing = np.rad2deg(np.arctan2(east, north)) % 360
    names = geo.index
    distance = pd.DataFrame(dist, index=names, columns=names)
    k = min(N_NEIGHBORS, len(names) - 1)
    neighbors = {s: distance.loc[s].drop(s).nsmallest(k).index.tolist() for s in names}
    return {"distance": distance, "bearing": pd.DataFrame(bearing, index=names, columns=names),
            "neighbors": neighbors, "latitude": geo.latitude, "longitude": geo.longitude}


# ============================== feature groups ===============================
def _g1(w, geo=None):
    """H1 temporal persistence: how polluted has this station been recently?"""
    p = w["pm25"]
    out = {f"pm25_lag_{k}h": p.shift(k) for k in (1, 6, 24, 48)}
    out.update({f"pm25_mean_{k}h": _roll(p, k).mean() for k in (6, 24, 72)})
    out["pm25_max_24h"] = _roll(p, 24).max()
    return out


def _g2(w, geo=None):
    """H2 trend and anomaly: is the level rising, and is it unusual for this station?"""
    p = w["pm25"]
    return {
        "pm25_diff_6h": p - p.shift(6),
        "pm25_diff_24h": p - p.shift(24),
        "pm25_std_24h": _roll(p, 24).std(),          # sample std, ddof = 1
        "pm25_anomaly_72h": p - _roll(p, 72).mean(),
    }


def _g3(w, geo=None):
    """H3 meteorological history: were the last 24 h good for dispersion or for build-up?"""
    speed = w["wind_speed"]
    calm = (speed < CALM_WIND_THRESHOLD).astype(float).where(speed.notna())
    return {
        "wind_speed_mean_24h": _roll(speed, 24).mean(),
        "rainfall_sum_24h": _roll(w["rainfall"], 24).sum(),
        "rh_mean_24h": _roll(w["rh"], 24).mean(),
        "temperature_diff_24h": w["temperature"] - w["temperature"].shift(24),
        "calm_wind_ratio_24h": _roll(calm, 24).mean(),   # calm hours / valid hours
    }


def _g4(w, geo=None):
    """H4 cyclical encoding: 359 deg and 1 deg become neighbours."""
    rad = np.deg2rad(w["wind_direction"])
    return {"wind_direction_sin": np.sin(rad), "wind_direction_cos": np.cos(rad)}


def _others(sites, s):
    return [c for c in sites if c != s]


def _g5(w, geo):
    """H5 spatial transport: what are the neighbouring stations measuring right now?"""
    p = w["pm25"]
    sites = list(p.columns)
    mean_24h = _roll(p, 24).mean()
    near_mean, near_max, near_mean_24h, idw = {}, {}, {}, {}
    for s in sites:
        nb = geo["neighbors"][s]
        need = min(NEIGHBOR_MIN_VALID, len(nb))
        enough = p[nb].notna().sum(axis=1) >= need
        near_mean[s] = p[nb].mean(axis=1).where(enough)
        near_max[s] = p[nb].max(axis=1).where(enough)
        near_mean_24h[s] = mean_24h[nb].mean(axis=1).where(mean_24h[nb].notna().sum(axis=1) >= need)
        others = _others(sites, s)                       # the target station is never its own neighbour
        weight = 1.0 / geo["distance"].loc[s, others].to_numpy() ** IDW_POWER
        values = p[others].to_numpy()
        valid = ~np.isnan(values)
        num = np.where(valid, values, 0.0) @ weight
        den = valid @ weight
        ok = den >= IDW_MIN_WEIGHT_SHARE * weight.sum()
        idw[s] = pd.Series(np.where(ok, num / np.where(ok, den, 1.0), np.nan), index=p.index)
    near_mean = pd.DataFrame(near_mean)
    return {
        "nearest3_pm25_mean": near_mean,
        "nearest3_pm25_max": pd.DataFrame(near_max),
        "nearest3_pm25_mean_24h": pd.DataFrame(near_mean_24h),
        "spatial_idw_pm25": pd.DataFrame(idw),
        "neighbor_local_pm25_diff": near_mean - p,
    }


def _g6(w, geo=None):
    """H6 exceedance history: has the binary event itself been happening lately?"""
    p = w["pm25"]
    n_day = DAYTIME_HOURS[1] - DAYTIME_HOURS[0] + 1      # 9 values, 08:00 ... 16:00, read at 16:00
    day = p.rolling(n_day, min_periods=DAYTIME_MIN_VALID)
    day_max, day_mean = day.max(), day.mean()
    exceed = (p >= THRESHOLD).astype(float).where(p.notna())
    mean_24h = _roll(p, 24).mean()
    return {
        "pm25_daytime_max": day_max,
        "pm25_daytime_mean": day_mean,
        "pm25_exceed_hours_24h": _roll(exceed, 24).sum(),
        "pm25_exceed_ratio_72h": _roll(exceed, 72).mean(),   # exceedance hours / valid hours
        "pm25_peak_margin": day_max - THRESHOLD,
        "pm25_peak_to_mean": day_max / mean_24h.where(mean_24h > 0),
        "pm25_daytime_exceeded": (day_max >= THRESHOLD).astype(float).where(day_max.notna()),
    }


def _g7(w, geo=None):
    """H7 cross-pollutant context: candidate proxies only, not source attribution."""
    p, pm10 = w["pm25"], w["pm10"]
    out = {"pm25_pm10_ratio": (p / pm10.where(pm10 > 0)).clip(upper=RATIO_CAP)}
    for name in ("pm10", "co", "no2", "o3"):
        out[f"{name}_mean_24h"] = _roll(w[name], 24).mean()
    out["pm25_x_rh"] = p * w["rh"] / 100.0
    return out


def _slope(p: pd.DataFrame, window: int) -> pd.DataFrame:
    """Least-squares slope (ug/m3 per hour) over the last ``window`` hours, NaN-aware."""
    n = np.zeros(p.shape)
    sx, sy, sxy, sxx = n.copy(), n.copy(), n.copy(), n.copy()
    for i in range(window):                               # i = 0 is the oldest hour in the window
        y = p.shift(window - 1 - i).to_numpy()
        ok = ~np.isnan(y)
        y = np.where(ok, y, 0.0)
        n += ok
        sx += ok * i
        sy += y
        sxy += y * i
        sxx += ok * i * i
    den = n * sxx - sx ** 2
    good = (n >= _min_valid(window)) & (den > 0)
    slope = np.where(good, (n * sxy - sx * sy) / np.where(good, den, 1.0), np.nan)
    return pd.DataFrame(slope, index=p.index, columns=p.columns)


def _g1x(w, geo=None):
    p = w["pm25"]
    return {
        "pm25_lag_12h": p.shift(12),
        "pm25_mean_168h": _roll(p, 168).mean(),
        "pm25_ewm_24h": p.ewm(halflife=12, min_periods=_min_valid(24)).mean(),
    }


def _g2x(w, geo=None):
    return {"pm25_slope_6h": _slope(w["pm25"], 6), "pm25_slope_12h": _slope(w["pm25"], 12)}


def _g4x(w, geo=None):
    """Wind vector: speed projected on the two axes (positive = blowing from the east / north)."""
    rad = np.deg2rad(w["wind_direction"])
    return {"wind_from_east": w["wind_speed"] * np.sin(rad), "wind_from_north": w["wind_speed"] * np.cos(rad)}


def _g5w(w, geo):
    """Wind-conditioned neighbour information ("upwind" PM2.5).

    Wind direction follows the meteorological convention (where the wind blows
    FROM). A source station is upwind when the bearing from the target station
    to that source equals the wind direction, so its weight is
    ``max(0, cos(bearing - wind_direction)) / distance``.

    This is a predictive proxy. A gain from it does not show that pollution was
    physically transported from those stations.
    """
    p = w["pm25"]
    sites = list(p.columns)
    upwind = {}
    for s in sites:
        others = _others(sites, s)
        theta = w["wind_direction"][s].to_numpy()
        speed = w["wind_speed"][s].to_numpy()
        known = np.isfinite(theta) & np.isfinite(speed) & (speed > 0)   # no direction without wind
        bearing = geo["bearing"].loc[s, others].to_numpy()
        align = np.cos(np.deg2rad(bearing[None, :] - np.where(known, theta, 0.0)[:, None]))
        align = np.where(align > 1e-9, align, 0.0)                      # downwind and crosswind count zero
        values = p[others].to_numpy()
        valid = ~np.isnan(values)
        weight = align / geo["distance"].loc[s, others].to_numpy()[None, :] * valid
        den = weight.sum(axis=1)
        ok = known & (den > 0)
        num = (np.where(valid, values, 0.0) * weight).sum(axis=1)
        upwind[s] = pd.Series(np.where(ok, num / np.where(ok, den, 1.0), np.nan), index=p.index)
    upwind = pd.DataFrame(upwind)
    return {"wind_aware_upwind_pm25": upwind, "upwind_local_pm25_diff": upwind - p}


def _g5s(w, geo):
    """Static geographic context: the station's coordinates from the MOENV metadata snapshot.

    Published coordinates of nine stations differed in 2021-2022 (see
    metadata/station_coordinate_history.csv); P2_03 shows the results are insensitive to that.
    """
    index, sites = w["pm25"].index, list(w["pm25"].columns)

    def constant(values):
        return pd.DataFrame(np.tile(values.loc[sites].to_numpy(), (len(index), 1)), index=index, columns=sites)

    return {"station_latitude": constant(geo["latitude"]), "station_longitude": constant(geo["longitude"])}


GROUP_BUILDERS = {"G1": _g1, "G2": _g2, "G3": _g3, "G4": _g4, "G5": _g5, "G6": _g6, "G7": _g7,
                  "G1x": _g1x, "G2x": _g2x, "G4x": _g4x, "G5w": _g5w, "G5s": _g5s}
ENGINEERED = [f for names in ALL_GROUPS.values() for f in names]


# ============================== feature table ================================
def build_feature_table(daily=None, hourly=None, stations=None, *, include_test=False,
                        groups=None, return_timing=False):
    """Return one row per ``row_id`` in P1's order: META + Set A + engineered features.

    The table never contains the target. Rows are never dropped: a feature whose
    history is too short or missing stays NaN.
    """
    daily = load_daily_data(include_test=include_test) if daily is None else daily
    hourly = load_hourly_data(include_test=include_test) if hourly is None else hourly
    stations = load_station_metadata() if stations is None else stations
    groups = list(ALL_GROUPS) if groups is None else list(groups)
    if daily.row_id.duplicated().any():
        raise ValueError("Duplicate row_id")
    if not (daily.feature_cutoff.dt.hour == CUTOFF_HOUR).all():
        raise ValueError("feature_cutoff must be 16:00, where the daytime window ends")

    wide = to_wide(hourly)
    sites = list(wide["pm25"].columns)
    geo = station_geometry(stations, sites) if {"G5", "G5w", "G5s"} & set(groups) else None
    t_idx = wide["pm25"].index.get_indexer(daily.feature_cutoff)
    s_idx = pd.Index(sites).get_indexer(daily.site_id)
    if (t_idx < 0).any() or (s_idx < 0).any():
        raise ValueError("Some samples have no matching hourly row at feature_cutoff")

    table = daily[META + SET_A].reset_index(drop=True).copy()
    timing = {}
    for name in groups:
        start = time.perf_counter()
        frames = GROUP_BUILDERS[name](wide, geo)
        assert list(frames) == ALL_GROUPS[name], f"{name}: registry and builder disagree"
        for feature, frame in frames.items():
            table[feature] = frame[sites].to_numpy()[t_idx, s_idx]   # value at (feature_cutoff, site)
        timing[name] = time.perf_counter() - start
    assert len(table) == len(daily) and TARGET not in table.columns
    return (table, timing) if return_timing else table


def save_feature_table(table: pd.DataFrame, name="feature_table_dev.csv") -> Path:
    FEATURE_DIR.mkdir(exist_ok=True)
    path = FEATURE_DIR / name
    table.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def load_feature_table(*, include_test=False, rebuild=False) -> pd.DataFrame:
    """Development table from the saved CSV when it is current, otherwise rebuilt.

    With ``include_test=True`` the table is always rebuilt (about ten seconds),
    so no file with 2025 rows is kept in the repository.
    """
    path = FEATURE_DIR / "feature_table_dev.csv"
    if include_test or rebuild or not path.exists():
        return build_feature_table(include_test=include_test)
    table = pd.read_csv(path, parse_dates=["target_date", "prediction_date", "feature_cutoff"])
    current = (set(META + SET_A + ENGINEERED) <= set(table.columns)
               and table.row_id.tolist() == load_daily_data().row_id.tolist())
    return table if current else build_feature_table()


# ============================ feature set logic ==============================
def compose_features(groups=(), exclude=()) -> list[str]:
    """Set A plus the given groups; G4 replaces the raw ``wind_direction`` column."""
    replaced = {c for g in groups for c in REPLACES.get(g, [])}
    names = [c for c in SET_A if c not in replaced]
    names += [f for g in groups for f in ALL_GROUPS[g]]
    drop = set(MODEL_EXCLUDE) | set(exclude)
    return [f for f in dict.fromkeys(names) if f not in drop]


def set_c_features() -> list[str]:
    return compose_features(SET_C_GROUPS, SET_C_EXCLUDE)


def candidate_pool() -> list[str]:
    """Raw columns plus every hypothesis-group feature (G1-G7), for the supplementary Set B+."""
    return compose_features(tuple(FEATURE_GROUPS))


def rank_mutual_information(X_train: pd.DataFrame, y_train, *, seeds=MI_SEEDS) -> pd.Series:
    """Mutual information with the target, estimated on the given (training) rows only.

    Missing values are filled with the training median first, because the
    k-nearest-neighbour MI estimator cannot take NaN. The score is the mean over
    the fixed ``seeds`` (see MI_SEEDS).
    """
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.impute import SimpleImputer

    filled = SimpleImputer(strategy="median").fit_transform(X_train)
    discrete = [c in DISCRETE_FEATURES for c in X_train.columns]
    target = np.asarray(y_train)
    score = np.mean([mutual_info_classif(filled, target, discrete_features=discrete,
                                         n_neighbors=MI_NEIGHBORS, random_state=seed) for seed in seeds], axis=0)
    return pd.Series(score, index=X_train.columns, name="mutual_information").sort_values(
        ascending=False, kind="mergesort")


def select_top_k(X_train: pd.DataFrame, y_train, k=TOP_K, *, seeds=MI_SEEDS):
    """Return (top-k names in the original column order, full MI ranking)."""
    ranking = rank_mutual_information(X_train, y_train, seeds=seeds)
    chosen = set(ranking.index[:k])
    return [c for c in X_train.columns if c in chosen], ranking


def resolve_feature_set(feature_set) -> list[str]:
    """'A', 'C', a '+'-joined group string such as 'A+G1+G5', or an explicit list of names."""
    if not isinstance(feature_set, str):
        return list(feature_set)
    if feature_set == "A":
        return list(SET_A)
    if feature_set == "C":
        return set_c_features()
    parts = feature_set.split("+")
    if parts[0] != "A" or any(g not in ALL_GROUPS for g in parts[1:]):
        raise ValueError(f"Unknown feature set: {feature_set}")
    return compose_features(tuple(parts[1:]))


def get_fold_data(fold, feature_set="C", *, k=TOP_K, table=None, return_info=False):
    """Matrices for one fold: ``X_train, X_val, y_train, y_val, feature_names``.

    fold         1, 2, 3 (P1's expanding window) or "final" (2021-2024 -> 2025 holdout).
    feature_set  "A" raw 13 columns | "B" top-k of the raw columns by mutual information,
                 ranked on this fold's training rows only | "B+" the same rule over raw +
                 engineered candidates | "C" the locked custom set | "A+G1+..." | a list.

    X is indexed by ``row_id`` (never a model input) and keeps NaN, so imputation
    and scaling stay inside each fold of the caller's own pipeline.
    """
    final = fold == "final"
    daily = load_daily_data(include_test=final)
    table = load_feature_table(include_test=final) if table is None else table
    if table.row_id.tolist() != daily.row_id.tolist():
        raise ValueError("Feature table is not aligned with P1's row_id order")
    train_idx, eval_idx = get_train_test_split(daily) if final else get_cv_splits(daily)[int(fold) - 1]
    X = table.set_index("row_id")
    y = daily.set_index("row_id")[TARGET]
    info = {"fold": fold, "feature_set": feature_set}
    if feature_set in ("B", "B+"):
        pool = list(SET_A) if feature_set == "B" else candidate_pool()
        names, ranking = select_top_k(X.iloc[train_idx][pool], y.iloc[train_idx], k)
        info["ranking"] = ranking
    else:
        names = resolve_feature_set(feature_set)
    forbidden = set(names) & ({TARGET} | set(META))
    if forbidden:
        raise ValueError(f"Not allowed as model input: {sorted(forbidden)}")
    out = (X.iloc[train_idx][names], X.iloc[eval_idx][names], y.iloc[train_idx], y.iloc[eval_idx], names)
    return (*out, info) if return_info else out


# ================================ manifest ===================================
_SAME = "same-station hourly feed (already required by Set A)"
_NET = "other stations of the same MOENV network at the same hour + static coordinates"
_STATIC = "static station metadata, one-off lookup, no real-time data"
_SPEC = {
    # name: (definition, unit, window, min valid, source/cost)
    "pm25_lag_1h": ("PM2.5 one hour before the cutoff (15:00)", "ug/m3", "1 value", "1", _SAME),
    "pm25_lag_6h": ("PM2.5 six hours before the cutoff (10:00)", "ug/m3", "1 value", "1", _SAME),
    "pm25_lag_24h": ("PM2.5 at 16:00 on the previous day", "ug/m3", "1 value", "1", _SAME),
    "pm25_lag_48h": ("PM2.5 at 16:00 two days earlier", "ug/m3", "1 value", "1", _SAME),
    "pm25_mean_6h": ("mean PM2.5 over (t-6h, t]", "ug/m3", "6 h", "5", _SAME),
    "pm25_mean_24h": ("mean PM2.5 over (t-24h, t]", "ug/m3", "24 h", "18", _SAME),
    "pm25_mean_72h": ("mean PM2.5 over (t-72h, t]", "ug/m3", "72 h", "54", _SAME),
    "pm25_max_24h": ("maximum PM2.5 over (t-24h, t]", "ug/m3", "24 h", "18", _SAME),
    "pm25_diff_6h": ("PM2.5(t) - PM2.5(t-6h)", "ug/m3", "2 values", "2", _SAME),
    "pm25_diff_24h": ("PM2.5(t) - PM2.5(t-24h)", "ug/m3", "2 values", "2", _SAME),
    "pm25_std_24h": ("sample standard deviation of PM2.5 over (t-24h, t]", "ug/m3", "24 h", "18", _SAME),
    "pm25_anomaly_72h": ("PM2.5(t) - mean PM2.5 over (t-72h, t]", "ug/m3", "72 h", "54", _SAME),
    "wind_speed_mean_24h": ("mean wind speed over (t-24h, t]", "m/s", "24 h", "18", _SAME),
    "rainfall_sum_24h": ("rainfall summed over the valid hours of (t-24h, t]", "mm", "24 h", "18", _SAME),
    "rh_mean_24h": ("mean relative humidity over (t-24h, t]", "%", "24 h", "18", _SAME),
    "temperature_diff_24h": ("temperature(t) - temperature(t-24h)", "deg C", "2 values", "2", _SAME),
    "calm_wind_ratio_24h": ("hours with wind speed < 1 m/s divided by valid hours in (t-24h, t]", "0-1", "24 h", "18", _SAME),
    "wind_direction_sin": ("sin of the wind direction at the cutoff", "-1..1", "1 value", "1", _SAME),
    "wind_direction_cos": ("cos of the wind direction at the cutoff", "-1..1", "1 value", "1", _SAME),
    "nearest3_pm25_mean": ("mean PM2.5 at t of the 3 nearest project stations", "ug/m3", "3 stations", "2", _NET),
    "nearest3_pm25_max": ("maximum PM2.5 at t of the 3 nearest project stations", "ug/m3", "3 stations", "2", _NET),
    "nearest3_pm25_mean_24h": ("mean of the 3 nearest stations' 24 h mean PM2.5", "ug/m3", "3 stations x 24 h", "2 x 18", _NET),
    "spatial_idw_pm25": ("inverse-distance-squared weighted PM2.5 at t over the other 19 stations", "ug/m3", "19 stations", "50% of weight", _NET),
    "neighbor_local_pm25_diff": ("nearest3_pm25_mean - local PM2.5 at t", "ug/m3", "3 stations", "2", _NET),
    "pm25_daytime_max": ("maximum PM2.5 on the prediction day, 08:00-16:00", "ug/m3", "9 h", "8", _SAME),
    "pm25_daytime_mean": ("mean PM2.5 on the prediction day, 08:00-16:00", "ug/m3", "9 h", "8", _SAME),
    "pm25_exceed_hours_24h": ("number of valid hours with PM2.5 >= 30.5 in (t-24h, t]", "hours", "24 h", "18", _SAME),
    "pm25_exceed_ratio_72h": ("hours with PM2.5 >= 30.5 divided by valid hours in (t-72h, t]", "0-1", "72 h", "54", _SAME),
    "pm25_peak_margin": ("pm25_daytime_max - 30.5 (exact linear copy; excluded from model inputs)", "ug/m3", "9 h", "8", _SAME),
    "pm25_peak_to_mean": ("pm25_daytime_max / pm25_mean_24h (NaN when the mean is 0)", "ratio", "9 h + 24 h", "8 and 18", _SAME),
    "pm25_daytime_exceeded": ("1 if pm25_daytime_max >= 30.5, i.e. today's value of the label (persistence)", "0/1", "9 h", "8", _SAME),
    "pm25_pm10_ratio": ("PM2.5 / PM10 at t; NaN when PM10 <= 0; capped at 2", "ratio", "1 value", "1", _SAME),
    "pm10_mean_24h": ("mean PM10 over (t-24h, t]", "ug/m3", "24 h", "18", _SAME),
    "co_mean_24h": ("mean CO over (t-24h, t]", "ppm", "24 h", "18", _SAME),
    "no2_mean_24h": ("mean NO2 over (t-24h, t]", "ppb", "24 h", "18", _SAME),
    "o3_mean_24h": ("mean O3 over (t-24h, t]", "ppb", "24 h", "18", _SAME),
    "pm25_x_rh": ("PM2.5 x relative humidity / 100 at t", "ug/m3", "1 value", "1", _SAME),
    "pm25_lag_12h": ("PM2.5 twelve hours before the cutoff (04:00)", "ug/m3", "1 value", "1", _SAME),
    "pm25_mean_168h": ("mean PM2.5 over (t-168h, t]", "ug/m3", "168 h", "126", _SAME),
    "pm25_ewm_24h": ("exponentially weighted mean of PM2.5 up to t, half-life 12 h", "ug/m3", "all past", "18", _SAME),
    "pm25_slope_6h": ("least-squares slope of PM2.5 over the last 6 hours", "ug/m3 per h", "6 h", "5", _SAME),
    "pm25_slope_12h": ("least-squares slope of PM2.5 over the last 12 hours", "ug/m3 per h", "12 h", "9", _SAME),
    "wind_from_east": ("wind speed x sin(direction): positive when blowing from the east", "m/s", "1 value", "1", _SAME),
    "wind_from_north": ("wind speed x cos(direction): positive when blowing from the north", "m/s", "1 value", "1", _SAME),
    "wind_aware_upwind_pm25": ("PM2.5 at t of the other stations, weighted by max(0, cos(bearing - wind direction)) / distance", "ug/m3", "19 stations", "weight > 0", _NET),
    "upwind_local_pm25_diff": ("wind_aware_upwind_pm25 - local PM2.5 at t", "ug/m3", "19 stations", "weight > 0", _NET),
    "station_latitude": ("latitude of the station (static, MOENV AQX_P_07 snapshot)", "deg N", "static", "-", _STATIC),
    "station_longitude": ("longitude of the station (static, MOENV AQX_P_07 snapshot)", "deg E", "static", "-", _STATIC),
}
_RAW = {"pm25": "ug/m3", "pm10": "ug/m3", "o3": "ppb", "no2": "ppb", "so2": "ppb", "co": "ppm",
        "wind_speed": "m/s", "wind_direction": "deg", "temperature": "deg C", "rh": "%", "rainfall": "mm",
        "month": "1-12", "weekday": "0-6"}


def feature_manifest(table: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per feature: group, hypothesis, definition, unit, cost and set membership."""
    set_c = set(set_c_features())
    rows = []
    for name in SET_A:
        calendar = name in DISCRETE_FEATURES
        rows.append(dict(
            feature=name, group="A (raw)", hypothesis="", unit=_RAW[name], window="1 value", min_valid="1",
            definition=("calendar field of the target day" if calendar else "hourly observation at the 16:00 cutoff"),
            source_and_cost=("calendar, no cost" if calendar else _SAME)))
    for group, names in ALL_GROUPS.items():
        for name in names:
            definition, unit, window, min_valid, cost = _SPEC[name]
            rows.append(dict(feature=name, group=group, hypothesis=GROUP_HYPOTHESIS[group], unit=unit,
                             window=window, min_valid=min_valid, definition=definition, source_and_cost=cost))
    manifest = pd.DataFrame(rows)
    manifest["in_set_a"] = manifest.feature.isin(SET_A)
    manifest["in_set_c"] = manifest.feature.isin(set_c)
    manifest["set_c_version"] = SET_C_VERSION
    if table is not None:
        manifest["missing_rate"] = manifest.feature.map(table[manifest.feature].isna().mean()).round(5)
    return manifest
