"""Leakage and correctness tests for EDA/feature_pipeline.py.

Run from the repository root:  python -m pytest EDA/tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.load_data import OBS, SET_A, get_history, load_daily_data, load_hourly_data  # noqa: E402
from data.make_split import get_cv_splits  # noqa: E402
from EDA import feature_pipeline as fp  # noqa: E402

LOCAL_GROUPS = ["G1", "G2", "G3", "G4", "G6", "G7", "G1x", "G2x", "G4x"]   # use one station only
SPATIAL_GROUPS = ["G5", "G5w"]
FOLD_SIZES = [(4090, 4101), (8191, 4130), (12321, 4158)]


# ------------------------------ synthetic data -------------------------------
def make_hourly(values: dict, start="2030-01-01", hours=240) -> pd.DataFrame:
    """values: {site: {variable: array or scalar}}; unspecified variables are NaN."""
    time = pd.date_range(start, periods=hours, freq="h")
    frames = []
    for site, columns in values.items():
        frame = pd.DataFrame({"site_id": site, "timestamp": time})
        for name in OBS:
            frame[name] = columns.get(name, np.nan)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def make_daily(sites, prediction_dates) -> pd.DataFrame:
    rows = []
    for day in pd.to_datetime(list(prediction_dates)):
        for site in sites:
            target = day + pd.Timedelta(days=1)
            rows.append(dict(row_id=f"{target:%Y%m%d}_{site}", site_id=site, target_date=target,
                             prediction_date=day, feature_cutoff=day + pd.Timedelta(hours=16)))
    daily = pd.DataFrame(rows)
    for name in SET_A:
        daily[name] = 0.0
    return daily


def make_stations(coords: dict) -> pd.DataFrame:
    return pd.DataFrame([dict(site_id=s, latitude=lat, longitude=lon) for s, (lat, lon) in coords.items()])


def one_row(table, site):
    return table[table.site_id == site].iloc[0]


# ------------------------- lag / rolling arithmetic --------------------------
def test_lag_and_rolling_values_on_a_ramp():
    """PM2.5 of station X equals the hour index, so every feature has a closed form."""
    hours = 240
    hourly = make_hourly({"X": {"pm25": np.arange(hours, dtype=float)}, "Y": {"pm25": 100.0}}, hours=hours)
    daily = make_daily(["X", "Y"], ["2030-01-08"])
    t = 7 * 24 + 16                                           # hour index of the cutoff
    table = fp.build_feature_table(daily, hourly, groups=["G1", "G2", "G6", "G1x", "G2x"])
    x, y = one_row(table, "X"), one_row(table, "Y")
    expected = {
        "pm25_lag_1h": t - 1, "pm25_lag_6h": t - 6, "pm25_lag_24h": t - 24, "pm25_lag_48h": t - 48,
        "pm25_lag_12h": t - 12,
        "pm25_mean_6h": t - 2.5, "pm25_mean_24h": t - 11.5, "pm25_mean_72h": t - 35.5,
        "pm25_mean_168h": t - 83.5, "pm25_max_24h": t,
        "pm25_diff_6h": 6, "pm25_diff_24h": 24, "pm25_std_24h": np.sqrt(50.0), "pm25_anomaly_72h": 35.5,
        "pm25_slope_6h": 1.0, "pm25_slope_12h": 1.0,
        "pm25_daytime_max": t, "pm25_daytime_mean": t - 4.0,   # hours 08..16 are t-8..t
        "pm25_exceed_hours_24h": 24, "pm25_exceed_ratio_72h": 1.0,
        "pm25_peak_margin": t - fp.THRESHOLD, "pm25_peak_to_mean": t / (t - 11.5), "pm25_daytime_exceeded": 1.0,
    }
    for name, value in expected.items():
        assert x[name] == pytest.approx(value), name
    # the other station is a constant: nothing from X may leak into it
    for name in ["pm25_lag_1h", "pm25_lag_48h", "pm25_mean_24h", "pm25_mean_72h", "pm25_max_24h", "pm25_daytime_max"]:
        assert y[name] == pytest.approx(100.0), name
    for name in ["pm25_diff_6h", "pm25_diff_24h", "pm25_std_24h", "pm25_anomaly_72h", "pm25_slope_6h"]:
        assert y[name] == pytest.approx(0.0), name


def test_rolling_needs_75_percent_valid_hours():
    hours, t = 240, 7 * 24 + 16
    base = np.arange(hours, dtype=float)
    ok, short = base.copy(), base.copy()
    ok[t - 5:t + 1] = np.nan                                   # 6 missing -> 18 valid of 24
    short[t - 6:t + 1] = np.nan                                # 7 missing -> 17 valid of 24
    hourly = make_hourly({"OK": {"pm25": ok}, "SHORT": {"pm25": short}}, hours=hours)
    table = fp.build_feature_table(make_daily(["OK", "SHORT"], ["2030-01-08"]), hourly, groups=["G1", "G6"])
    assert one_row(table, "OK").pm25_mean_24h == pytest.approx(np.arange(t - 23, t - 5).mean())
    assert np.isnan(one_row(table, "SHORT").pm25_mean_24h)
    assert np.isnan(one_row(table, "SHORT").pm25_max_24h)
    assert np.isnan(one_row(table, "OK").pm25_lag_1h)          # a missing lag stays missing, never back-filled


def test_daytime_features_follow_the_label_rule():
    """Label rule of P1: at least 8 of the 9 hourly values between 08:00 and 16:00."""
    hours, t = 240, 7 * 24 + 16
    eight, seven, low = (np.full(hours, 40.0) for _ in range(3))
    eight[t - 8] = np.nan                                      # 08:00 missing -> 8 valid
    seven[[t - 8, t - 7]] = np.nan                             # 08:00 and 09:00 missing -> 7 valid
    low[:] = 30.0                                              # below the 30.5 threshold
    low[t - 9] = 99.0                                          # 07:00 is outside the daytime window
    hourly = make_hourly({"EIGHT": {"pm25": eight}, "SEVEN": {"pm25": seven}, "LOW": {"pm25": low}}, hours=hours)
    table = fp.build_feature_table(make_daily(["EIGHT", "SEVEN", "LOW"], ["2030-01-08"]), hourly, groups=["G6"])
    assert one_row(table, "EIGHT").pm25_daytime_exceeded == 1.0
    assert np.isnan(one_row(table, "SEVEN").pm25_daytime_exceeded)        # too few values is not "no event"
    assert np.isnan(one_row(table, "SEVEN").pm25_daytime_max)
    assert one_row(table, "LOW").pm25_daytime_max == 30.0
    assert one_row(table, "LOW").pm25_daytime_exceeded == 0.0
    assert one_row(table, "LOW").pm25_exceed_hours_24h == 1.0             # the 07:00 spike counts in 24 h


# ------------------------------- edge cases ----------------------------------
def test_ratios_and_missing_history_edge_cases():
    hours, t = 240, 7 * 24 + 16
    speed = np.full(hours, 3.0)
    speed[t - 23:t - 14] = 0.5                                 # 9 calm hours
    speed[t - 14:t - 8] = np.nan                               # 6 missing hours -> 18 valid, 9 calm
    hourly = make_hourly({
        "ZERO": {"pm25": 20.0, "pm10": 0.0, "rh": 50.0},
        "CAP": {"pm25": 50.0, "pm10": 10.0, "rh": 80.0},
        "FLAT0": {"pm25": 0.0, "pm10": 5.0},
        "EMPTY": {},
        "WIND": {"wind_speed": speed, "rainfall": 0.5},
    }, hours=hours)
    daily = make_daily(["ZERO", "CAP", "FLAT0", "EMPTY", "WIND"], ["2030-01-08"])
    table = fp.build_feature_table(daily, hourly, groups=["G3", "G6", "G7"])
    assert np.isnan(one_row(table, "ZERO").pm25_pm10_ratio)               # zero denominator
    assert one_row(table, "CAP").pm25_pm10_ratio == fp.RATIO_CAP          # 5.0 capped at 2.0
    assert one_row(table, "CAP").pm25_x_rh == pytest.approx(40.0)
    assert np.isnan(one_row(table, "FLAT0").pm25_peak_to_mean)            # 0 / 0
    empty = one_row(table, "EMPTY")
    for name in fp.FEATURE_GROUPS["G3"] + fp.FEATURE_GROUPS["G6"] + fp.FEATURE_GROUPS["G7"]:
        assert np.isnan(empty[name]), name                                # all-missing history stays NaN, not 0
    wind = one_row(table, "WIND")
    assert wind.calm_wind_ratio_24h == pytest.approx(9 / 18)              # denominator = valid hours
    assert wind.rainfall_sum_24h == pytest.approx(12.0)
    assert len(table) == len(daily)                                       # no sample is dropped


def test_wind_direction_encoding_is_cyclical():
    hourly = make_hourly({"N0": {"wind_direction": 0.0, "wind_speed": 2.0},
                          "N360": {"wind_direction": 360.0, "wind_speed": 2.0},
                          "E": {"wind_direction": 90.0, "wind_speed": 2.0}})
    table = fp.build_feature_table(make_daily(["N0", "N360", "E"], ["2030-01-08"]), hourly, groups=["G4", "G4x"])
    n0, n360, east = (one_row(table, s) for s in ("N0", "N360", "E"))
    for name in fp.FEATURE_GROUPS["G4"] + fp.CANDIDATE_GROUPS["G4x"]:
        assert n0[name] == pytest.approx(n360[name], abs=1e-12)           # 0 deg and 360 deg coincide
    assert (n0.wind_direction_sin, n0.wind_direction_cos) == pytest.approx((0.0, 1.0), abs=1e-12)
    assert (east.wind_from_east, east.wind_from_north) == pytest.approx((2.0, 0.0), abs=1e-12)
    names = fp.compose_features(("G4",))
    assert "wind_direction" not in names and set(fp.FEATURE_GROUPS["G4"]) <= set(names)
    assert len(names) == 14                                               # 13 - 1 replaced + 2 added


# ------------------------------ spatial features ------------------------------
LINE = {"A": (24.0, 120.5), "B": (24.1, 120.5), "C": (24.2, 120.5), "D": (24.3, 120.5), "E": (24.9, 120.5)}


def test_nearest3_excludes_self_and_handles_missing_neighbours():
    values = {"A": 10.0, "B": 20.0, "C": 30.0, "D": 40.0, "E": 500.0}
    hourly = make_hourly({s: {"pm25": v} for s, v in values.items()})
    daily = make_daily(list(LINE), ["2030-01-08"])
    table = fp.build_feature_table(daily, hourly, make_stations(LINE), groups=["G5"])
    a = one_row(table, "A")
    assert a.nearest3_pm25_mean == pytest.approx(30.0)                    # B, C, D: A itself is not used
    assert a.nearest3_pm25_max == pytest.approx(40.0)
    assert a.nearest3_pm25_mean_24h == pytest.approx(30.0)
    assert a.neighbor_local_pm25_diff == pytest.approx(20.0)
    assert 20.0 < a.spatial_idw_pm25 < 30.0                               # dominated by the closest station B
    one_missing = make_hourly({s: {"pm25": (np.nan if s == "B" else v)} for s, v in values.items()})
    assert one_row(fp.build_feature_table(daily, one_missing, make_stations(LINE), groups=["G5"]),
                   "A").nearest3_pm25_mean == pytest.approx(35.0)
    two_missing = make_hourly({s: {"pm25": (np.nan if s in "BC" else v)} for s, v in values.items()})
    lonely = one_row(fp.build_feature_table(daily, two_missing, make_stations(LINE), groups=["G5"]), "A")
    assert np.isnan(lonely.nearest3_pm25_mean) and np.isnan(lonely.spatial_idw_pm25)


CROSS = {"MID": (24.0, 120.5), "NORTH": (24.5, 120.5), "SOUTH": (23.5, 120.5)}


@pytest.mark.parametrize("direction, speed, expected", [
    (0.0, 3.0, 80.0),        # wind FROM the north -> only the northern station is upwind
    (360.0, 3.0, 80.0),
    (180.0, 3.0, 20.0),      # wind FROM the south -> only the southern station is upwind
    (90.0, 3.0, np.nan),     # wind from the east: no station upwind, so no value (not zero)
    (0.0, 0.0, np.nan),      # calm: direction is undefined
    (np.nan, 3.0, np.nan),
])
def test_wind_aware_feature_points_upwind(direction, speed, expected):
    geo = fp.station_geometry(make_stations(CROSS))
    assert geo["bearing"].loc["MID", "NORTH"] == pytest.approx(0.0, abs=1e-6)
    assert geo["bearing"].loc["MID", "SOUTH"] == pytest.approx(180.0, abs=1e-6)
    hourly = make_hourly({"MID": {"pm25": 50.0, "wind_direction": direction, "wind_speed": speed},
                          "NORTH": {"pm25": 80.0}, "SOUTH": {"pm25": 20.0}})
    table = fp.build_feature_table(make_daily(list(CROSS), ["2030-01-08"]), hourly, make_stations(CROSS), groups=["G5w"])
    mid = one_row(table, "MID")
    if np.isnan(expected):
        assert np.isnan(mid.wind_aware_upwind_pm25) and np.isnan(mid.upwind_local_pm25_diff)
    else:
        assert mid.wind_aware_upwind_pm25 == pytest.approx(expected)
        assert mid.upwind_local_pm25_diff == pytest.approx(expected - 50.0)


def test_bearing_and_distance_geometry():
    geo = fp.station_geometry(make_stations({"O": (24.0, 120.5), "E": (24.0, 121.0), "N": (25.0, 120.5)}))
    assert geo["bearing"].loc["O", "E"] == pytest.approx(90.0, abs=0.2)
    assert geo["bearing"].loc["E", "O"] == pytest.approx(270.0, abs=0.2)
    assert geo["distance"].loc["O", "N"] == pytest.approx(111.2, abs=0.2)  # one degree of latitude
    assert geo["distance"].loc["O", "O"] == 0.0


def test_station_coordinates_come_from_the_metadata_only():
    hourly = make_hourly({s: {"pm25": 10.0} for s in LINE})
    table = fp.build_feature_table(make_daily(list(LINE), ["2030-01-08", "2030-01-09"]), hourly, make_stations(LINE), groups=["G5s"])
    for site, (lat, lon) in LINE.items():
        rows = table[table.site_id == site]
        assert (rows.station_latitude == lat).all() and (rows.station_longitude == lon).all()


# --------------------------- real data: alignment ----------------------------
@pytest.fixture(scope="module")
def real():
    daily, hourly = load_daily_data(), load_hourly_data()
    return dict(daily=daily, hourly=hourly, table=fp.build_feature_table(daily, hourly))


def test_table_is_aligned_with_p1(real):
    daily, table = real["daily"], real["table"]
    assert len(table) == 16499 and table.row_id.is_unique
    assert table.row_id.tolist() == daily.row_id.tolist()
    assert fp.TARGET not in table.columns
    pd.testing.assert_frame_equal(table[SET_A], daily[SET_A])             # raw columns untouched
    assert len(SET_A) == 13
    assert [(len(a), len(b)) for a, b in get_cv_splits(table)] == FOLD_SIZES
    assert set(fp.ENGINEERED) <= set(table.columns) and len(set(fp.ENGINEERED)) == len(fp.ENGINEERED)


def test_fold_interface_and_feature_sets(real):
    manifest = fp.feature_manifest(real["table"])
    set_c = fp.set_c_features()
    assert manifest.in_set_c.sum() == len(set_c) and manifest.in_set_a.sum() == 13
    assert manifest.feature.is_unique and set(manifest.feature) == set(SET_A) | set(fp.ENGINEERED)
    for fold, sizes in zip((1, 2, 3), FOLD_SIZES):
        for name, width in (("A", 13), ("B", fp.TOP_K), ("C", len(set_c))):
            X_train, X_val, y_train, y_val, names = fp.get_fold_data(fold, name, table=real["table"])
            assert (len(X_train), len(X_val)) == sizes == (len(y_train), len(y_val))
            assert X_train.shape[1] == X_val.shape[1] == len(names) == width
            assert list(X_train.columns) == names and X_train.index.name == "row_id"
            assert not set(names) & ({fp.TARGET} | set(fp.META))
            assert X_train.index.equals(y_train.index) and not set(X_train.index) & set(X_val.index)
            assert set(y_train.unique()) <= {0, 1}
        assert set(fp.get_fold_data(fold, "B", table=real["table"])[4]) <= set(SET_A)
    with pytest.raises(ValueError):
        fp.get_fold_data(1, ["pm25", "target"], table=real["table"])


def test_set_b_ranking_uses_training_rows_only(real):
    """Scrambling every validation row must not change what Set B selects."""
    table = real["table"]
    _, val_idx = get_cv_splits(table)[0]
    scrambled = table.copy()
    rng = np.random.default_rng(0)
    for name in SET_A:
        scrambled.iloc[val_idx, scrambled.columns.get_loc(name)] = rng.permutation(table[name].to_numpy()[val_idx])
    before = fp.get_fold_data(1, "B", table=table, return_info=True)
    after = fp.get_fold_data(1, "B", table=scrambled, return_info=True)
    assert before[4] == after[4]
    pd.testing.assert_series_equal(before[5]["ranking"], after[5]["ranking"])


def test_features_match_p1_get_history(real):
    """Independent recomputation with P1's own window helper for 40 random samples."""
    daily, hourly, table = real["daily"], real["hourly"], real["table"].set_index("row_id")
    for _, row in daily.sample(40, random_state=7).iterrows():
        got = table.loc[row.row_id]
        day = get_history(hourly, row, hours=24).pm25
        if day.notna().sum() >= 18:
            assert got.pm25_mean_24h == pytest.approx(day.mean())
            assert got.pm25_max_24h == pytest.approx(day.max())
            assert got.pm25_exceed_hours_24h == (day >= fp.THRESHOLD).sum()
        else:
            assert np.isnan(got.pm25_mean_24h)
        daytime = get_history(hourly, row, hours=9)
        assert daytime.timestamp.dt.hour.tolist() == list(range(8, 17))
        if daytime.pm25.notna().sum() >= 8:
            assert got.pm25_daytime_max == pytest.approx(daytime.pm25.max())
        else:
            assert np.isnan(got.pm25_daytime_max)


# --------------------------- real data: leakage ------------------------------
@pytest.mark.parametrize("cut", ["2021-03-10 16:00", "2022-11-20 16:00", "2024-01-15 16:00"])
def test_observations_after_the_cutoff_never_change_a_feature(real, cut):
    """Replace everything after ``cut`` by noise: rows with cutoff <= cut must stay identical."""
    cut = pd.Timestamp(cut)
    hourly, daily, table = real["hourly"], real["daily"], real["table"]
    noisy = hourly.copy()
    later = noisy.timestamp > cut
    rng = np.random.default_rng(1)
    for name in OBS:
        noisy.loc[later, name] = rng.uniform(0, 300, later.sum())
    changed = fp.build_feature_table(daily, noisy)
    past = (daily.feature_cutoff <= cut).to_numpy()
    assert past.sum() > 0 and (~past).sum() > 0
    pd.testing.assert_frame_equal(changed.loc[past, fp.ENGINEERED], table.loc[past, fp.ENGINEERED])
    future = changed.loc[~past, fp.ENGINEERED].to_numpy() != table.loc[~past, fp.ENGINEERED].to_numpy()
    assert future.mean() > 0.5                                            # the perturbation really was applied


def test_dev_features_do_not_depend_on_2025_data(real):
    with_test = fp.build_feature_table(real["daily"], load_hourly_data(include_test=True))
    pd.testing.assert_frame_equal(with_test, real["table"])


def test_local_features_never_use_another_station(real):
    hourly, daily, table = real["hourly"], real["daily"], real["table"]
    other = hourly.copy()
    hit = other.site_id == "桃園"
    other.loc[hit, OBS] = other.loc[hit, OBS] * 3 + 7
    changed = fp.build_feature_table(daily, other)
    local = [f for g in LOCAL_GROUPS for f in fp.ALL_GROUPS[g]]
    rest = (daily.site_id != "桃園").to_numpy()
    pd.testing.assert_frame_equal(changed.loc[rest, local], table.loc[rest, local])
    spatial = [f for g in SPATIAL_GROUPS for f in fp.ALL_GROUPS[g]]
    hsinchu = (daily.site_id == "新竹").to_numpy()                          # 桃園 is one of its 3 nearest
    assert (changed.loc[hsinchu, spatial].to_numpy() != table.loc[hsinchu, spatial].to_numpy()).any()


def test_saved_table_equals_a_fresh_build(real):
    path = fp.FEATURE_DIR / "feature_table_dev.csv"
    if not path.exists():
        pytest.skip("feature_table_dev.csv has not been written yet (run P2_02 first)")
    saved = pd.read_csv(path, parse_dates=["target_date", "prediction_date", "feature_cutoff"])
    assert fp.TARGET not in saved.columns
    pd.testing.assert_frame_equal(saved[real["table"].columns], real["table"], check_exact=False, rtol=1e-12)


def test_final_split_shapes_without_reading_holdout_labels():
    X_train, X_test, y_train, _, names = fp.get_fold_data("final", "C")
    assert (len(X_train), len(X_test)) == (16480, 4108)
    assert X_train.index.str[:4].astype(int).max() <= 2024 and (X_test.index.str[:4] == "2025").all()
    assert list(X_test.columns) == names == fp.set_c_features()
