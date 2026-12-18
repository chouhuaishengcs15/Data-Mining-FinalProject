from pathlib import Path

import pandas as pd

from .make_split import TEST_YEAR, SPLITS

ROOT = Path(__file__).parent / "processed"
OBS = "pm25 pm10 o3 no2 so2 co wind_speed wind_direction temperature rh rainfall".split()
SET_A = OBS + ["month", "weekday"]


DATES = ["prediction_date", "target_date", "feature_cutoff"]


def load_daily_data(*, include_test=False):
    path = ROOT / "daily_base.csv" if include_test else SPLITS / "train.csv"
    return pd.read_csv(path, parse_dates=DATES)


def load_hourly_data(*, include_test=False):
    hourly = pd.read_csv(ROOT / "hourly_clean.csv", parse_dates=["timestamp"])
    if include_test:
        return hourly
    return hourly[hourly.timestamp.dt.year < TEST_YEAR].reset_index(drop=True)


def get_history(hourly, row, hours=24):
    cutoff = row.prediction_date + pd.Timedelta(hours=16)
    if hours < 1 or cutoff != row.feature_cutoff:
        raise ValueError("Invalid history window or cutoff")
    start = cutoff - pd.Timedelta(hours=hours)
    mask = (hourly.site_id == row.site_id) & hourly.timestamp.between(start, cutoff, inclusive="right")
    return hourly.loc[mask].sort_values("timestamp")
