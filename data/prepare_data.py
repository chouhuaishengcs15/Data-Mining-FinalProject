from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd
import py7zr

from .load_data import OBS, ROOT, SET_A
from .make_split import MONTHS, TEST_YEAR

FIELDS = dict(zip("PM2.5 PM10 O3 NO2 SO2 CO WIND_SPEED WIND_DIREC AMB_TEMP RH RAINFALL".split(), OBS))
HOURS = [f"{h:02}" for h in range(24)]


def read_year(source, year, sites):
    with TemporaryDirectory() as folder:
        if year == 2024:
            archive = py7zr.SevenZipFile(source / "全部_2024.7z")
        else:
            archive = ZipFile(source / f"全部_{year}.zip")
        with archive:
            archive.extractall(folder)
        files = {p.stem.split("_")[0]: p for p in Path(folder).rglob("*.csv")}
        tables = [pd.read_csv(files[s], dtype=str, usecols=["測站", "日期", "測項"] + HOURS)
                  for s in sites]
    raw = pd.concat(tables, ignore_index=True)
    raw = raw[raw.測項.isin(FIELDS)].drop_duplicates()
    raw = raw.set_index(["測站", "日期", "測項"])[HOURS]
    if raw.index.has_duplicates:
        raise ValueError(f"Conflicting duplicate observations in {year}")
    wide = raw.stack(future_stack=True).unstack("測項").rename(columns=FIELDS)
    station, date, hour = wide.index.to_frame(index=False).values.T
    timestamp = pd.to_datetime(date) + pd.to_timedelta(hour.astype(int), unit="h")
    wide.index = pd.MultiIndex.from_arrays([station, timestamp], names=["site_id", "timestamp"])
    wide["rainfall"] = wide.rainfall.replace("NR", "0")
    wide = wide[OBS].apply(pd.to_numeric, errors="coerce")
    for field in set(OBS) - {"temperature"}:
        wide.loc[wide[field] < 0, field] = None
    wide.loc[wide.rh > 100, "rh"] = None
    wide.loc[wide.wind_direction > 360, "wind_direction"] = None
    times = pd.date_range(f"{year}-01-01", f"{year+1}-01-01", freq="h", inclusive="left")
    grid = pd.MultiIndex.from_product([sites, times], names=wide.index.names)
    return wide.reindex(grid).reset_index()


def make_daily(hourly):
    time = hourly.timestamp.dt
    mask = time.month.isin(MONTHS) & time.hour.between(8, 16)
    window = hourly.loc[mask, ["site_id", "timestamp", "pm25"]].copy()
    window["target_date"] = window.timestamp.dt.normalize()
    labels = window.groupby(["target_date", "site_id"]).pm25.agg(["count", "max"]).reset_index()
    labels["prediction_date"] = labels.target_date - pd.Timedelta(days=1)
    labels["feature_cutoff"] = labels.prediction_date + pd.Timedelta(hours=16)
    inputs = hourly[time.hour == 16].rename(columns={"timestamp": "feature_cutoff"})
    daily = labels[labels["count"] >= 8].merge(inputs, on=["site_id", "feature_cutoff"], validate="1:1")
    daily["target"] = (daily.pop("max") >= 30.5).astype("int8")
    daily["month"] = daily.target_date.dt.month
    daily["weekday"] = daily.target_date.dt.weekday
    daily["row_id"] = daily.target_date.dt.strftime("%Y%m%d") + "_" + daily.site_id
    return daily.sort_values(["target_date", "site_id"]).reset_index(drop=True)


def build(source):
    sites = pd.read_csv(ROOT / "stations.csv").site_id.tolist()
    hourly = pd.concat([read_year(source, y, sites) for y in
                        range(2021, TEST_YEAR + 1)], ignore_index=True)
    daily = make_daily(hourly)
    dev = daily[daily.target_date.dt.year < TEST_YEAR]
    print(dev.groupby(dev.target_date.dt.year).target.agg(["size", "sum", "mean"]))
    print(dev[dev["count"] == 9].target.agg(["size", "sum", "mean"]))
    daily = daily.drop(columns="count")
    stats = dev[SET_A + ["target"]].describe().T
    stats["missing_rate"] = dev[stats.index].isna().mean()
    stats.to_csv(ROOT / "summary_statistics.csv", index_label="field", encoding="utf-8-sig")
    hourly.to_csv(ROOT / "hourly_clean.csv", index=False, encoding="utf-8-sig")
    daily.to_csv(ROOT / "daily_base.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    build(ROOT.parent / "raw")
