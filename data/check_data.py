"""Check station-hour data, label alignment and shared time splits."""
import pandas as pd

from .load_data import DATES, OBS, ROOT, load_daily_data, load_hourly_data
from .make_split import FOLDS, MONTHS, SPLITS, TEST_YEAR, get_cv_splits, get_train_test_split
from .prepare_data import make_daily


def check():
    hourly = load_hourly_data(include_test=True)
    daily = load_daily_data(include_test=True)
    sites = pd.read_csv(ROOT / "stations.csv").site_id
    assert sites.is_unique and set(sites) == set(hourly.site_id)
    assert not hourly.duplicated(["site_id", "timestamp"]).any()
    assert hourly.groupby("site_id").size().eq(1826 * 24).all()
    assert daily.target_date.dt.month.isin(MONTHS).all()
    assert daily.target.isin([0, 1]).all()
    assert daily.feature_cutoff.eq(daily.target_date - pd.Timedelta(hours=8)).all()
    assert daily[OBS].notna().any().all()
    rebuilt = make_daily(hourly).drop(columns="count")
    pd.testing.assert_frame_equal(daily, rebuilt, check_dtype=False)
    dev = load_daily_data()
    test = pd.read_csv(SPLITS / "test.csv", parse_dates=DATES)
    assert dev.target_date.dt.year.lt(TEST_YEAR).all()
    assert test.target_date.dt.year.eq(TEST_YEAR).all()
    pd.testing.assert_frame_equal(daily, pd.concat([dev, test], ignore_index=True))
    stats = pd.read_csv(SPLITS / "stats.csv").set_index("year")
    splits = get_cv_splits(dev) + [get_train_test_split(daily)]
    for year, (train, valid) in zip([*FOLDS, TEST_YEAR], splits, strict=True):
        evaluated = daily.iloc[valid]
        assert evaluated.target_date.dt.year.eq(year).all()
        assert len(valid) == daily.target_date.dt.year.eq(year).sum()
        boundary = evaluated.prediction_date.min()
        assert daily.iloc[train].target_date.lt(boundary).all()
        assert len(train) == daily.target_date.lt(boundary).sum()
        assert (len(train), len(valid)) == tuple(stats.loc[year, ["train_count", "eval_count"]])
        print(year, len(train), len(valid))
    print("Checks passed:", len(hourly), "hourly rows,", len(daily), "daily rows")


if __name__ == "__main__":
    check()
