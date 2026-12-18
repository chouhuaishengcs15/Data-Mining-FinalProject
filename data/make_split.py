from pathlib import Path

import pandas as pd

SPLITS = Path(__file__).parent / "splits"
MONTHS = [1, 2, 3, 4, 10, 11, 12]
TEST_YEAR = 2025
FOLDS = {2022: "fold_1", 2023: "fold_2", 2024: "fold_3"}


def build():
    daily = pd.read_csv(SPLITS.parent / "processed/daily_base.csv", parse_dates=["target_date", "prediction_date"])
    years = daily.target_date.dt.year
    assignments = daily[["row_id", "target_date", "site_id"]].copy()
    stats = []
    for year, column in {**FOLDS, TEST_YEAR: "final"}.items():
        valid = years == year
        # Freeze training before the first prediction of this evaluation year.
        boundary = daily.loc[valid, "prediction_date"].min()
        train = (years < year) & (daily.target_date < boundary)
        assignments[column] = "unused"
        assignments.loc[train, column] = "train"
        assignments.loc[valid, column] = "test" if year == TEST_YEAR else "val"
        stats.append(dict(split=column, year=year, train_count=train.sum(),
                          eval_count=valid.sum(), eval_positive_rate=(
                              daily.loc[valid, "target"].mean() if year < TEST_YEAR else None)))
    SPLITS.mkdir(exist_ok=True)
    outputs = {"train": daily[years < TEST_YEAR], "test": daily[years == TEST_YEAR],
               "split": assignments, "stats": pd.DataFrame(stats)}
    for name, table in outputs.items():
        table.to_csv(SPLITS / f"{name}.csv", index=False, encoding="utf-8-sig")


def _indices(frame, columns):
    labels = pd.read_csv(SPLITS / "split.csv", index_col="row_id")
    if frame.row_id.duplicated().any() or not labels.index.is_unique:
        raise ValueError("Duplicate row_id")
    ordered = labels.loc[frame.row_id]
    result = []
    for column in columns:
        expected = labels[column].ne("unused").sum()
        if ordered[column].ne("unused").sum() != expected:
            raise ValueError(f"Missing samples for {column}")
        train = ordered[column].eq("train").to_numpy().nonzero()[0]
        valid = ordered[column].isin(["val", "test"]).to_numpy().nonzero()[0]
        result.append((train, valid))
    return result


def get_cv_splits(frame):
    return _indices(frame, FOLDS.values())


def get_train_test_split(frame):
    return _indices(frame, ["final"])[0]


if __name__ == "__main__":
    build()
