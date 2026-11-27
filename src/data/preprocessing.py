"""Data loading, cleaning, holiday resolution, and merging pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import PROCESSED_DATA_PATH, RAW_DATA_DIR


def load_raw_tables(raw_dir: Path = RAW_DATA_DIR) -> dict[str, pd.DataFrame]:
    """Load all raw CSV tables from raw_dir."""
    tables = {
        "train": pd.read_csv(raw_dir / "train.csv"),
        "stores": pd.read_csv(raw_dir / "stores.csv"),
        "oil": pd.read_csv(raw_dir / "oil.csv"),
        "holidays": pd.read_csv(raw_dir / "holidays_events.csv"),
        "transactions": pd.read_csv(raw_dir / "transactions.csv"),
    }
    test_path = raw_dir / "test.csv"
    if test_path.exists():
        tables["test"] = pd.read_csv(test_path)
    return tables


def clean_oil(oil: pd.DataFrame) -> pd.DataFrame:
    """Sort oil prices by date and interpolate missing values without leakage."""
    oil = oil.copy()
    oil["date"] = pd.to_datetime(oil["date"])
    oil = oil.sort_values("date").drop_duplicates(subset=["date"])
    full_dates = pd.DataFrame(
        {"date": pd.date_range(oil["date"].min(), oil["date"].max(), freq="D")}
    )
    oil = full_dates.merge(oil, on="date", how="left")
    oil["dcoilwtico"] = oil["dcoilwtico"].interpolate(method="linear").bfill().ffill()
    return oil


def build_holiday_flags(
    holidays: pd.DataFrame, stores: pd.DataFrame
) -> pd.DataFrame:
    """Resolve national, regional, and local holidays per (date, store_nbr).

    Excludes transferred holidays (where transferred == True) and non-holiday Work Day
    events unless they are actual holidays/transfers.
    """
    hol = holidays.copy()
    hol["date"] = pd.to_datetime(hol["date"])
    active = hol[(hol["transferred"] == False) & (hol["type"] != "Work Day")].copy()  # noqa: E712

    national = (
        active[active["locale"] == "National"][["date"]]
        .drop_duplicates()
        .assign(is_national_holiday=1)
    )
    regional = (
        active[active["locale"] == "Regional"][["date", "locale_name"]]
        .drop_duplicates()
        .rename(columns={"locale_name": "state"})
        .assign(is_regional_holiday=1)
    )
    local = (
        active[active["locale"] == "Local"][["date", "locale_name"]]
        .drop_duplicates()
        .rename(columns={"locale_name": "city"})
        .assign(is_local_holiday=1)
    )

    store_dates = (
        active[["date"]]
        .drop_duplicates()
        .merge(stores[["store_nbr", "city", "state"]], how="cross")
    )
    store_dates = store_dates.merge(national, on="date", how="left")
    store_dates = store_dates.merge(regional, on=["date", "state"], how="left")
    store_dates = store_dates.merge(local, on=["date", "city"], how="left")

    for col in ["is_national_holiday", "is_regional_holiday", "is_local_holiday"]:
        store_dates[col] = store_dates[col].fillna(0).astype(int)

    store_dates["is_holiday"] = (
        (store_dates["is_national_holiday"] == 1)
        | (store_dates["is_regional_holiday"] == 1)
        | (store_dates["is_local_holiday"] == 1)
    ).astype(int)

    return store_dates[["date", "store_nbr", "is_holiday"]].drop_duplicates()


def preprocess_data(
    raw_dir: Path = RAW_DATA_DIR,
    output_path: Path = PROCESSED_DATA_PATH,
    save: bool = True,
) -> pd.DataFrame:
    """Clean, merge, and sort the retail sales dataset."""
    tables = load_raw_tables(raw_dir)
    train = tables["train"].copy()
    stores = tables["stores"].copy()
    oil = clean_oil(tables["oil"])
    holiday_flags = build_holiday_flags(tables["holidays"], stores)
    transactions = tables["transactions"].copy()

    train["date"] = pd.to_datetime(train["date"])
    transactions["date"] = pd.to_datetime(transactions["date"])

    # Drop duplicate (date, store_nbr, family) if any exist
    train = train.drop_duplicates(subset=["date", "store_nbr", "family"])

    df = train.merge(stores, on="store_nbr", how="left")
    df = df.merge(oil, on="date", how="left")
    df = df.merge(transactions, on=["date", "store_nbr"], how="left")
    df = df.merge(holiday_flags, on=["date", "store_nbr"], how="left")

    df["is_holiday"] = df["is_holiday"].fillna(0).astype(int)
    df["onpromotion"] = df["onpromotion"].fillna(0)
    df["dcoilwtico"] = df["dcoilwtico"].ffill().bfill()
    df["transactions"] = (
        df.groupby("store_nbr")["transactions"]
        .transform(lambda s: s.ffill().bfill())
        .fillna(0)
    )

    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)

    if save:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, index=False)
        print(f"Saved processed dataset ({len(df)} rows) to {output_path}")

    return df


if __name__ == "__main__":
    preprocess_data()
