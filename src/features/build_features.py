"""Reusable feature engineering pipeline for retail demand forecasting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    FEATURE_DATA_PATH,
    GROUP_COLS,
    LAG_DAYS,
    PROCESSED_DATA_PATH,
    ROLLING_WINDOWS,
)

CATEGORICAL_COLS = ["family", "city", "state", "type"]

BASE_NUMERIC_COLS = [
    "store_nbr",
    "cluster",
    "onpromotion",
    "onpromotion_flag",
    "dcoilwtico",
    "is_holiday",
    "year",
    "month",
    "day",
    "day_of_week",
    "week_of_year",
    "is_weekend",
    "day_of_year_sin",
    "day_of_year_cos",
    "sales_lag_1",
    "sales_lag_7",
    "sales_lag_14",
    "sales_lag_28",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_28",
]


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract deterministic calendar and cyclical seasonality features from date."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["year"] = out["date"].dt.year
    out["month"] = out["date"].dt.month
    out["day"] = out["date"].dt.day
    out["day_of_week"] = out["date"].dt.dayofweek
    out["week_of_year"] = out["date"].dt.isocalendar().week.astype(int)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)

    day_of_year = out["date"].dt.dayofyear
    out["day_of_year_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    out["day_of_year_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    return out


def add_promotion_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean promotion counts and create binary promotion indicator."""
    out = df.copy()
    out["onpromotion"] = out["onpromotion"].fillna(0).astype(float)
    out["onpromotion_flag"] = (out["onpromotion"] > 0).astype(int)
    return out


def add_lag_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute leakage-free lag and shifted rolling mean features per (store_nbr, family)."""
    out = df.sort_values(["store_nbr", "family", "date"]).copy()
    grouped = out.groupby(GROUP_COLS)["sales"]

    for lag in LAG_DAYS:
        out[f"sales_lag_{lag}"] = grouped.shift(lag)

    for window in ROLLING_WINDOWS:
        out[f"rolling_mean_{window}"] = grouped.transform(
            lambda s: s.shift(1).rolling(window=window, min_periods=1).mean()
        )

    return out


def encode_features(
    df: pd.DataFrame, feature_columns: list[str] | None = None
) -> tuple[pd.DataFrame, list[str]]:
    """One-hot encode categorical columns and align to feature_columns if provided."""
    family_col = df["family"].copy() if "family" in df.columns else None
    encoded = pd.get_dummies(
        df,
        columns=[c for c in CATEGORICAL_COLS if c in df.columns],
        dtype=float,
    )
    if family_col is not None:
        encoded["family"] = family_col

    if feature_columns is None:
        dummy_cols = sorted(
            c
            for c in encoded.columns
            if any(c.startswith(f"{cat}_") for cat in CATEGORICAL_COLS)
        )
        feature_columns = BASE_NUMERIC_COLS + dummy_cols

    for col in feature_columns:
        if col not in encoded.columns:
            encoded[col] = 0.0

    return encoded, feature_columns


def build_features(
    df: pd.DataFrame | None = None,
    input_path: Path = PROCESSED_DATA_PATH,
    output_path: Path = FEATURE_DATA_PATH,
    save: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Run full feature engineering pipeline and optionally persist to parquet."""
    if df is None:
        df = pd.read_parquet(input_path)

    df = add_calendar_features(df)
    df = add_promotion_features(df)
    df = add_lag_and_rolling_features(df)

    # Drop initial rows where max lag is unavailable so all models train on complete rows
    df = df.dropna(subset=[f"sales_lag_{max(LAG_DAYS)}"]).reset_index(drop=True)
    df, feature_columns = encode_features(df)

    if save:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, index=False)
        print(
            f"Saved featured dataset ({len(df)} rows, {len(feature_columns)} features) to {output_path}"
        )

    return df, feature_columns


if __name__ == "__main__":
    build_features()
