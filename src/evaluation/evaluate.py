"""Forecasting evaluation metrics and time-based dataset splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_squared_log_error,
)

from src.config import TEST_DAYS, VAL_DAYS


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate MAE, RMSE, and RMSLE with non-negative clipping for predictions."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.maximum(np.asarray(y_pred, dtype=float), 0.0)

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))
    rmsle = float(
        np.sqrt(
            mean_squared_log_error(
                np.maximum(y_true_arr, 0.0),
                y_pred_arr,
            )
        )
    )
    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "rmsle": round(rmsle, 4)}


def time_based_split(
    df: pd.DataFrame,
    val_days: int = VAL_DAYS,
    test_days: int = TEST_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split time-series data chronologically into train, validation, and test sets."""
    df = df.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)
    unique_dates = np.sort(df["date"].unique())

    if len(unique_dates) <= val_days + test_days:
        raise ValueError(
            f"Not enough unique dates ({len(unique_dates)}) for "
            f"val_days={val_days} and test_days={test_days}."
        )

    test_start = unique_dates[-test_days]
    val_start = unique_dates[-(test_days + val_days)]

    train_df = df[df["date"] < val_start].copy()
    val_df = df[(df["date"] >= val_start) & (df["date"] < test_start)].copy()
    test_df = df[df["date"] >= test_start].copy()
    return train_df, val_df, test_df
