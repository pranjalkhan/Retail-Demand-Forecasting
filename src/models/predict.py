"""Inference and multi-step recursive forecasting utilities."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import BEST_MODEL_PATH, MODEL_METADATA_PATH, PROCESSED_DATA_PATH
from src.features.build_features import (
    add_calendar_features,
    add_promotion_features,
    encode_features,
)


def load_model_and_metadata(
    model_path: Path = BEST_MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
) -> tuple[object, dict]:
    """Load persisted model and its feature/store metadata."""
    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return model, metadata


def compute_inventory_recommendation(
    forecast_values: list[float],
    lead_time_days: int = 3,
    service_level_z: float = 1.65,
) -> dict[str, float]:
    """Convert daily demand forecast into safety stock and suggested reorder quantity."""
    arr = np.asarray(forecast_values, dtype=float)
    avg_daily = float(np.mean(arr))
    std_daily = float(np.std(arr))
    safety_stock = float(round(service_level_z * std_daily * np.sqrt(lead_time_days), 2))
    total_horizon_demand = float(round(np.sum(arr), 2))
    recommended_stock = float(round(total_horizon_demand + safety_stock, 2))
    return {
        "avg_daily_demand": round(avg_daily, 2),
        "total_horizon_demand": total_horizon_demand,
        "safety_stock": safety_stock,
        "recommended_stock": recommended_stock,
    }


def forecast_horizon(
    store_nbr: int,
    family: str,
    horizon: int = 7,
    onpromotion: int = 0,
    is_holiday_dates: set[str] | None = None,
    dcoilwtico: float | None = None,
    history_df: pd.DataFrame | None = None,
    model: object | None = None,
    metadata: dict | None = None,
) -> pd.DataFrame:
    """Generate a multi-day recursive forecast updating lag and rolling features daily."""
    if model is None or metadata is None:
        model, metadata = load_model_and_metadata()

    if history_df is None:
        history_df = pd.read_parquet(PROCESSED_DATA_PATH)

    series_df = history_df[
        (history_df["store_nbr"] == store_nbr) & (history_df["family"] == family)
    ].sort_values("date")

    if series_df.empty:
        raise ValueError(f"No historical data found for store={store_nbr}, family={family}")

    store_info = metadata["stores"].get(str(store_nbr))
    if store_info is None:
        raise ValueError(f"Unknown store_nbr={store_nbr}")

    oil_val = (
        float(dcoilwtico)
        if dcoilwtico is not None
        else float(metadata.get("default_oil_price", 65.0))
    )
    holiday_dates = is_holiday_dates or set()
    feature_columns = metadata["feature_columns"]

    # Keep the last 28+ days of sales to compute lags and rolling means recursively
    sales_history = series_df["sales"].tail(35).tolist()
    last_date = pd.to_datetime(series_df["date"].max())

    predictions = []
    for step in range(1, horizon + 1):
        forecast_date = last_date + pd.Timedelta(days=step)
        date_str = forecast_date.strftime("%Y-%m-%d")

        row = pd.DataFrame(
            [
                {
                    "date": forecast_date,
                    "store_nbr": store_nbr,
                    "family": family,
                    "city": store_info["city"],
                    "state": store_info["state"],
                    "type": store_info["type"],
                    "cluster": store_info["cluster"],
                    "onpromotion": onpromotion,
                    "dcoilwtico": oil_val,
                    "is_holiday": 1 if date_str in holiday_dates else 0,
                    "sales_lag_1": sales_history[-1],
                    "sales_lag_7": sales_history[-7] if len(sales_history) >= 7 else sales_history[0],
                    "sales_lag_14": sales_history[-14] if len(sales_history) >= 14 else sales_history[0],
                    "sales_lag_28": sales_history[-28] if len(sales_history) >= 28 else sales_history[0],
                    "rolling_mean_7": float(np.mean(sales_history[-7:])),
                    "rolling_mean_14": float(np.mean(sales_history[-14:])),
                    "rolling_mean_28": float(np.mean(sales_history[-28:])),
                }
            ]
        )
        row = add_calendar_features(row)
        row = add_promotion_features(row)
        encoded_row, _ = encode_features(row, feature_columns=feature_columns)

        pred = max(0.0, float(model.predict(encoded_row[feature_columns])[0]))
        sales_history.append(pred)

        predictions.append(
            {
                "date": date_str,
                "store_nbr": store_nbr,
                "family": family,
                "predicted_sales": round(pred, 2),
            }
        )

    return pd.DataFrame(predictions)
