"""End-to-end tests for data prep, feature engineering, forecasting, and FastAPI."""

from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from api.main import app
from src.data.generate_sample_data import generate_dataset
from src.data.preprocessing import preprocess_data
from src.evaluation.evaluate import compute_metrics, time_based_split
from src.features.build_features import build_features
from src.models.predict import compute_inventory_recommendation, forecast_horizon


def test_data_generation_and_preprocessing(tmp_path):
    raw_dir = tmp_path / "raw"
    proc_path = tmp_path / "processed" / "merged.parquet"
    generate_dataset(output_dir=raw_dir, start_date="2025-01-01", end_date="2025-03-15")
    df = preprocess_data(raw_dir=raw_dir, output_path=proc_path, save=True)

    assert proc_path.exists()
    assert not df.empty
    assert df["dcoilwtico"].isna().sum() == 0
    assert df["is_holiday"].isin([0, 1]).all()


def test_feature_engineering_no_leakage(tmp_path):
    raw_dir = tmp_path / "raw"
    proc_path = tmp_path / "processed" / "merged.parquet"
    feat_path = tmp_path / "processed" / "featured.parquet"
    generate_dataset(output_dir=raw_dir, start_date="2025-01-01", end_date="2025-03-15")
    proc_df = preprocess_data(raw_dir=raw_dir, output_path=proc_path, save=False)
    feat_df, feature_cols = build_features(proc_df, output_path=feat_path, save=False)

    assert len(feature_cols) > 15
    assert not feat_df[feature_cols].isna().any().any()

    # Verify lag_1 equals previous day's sales for a single (store, family)
    sub = feat_df[(feat_df["store_nbr"] == 1) & (feat_df["family"] == "GROCERY I")].sort_values("date")
    assert sub["sales_lag_1"].iloc[1] == sub["sales"].iloc[0]


def test_time_based_split_and_metrics():
    dates = pd.date_range("2025-01-01", periods=60, freq="D")
    df = pd.DataFrame(
        {
            "date": dates,
            "store_nbr": 1,
            "family": "GROCERY I",
            "sales": range(60),
        }
    )
    train_df, val_df, test_df = time_based_split(df, val_days=10, test_days=10)
    assert train_df["date"].max() < val_df["date"].min()
    assert val_df["date"].max() < test_df["date"].min()

    metrics = compute_metrics([10, 20, 30], [12, 18, 33])
    assert metrics["mae"] > 0
    assert metrics["rmse"] >= metrics["mae"]
    assert metrics["rmsle"] >= 0


def test_inventory_recommendation():
    inv = compute_inventory_recommendation([100.0, 120.0, 110.0], lead_time_days=3)
    assert inv["total_horizon_demand"] == 330.0
    assert inv["safety_stock"] > 0
    assert inv["recommended_stock"] > inv["total_horizon_demand"]


def test_api_endpoints_and_recursive_forecast():
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "healthy"

        meta_resp = client.get("/metadata")
        assert meta_resp.status_code == 200
        meta = meta_resp.json()
        assert len(meta["stores"]) > 0
        assert len(meta["families"]) > 0

        forecast_resp = client.post(
            "/forecast",
            json={
                "store_nbr": meta["stores"][0],
                "family": meta["families"][0],
                "horizon": 7,
                "onpromotion": 2,
            },
        )
        assert forecast_resp.status_code == 200
        payload = forecast_resp.json()
        assert len(payload["forecast"]) == 7
        assert all(row["predicted_sales"] >= 0 for row in payload["forecast"])

        predict_resp = client.post(
            "/predict",
            json={
                "date": "2025-07-01",
                "store_nbr": meta["stores"][0],
                "family": meta["families"][0],
                "onpromotion": 1,
                "is_holiday": 0,
                "sales_lag_1": 150.0,
                "sales_lag_7": 145.0,
                "sales_lag_14": 140.0,
                "sales_lag_28": 135.0,
                "rolling_mean_7": 148.0,
                "rolling_mean_14": 144.0,
                "rolling_mean_28": 140.0,
            },
        )
        assert predict_resp.status_code == 200
        assert predict_resp.json()["predicted_sales"] >= 0
