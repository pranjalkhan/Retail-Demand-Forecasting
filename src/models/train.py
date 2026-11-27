"""Train baseline and ML forecasting models with MLflow experiment tracking."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

from src.config import (
    BEST_MODEL_PATH,
    FEATURE_DATA_PATH,
    METRICS_REPORT_PATH,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_METADATA_PATH,
    PROCESSED_DATA_PATH,
    RAW_DATA_DIR,
    TEST_DAYS,
    VAL_DAYS,
)
from src.data.generate_sample_data import generate_dataset
from src.data.preprocessing import preprocess_data
from src.evaluation.evaluate import compute_metrics, time_based_split
from src.features.build_features import build_features


def train_and_evaluate(
    val_days: int = VAL_DAYS,
    test_days: int = TEST_DAYS,
    use_mlflow: bool = True,
) -> pd.DataFrame:
    """Run data prep -> feature engineering -> model training -> MLflow logging."""
    # Ensure data exists
    generate_dataset(RAW_DATA_DIR)
    processed_df = preprocess_data(RAW_DATA_DIR, PROCESSED_DATA_PATH, save=True)
    featured_df, feature_columns = build_features(
        processed_df, PROCESSED_DATA_PATH, FEATURE_DATA_PATH, save=True
    )

    train_df, val_df, test_df = time_based_split(
        featured_df, val_days=val_days, test_days=test_days
    )

    X_train, y_train = train_df[feature_columns], train_df["sales"].values
    X_val, y_val = val_df[feature_columns], val_df["sales"].values
    X_test, y_test = test_df[feature_columns], test_df["sales"].values

    if use_mlflow:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    results: list[dict] = []

    # 1. Naive Baseline (y_hat_t = y_{t-7})
    naive_val_pred = np.maximum(val_df["sales_lag_7"].values, 0.0)
    naive_test_pred = np.maximum(test_df["sales_lag_7"].values, 0.0)
    naive_val_metrics = compute_metrics(y_val, naive_val_pred)
    naive_test_metrics = compute_metrics(y_test, naive_test_pred)

    if use_mlflow:
        with mlflow.start_run(run_name="NaiveBaseline_Lag7"):
            mlflow.log_param("model", "NaiveBaseline")
            mlflow.log_param("lag", 7)
            mlflow.log_metrics({f"val_{k}": v for k, v in naive_val_metrics.items()})
            mlflow.log_metrics({f"test_{k}": v for k, v in naive_test_metrics.items()})

    results.append(
        {
            "model": "NaiveBaseline",
            **{f"val_{k}": v for k, v in naive_val_metrics.items()},
            **{f"test_{k}": v for k, v in naive_test_metrics.items()},
        }
    )

    # 2. Scikit-learn & XGBoost Models
    candidates = {
        "LinearRegression": (
            LinearRegression(),
            {"fit_intercept": True},
        ),
        "RandomForest": (
            RandomForestRegressor(
                n_estimators=150,
                max_depth=15,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            ),
            {"n_estimators": 150, "max_depth": 15, "min_samples_leaf": 2},
        ),
        "XGBoost": (
            XGBRegressor(
                n_estimators=400,
                learning_rate=0.05,
                max_depth=7,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="reg:squarederror",
                random_state=42,
                n_jobs=-1,
            ),
            {
                "n_estimators": 400,
                "learning_rate": 0.05,
                "max_depth": 7,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
            },
        ),
    }

    best_model_name = None
    best_model_obj = None
    best_val_rmse = float("inf")
    best_metrics: dict[str, float] = {}

    for name, (model, params) in candidates.items():
        model.fit(X_train, y_train)
        val_pred = np.maximum(model.predict(X_val), 0.0)
        test_pred = np.maximum(model.predict(X_test), 0.0)

        val_metrics = compute_metrics(y_val, val_pred)
        test_metrics = compute_metrics(y_test, test_pred)

        if use_mlflow:
            with mlflow.start_run(run_name=name):
                mlflow.log_param("model", name)
                mlflow.log_params(params)
                mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
                mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
                mlflow.sklearn.log_model(
                    model,
                    name="model",
                    serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
                )

        results.append(
            {
                "model": name,
                **{f"val_{k}": v for k, v in val_metrics.items()},
                **{f"test_{k}": v for k, v in test_metrics.items()},
            }
        )

        if val_metrics["rmse"] < best_val_rmse:
            best_val_rmse = val_metrics["rmse"]
            best_model_name = name
            best_model_obj = model
            best_metrics = test_metrics

    results_df = pd.DataFrame(results).sort_values("val_rmse").reset_index(drop=True)
    METRICS_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(METRICS_REPORT_PATH, index=False)

    # Save best model + metadata
    BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model_obj, BEST_MODEL_PATH)

    stores_lookup = (
        processed_df[["store_nbr", "city", "state", "type", "cluster"]]
        .drop_duplicates()
        .set_index("store_nbr")
        .to_dict(orient="index")
    )
    metadata = {
        "best_model": best_model_name,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "test_metrics": best_metrics,
        "feature_columns": feature_columns,
        "stores": {str(k): v for k, v in stores_lookup.items()},
        "families": sorted(processed_df["family"].unique().tolist()),
        "last_date": str(processed_df["date"].max().date()),
        "default_oil_price": float(processed_df["dcoilwtico"].iloc[-1]),
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nModel Comparison (sorted by validation RMSE):")
    print(results_df.to_string(index=False))
    print(f"\nBest model '{best_model_name}' saved to {BEST_MODEL_PATH}")
    return results_df


if __name__ == "__main__":
    train_and_evaluate()
