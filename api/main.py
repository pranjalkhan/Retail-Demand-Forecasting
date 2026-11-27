"""FastAPI prediction and forecasting service."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import BEST_MODEL_PATH, DRIFT_REPORT_PATH, MODEL_METADATA_PATH, PROCESSED_DATA_PATH
from src.features.build_features import (
    add_calendar_features,
    add_promotion_features,
    encode_features,
)
from src.models.predict import (
    compute_inventory_recommendation,
    forecast_horizon,
    load_model_and_metadata,
)


class SinglePredictionRequest(BaseModel):
    """Validated input for a single-day demand prediction."""

    date: str = Field(..., description="Forecast date in YYYY-MM-DD format")
    store_nbr: int = Field(..., ge=1)
    family: str = Field(..., min_length=1)
    onpromotion: int = Field(0, ge=0)
    is_holiday: int = Field(0, ge=0, le=1)
    dcoilwtico: float | None = Field(None, ge=0)
    sales_lag_1: float = Field(..., ge=0)
    sales_lag_7: float = Field(..., ge=0)
    sales_lag_14: float = Field(..., ge=0)
    sales_lag_28: float = Field(..., ge=0)
    rolling_mean_7: float = Field(..., ge=0)
    rolling_mean_14: float = Field(..., ge=0)
    rolling_mean_28: float = Field(..., ge=0)


class ForecastRequest(BaseModel):
    """Validated input for a multi-day recursive demand forecast."""

    store_nbr: int = Field(..., ge=1)
    family: str = Field(..., min_length=1)
    horizon: int = Field(7, ge=1, le=30)
    onpromotion: int = Field(0, ge=0)
    dcoilwtico: float | None = Field(None, ge=0)
    holiday_dates: list[str] = Field(default_factory=list)
    lead_time_days: int = Field(3, ge=1, le=14)


app_state: dict = {
    "model": None,
    "metadata": None,
    "history_df": None,
    "request_count": 0,
    "total_latency_ms": 0.0,
}


def _load_artifacts() -> None:
    if BEST_MODEL_PATH.exists() and MODEL_METADATA_PATH.exists():
        model, metadata = load_model_and_metadata(BEST_MODEL_PATH, MODEL_METADATA_PATH)
        app_state["model"] = model
        app_state["metadata"] = metadata
    if PROCESSED_DATA_PATH.exists():
        app_state["history_df"] = pd.read_parquet(PROCESSED_DATA_PATH)


@asynccontextmanager
async def lifespan(_: FastAPI):
    _load_artifacts()
    yield


app = FastAPI(
    title="Intelligent Retail Demand Forecasting API",
    version="1.0.0",
    description="Predicts store-level product demand with recursive multi-step forecasting.",
    lifespan=lifespan,
)


def _ensure_loaded() -> None:
    if app_state["model"] is None or app_state["metadata"] is None:
        _load_artifacts()
    if app_state["model"] is None or app_state["metadata"] is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts not found. Run `python -m src.models.train` first.",
        )


@app.get("/")
def home() -> dict[str, str]:
    return {"message": "Intelligent Retail Demand Forecasting API", "docs": "/docs"}


@app.get("/health")
def health() -> dict:
    avg_latency = (
        round(app_state["total_latency_ms"] / app_state["request_count"], 2)
        if app_state["request_count"] > 0
        else 0.0
    )
    return {
        "status": "healthy" if app_state["model"] is not None else "model_not_loaded",
        "best_model": (app_state["metadata"] or {}).get("best_model"),
        "requests_served": app_state["request_count"],
        "avg_latency_ms": avg_latency,
    }


@app.get("/metadata")
def get_metadata() -> dict:
    _ensure_loaded()
    meta = app_state["metadata"]
    return {
        "best_model": meta["best_model"],
        "trained_at": meta["trained_at"],
        "test_metrics": meta["test_metrics"],
        "stores": sorted(int(k) for k in meta["stores"].keys()),
        "families": meta["families"],
        "last_date": meta["last_date"],
    }


@app.post("/predict")
def predict_single(req: SinglePredictionRequest) -> dict:
    _ensure_loaded()
    start = time.perf_counter()
    meta = app_state["metadata"]
    store_info = meta["stores"].get(str(req.store_nbr))
    if store_info is None:
        raise HTTPException(status_code=400, detail=f"Unknown store_nbr={req.store_nbr}")
    if req.family not in meta["families"]:
        raise HTTPException(status_code=400, detail=f"Unknown family={req.family}")

    row = pd.DataFrame(
        [
            {
                "date": req.date,
                "store_nbr": req.store_nbr,
                "family": req.family,
                "city": store_info["city"],
                "state": store_info["state"],
                "type": store_info["type"],
                "cluster": store_info["cluster"],
                "onpromotion": req.onpromotion,
                "dcoilwtico": (
                    req.dcoilwtico
                    if req.dcoilwtico is not None
                    else meta.get("default_oil_price", 65.0)
                ),
                "is_holiday": req.is_holiday,
                "sales_lag_1": req.sales_lag_1,
                "sales_lag_7": req.sales_lag_7,
                "sales_lag_14": req.sales_lag_14,
                "sales_lag_28": req.sales_lag_28,
                "rolling_mean_7": req.rolling_mean_7,
                "rolling_mean_14": req.rolling_mean_14,
                "rolling_mean_28": req.rolling_mean_28,
            }
        ]
    )
    row = add_calendar_features(row)
    row = add_promotion_features(row)
    encoded, _ = encode_features(row, feature_columns=meta["feature_columns"])
    pred = max(0.0, float(app_state["model"].predict(encoded[meta["feature_columns"]])[0]))

    elapsed_ms = (time.perf_counter() - start) * 1000
    app_state["request_count"] += 1
    app_state["total_latency_ms"] += elapsed_ms

    return {
        "date": req.date,
        "store_nbr": req.store_nbr,
        "family": req.family,
        "predicted_sales": round(pred, 2),
        "model": meta["best_model"],
    }


@app.post("/forecast")
def forecast_multi_day(req: ForecastRequest) -> dict:
    _ensure_loaded()
    if app_state["history_df"] is None:
        raise HTTPException(status_code=503, detail="Historical dataset not loaded.")

    start = time.perf_counter()
    try:
        forecast_df = forecast_horizon(
            store_nbr=req.store_nbr,
            family=req.family,
            horizon=req.horizon,
            onpromotion=req.onpromotion,
            is_holiday_dates=set(req.holiday_dates),
            dcoilwtico=req.dcoilwtico,
            history_df=app_state["history_df"],
            model=app_state["model"],
            metadata=app_state["metadata"],
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    inv = compute_inventory_recommendation(
        forecast_df["predicted_sales"].tolist(),
        lead_time_days=req.lead_time_days,
    )

    elapsed_ms = (time.perf_counter() - start) * 1000
    app_state["request_count"] += 1
    app_state["total_latency_ms"] += elapsed_ms

    return {
        "store_nbr": req.store_nbr,
        "family": req.family,
        "horizon": req.horizon,
        "model": app_state["metadata"]["best_model"],
        "inventory_recommendation": inv,
        "forecast": forecast_df.to_dict(orient="records"),
    }


@app.get("/monitoring")
def monitoring_status() -> dict:
    import json

    if DRIFT_REPORT_PATH.exists():
        return json.loads(DRIFT_REPORT_PATH.read_text(encoding="utf-8"))
    return {"status": "no_monitoring_report_yet", "hint": "Run `python -m src.evaluation.monitor`"}
