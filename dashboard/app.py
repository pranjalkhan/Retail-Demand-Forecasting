"""Streamlit interactive dashboard for Intelligent Retail Demand Forecasting."""

from __future__ import annotations

import os

import httpx
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    FEATURE_DATA_PATH,
    METRICS_REPORT_PATH,
    PROCESSED_DATA_PATH,
    TEST_DAYS,
)
from src.models.predict import (
    compute_inventory_recommendation,
    forecast_horizon,
    load_model_and_metadata,
)

API_URL = os.getenv("FORECAST_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Retail Demand Forecasting",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Intelligent Retail Demand Forecasting System")
st.caption("Store-level multi-day demand forecasting, model comparison, and inventory planning.")


@st.cache_data
def load_history() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DATA_PATH)


@st.cache_data
def load_metrics() -> pd.DataFrame | None:
    if METRICS_REPORT_PATH.exists():
        return pd.read_csv(METRICS_REPORT_PATH)
    return None


@st.cache_resource
def load_local_model():
    return load_model_and_metadata()


try:
    history_df = load_history()
    model, metadata = load_local_model()
except Exception as exc:
    st.error(
        f"Artifacts not ready ({exc}). Run `python -m src.models.train` first."
    )
    st.stop()

stores = sorted(history_df["store_nbr"].unique().tolist())
families = sorted(history_df["family"].unique().tolist())

with st.sidebar:
    st.header("Forecast Controls")
    store_nbr = st.selectbox("Select Store", stores)
    family = st.selectbox("Select Product Family", families)
    horizon = st.slider("Forecast Horizon (Days)", min_value=1, max_value=16, value=7)
    onpromotion = st.number_input("Planned Promotions (items)", min_value=0, max_value=50, value=0)
    lead_time = st.slider("Supplier Lead Time (Days)", min_value=1, max_value=10, value=3)
    use_api = st.checkbox("Use FastAPI Backend", value=True)
    run_btn = st.button("Generate Forecast", type="primary", use_container_width=True)

series_df = history_df[
    (history_df["store_nbr"] == store_nbr) & (history_df["family"] == family)
].sort_values("date")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Active Model", metadata["best_model"])
col2.metric("Test MAE", f"{metadata['test_metrics']['mae']:.2f}")
col3.metric("Test RMSE", f"{metadata['test_metrics']['rmse']:.2f}")
col4.metric("Test RMSLE", f"{metadata['test_metrics']['rmsle']:.4f}")

st.subheader(f"Historical Sales — Store {store_nbr} | {family}")
recent_hist = series_df.tail(90).set_index("date")[["sales"]]
st.line_chart(recent_hist)

if run_btn:
    forecast_df = None
    inv = None
    source_label = "Local Model"

    if use_api:
        try:
            resp = httpx.post(
                f"{API_URL}/forecast",
                json={
                    "store_nbr": int(store_nbr),
                    "family": family,
                    "horizon": int(horizon),
                    "onpromotion": int(onpromotion),
                    "lead_time_days": int(lead_time),
                },
                timeout=10.0,
            )
            resp.raise_for_status()
            payload = resp.json()
            forecast_df = pd.DataFrame(payload["forecast"])
            inv = payload["inventory_recommendation"]
            source_label = f"FastAPI ({API_URL})"
        except Exception:
            st.info("FastAPI server unreachable; falling back to local model inference.")

    if forecast_df is None:
        forecast_df = forecast_horizon(
            store_nbr=int(store_nbr),
            family=family,
            horizon=int(horizon),
            onpromotion=int(onpromotion),
            history_df=history_df,
            model=model,
            metadata=metadata,
        )
        inv = compute_inventory_recommendation(
            forecast_df["predicted_sales"].tolist(),
            lead_time_days=int(lead_time),
        )

    st.success(f"Forecast generated via {source_label}!")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Daily Demand", f"{inv['avg_daily_demand']:.1f} units")
    c2.metric("Total Horizon Demand", f"{inv['total_horizon_demand']:.1f} units")
    c3.metric("Safety Stock", f"{inv['safety_stock']:.1f} units")
    c4.metric("Recommended Order", f"{inv['recommended_stock']:.1f} units")

    forecast_plot = forecast_df.copy()
    forecast_plot["date"] = pd.to_datetime(forecast_plot["date"])
    combined = pd.concat(
        [
            series_df.tail(30)[["date", "sales"]].rename(columns={"sales": "Historical Sales"}),
            forecast_plot[["date", "predicted_sales"]].rename(
                columns={"predicted_sales": "Forecasted Demand"}
            ),
        ],
        ignore_index=True,
    ).set_index("date")
    st.subheader("Historical vs. Forecasted Demand")
    st.line_chart(combined)

    st.dataframe(forecast_df, use_container_width=True)
    csv_bytes = forecast_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Forecast CSV",
        data=csv_bytes,
        file_name=f"forecast_store_{store_nbr}_{family.replace('/', '_')}.csv",
        mime="text/csv",
    )

st.divider()
left_col, right_col = st.columns(2)

with left_col:
    st.subheader("Model Comparison (Time-Based Split)")
    metrics_df = load_metrics()
    if metrics_df is not None:
        st.dataframe(metrics_df, use_container_width=True)

with right_col:
    st.subheader(f"Actual vs Predicted (Last {TEST_DAYS} Days)")
    if FEATURE_DATA_PATH.exists():
        feat_df = pd.read_parquet(FEATURE_DATA_PATH)
        sub_feat = feat_df[
            (feat_df["store_nbr"] == store_nbr) & (feat_df["family"] == family)
        ].sort_values("date").tail(TEST_DAYS)
        if not sub_feat.empty:
            preds = np.maximum(model.predict(sub_feat[metadata["feature_columns"]]), 0.0)
            comp_df = pd.DataFrame(
                {
                    "date": pd.to_datetime(sub_feat["date"]),
                    "Actual": sub_feat["sales"].values,
                    "Predicted": np.round(preds, 2),
                }
            ).set_index("date")
            st.line_chart(comp_df)
