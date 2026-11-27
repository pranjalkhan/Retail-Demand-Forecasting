"""Data drift and prediction quality monitoring."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import DRIFT_REPORT_PATH, FEATURE_DATA_PATH, TEST_DAYS
from src.evaluation.evaluate import compute_metrics, time_based_split
from src.models.predict import load_model_and_metadata


def calculate_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Calculate Population Stability Index (PSI) between reference and current arrays."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    quantiles = np.linspace(0, 1, bins + 1)
    bin_edges = np.unique(np.quantile(expected, quantiles))
    if len(bin_edges) < 3:
        return 0.0

    exp_counts, _ = np.histogram(expected, bins=bin_edges)
    act_counts, _ = np.histogram(actual, bins=bin_edges)

    exp_pct = np.maximum(exp_counts / max(len(expected), 1), 1e-6)
    act_pct = np.maximum(act_counts / max(len(actual), 1), 1e-6)
    psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(round(psi, 4))


def generate_monitoring_report(
    feature_path: Path = FEATURE_DATA_PATH,
    output_path: Path = DRIFT_REPORT_PATH,
) -> dict:
    """Compare recent test window against training reference for drift and accuracy."""
    df = pd.read_parquet(feature_path)
    model, metadata = load_model_and_metadata()
    train_df, _, test_df = time_based_split(df, test_days=TEST_DAYS)

    feature_cols = metadata["feature_columns"]
    test_preds = np.maximum(model.predict(test_df[feature_cols]), 0.0)
    perf = compute_metrics(test_df["sales"].values, test_preds)

    monitored_features = ["onpromotion", "dcoilwtico", "sales_lag_7", "rolling_mean_7"]
    drift_details = {}
    drifted_features = []

    for col in monitored_features:
        ref_vals = train_df[col].dropna().values
        cur_vals = test_df[col].dropna().values
        psi = calculate_psi(ref_vals, cur_vals)
        ks_stat, ks_p = ks_2samp(ref_vals, cur_vals)
        is_drifted = bool(psi > 0.25)
        if is_drifted:
            drifted_features.append(col)
        drift_details[col] = {
            "psi": psi,
            "ks_stat": round(float(ks_stat), 4),
            "ks_pvalue": round(float(ks_p), 4),
            "drift_detected": is_drifted,
        }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": metadata["best_model"],
        "reference_rows": int(len(train_df)),
        "current_rows": int(len(test_df)),
        "performance_metrics": perf,
        "prediction_summary": {
            "mean_predicted_sales": round(float(np.mean(test_preds)), 2),
            "std_predicted_sales": round(float(np.std(test_preds)), 2),
            "mean_actual_sales": round(float(test_df["sales"].mean()), 2),
        },
        "drifted_features": drifted_features,
        "retraining_recommended": len(drifted_features) > 0,
        "feature_drift": drift_details,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Monitoring report saved to {output_path}")
    return report


if __name__ == "__main__":
    generate_monitoring_report()
