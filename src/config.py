"""Central configuration and path constants for the forecasting pipeline."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / "merged_sales.parquet"
FEATURE_DATA_PATH = PROCESSED_DATA_DIR / "featured_sales.parquet"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
METRICS_REPORT_PATH = REPORTS_DIR / "model_comparison.csv"
DRIFT_REPORT_PATH = REPORTS_DIR / "monitoring_report.json"

FORECAST_HORIZON_DAYS = 16
VAL_DAYS = 16
TEST_DAYS = 16

LAG_DAYS = [1, 7, 14, 28]
ROLLING_WINDOWS = [7, 14, 28]
GROUP_COLS = ["store_nbr", "family"]

MLFLOW_EXPERIMENT_NAME = "retail-demand-forecasting"
MLFLOW_TRACKING_URI = f"sqlite:///{(ROOT_DIR / 'mlflow.db').as_posix()}"
