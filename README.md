# Intelligent Retail Demand Forecasting System

An end-to-end Machine Learning & MLOps system for multi-store, multi-product retail demand forecasting. Built around the Kaggle **Store Sales – Time Series Forecasting** (Corporación Favorita) schema, it includes automated data preprocessing, leakage-free feature engineering, MLflow experiment tracking, recursive multi-step forecasting, a FastAPI prediction service, a Streamlit dashboard, Docker deployment, and data drift monitoring.

## Project Structure

```text
retail-demand-forecasting/
├── api/
│   └── main.py                  # FastAPI prediction & recursive forecast service
├── dashboard/
│   └── app.py                   # Interactive Streamlit dashboard
├── data/
│   ├── raw/                     # Raw Kaggle CSVs (or generated sample dataset)
│   └── processed/               # Cleaned & featured Parquet datasets
├── models/                      # Persisted best_model.pkl & model_metadata.json
├── notebooks/                   # Exploration, preprocessing, FE, and training notebooks
├── reports/                     # Model comparison CSV & drift monitoring JSON
├── src/
│   ├── config.py                # Central paths & pipeline constants
│   ├── data/
│   │   ├── generate_sample_data.py
│   │   └── preprocessing.py     # Missing-value handling, holiday resolution, merging
│   ├── features/
│   │   └── build_features.py    # Calendar, lag, rolling, promotion & OHE features
│   ├── evaluation/
│   │   ├── evaluate.py          # Time-based split & MAE/RMSE/RMSLE metrics
│   │   └── monitor.py           # PSI / KS-test data drift & accuracy monitoring
│   └── models/
│       ├── train.py             # Baseline, Linear Regression, RF, XGBoost + MLflow
│       └── predict.py           # Recursive multi-day forecasting & safety stock
├── tests/
│   └── test_pipeline.py         # Pytest suite for pipeline, features, & API
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Dataset
Place the Kaggle [Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) CSVs (`train.csv`, `test.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`, `transactions.csv`) into `data/raw/`.  
If `data/raw/` is empty, running the training pipeline automatically generates a realistic Favorita-compatible sample dataset.

### 3. Run Training & MLflow Tracking
```bash
python -m src.models.train
```
View experiments in MLflow UI:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 4. Generate Drift & Performance Monitoring Report
```bash
python -m src.evaluation.monitor
```

### 5. Launch FastAPI & Streamlit Dashboard
Terminal 1 (API):
```bash
uvicorn api.main:app --reload --port 8000
```
Interactive API docs: `http://127.0.0.1:8000/docs`

Terminal 2 (Dashboard):
```bash
streamlit run dashboard/app.py
```

### 6. Run Tests
```bash
pytest -v
```

### 7. Docker Deployment
```bash
docker compose up --build
```
