# House Price Prediction — MLOps Pipeline

An end-to-end MLOps project that trains, tracks, serves, and monitors a house price prediction model using the Kaggle House Prices: Advanced Regression Techniques dataset.

## 1. Project Overview

This project demonstrates a modular machine learning pipeline with experiment tracking, model registration, API deployment, logging, and monitoring.

**Objective:** Predict residential house sale prices using selected property characteristics.

**Dataset:** [Kaggle — House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)

The dataset is not included in this repository. Download `train.csv` from Kaggle and place it in the `data/` directory.

## 2. Technology Stack

- Python — model development and pipeline
- Pandas, Scikit-learn — preprocessing and machine learning
- MLflow — experiment tracking and model registry
- FastAPI — prediction API
- Pydantic — request and response validation
- Prometheus — metrics collection
- Grafana — metrics visualization
- Docker and Docker Compose — containerization and orchestration

## 3. Model and Features

The project uses a Random Forest Regressor with a preprocessing pipeline.

Selected input features:

| Feature | Description |
|---|---|
| OverallQual | Overall material and finish quality |
| GrLivArea | Above-ground living area |
| GarageCars | Garage capacity |
| TotalBsmtSF | Total basement area |
| YearBuilt | Original construction year |
| FullBath | Number of full bathrooms |
| BedroomAbvGr | Bedrooms above ground |
| Neighborhood | Physical location within the city |

**Target:** `SalePrice`

Preprocessing includes median imputation for numerical features and most-frequent imputation with one-hot encoding for categorical features.

## 4. Project Structure

```text
solution/
├── app/                 # FastAPI application and API schemas
├── data/                # Local dataset (not committed)
├── logs/                # Application logs
├── monitoring/          # Prometheus and Grafana configuration
├── scripts/             # Supporting scripts
├── src/                 # Data, training, evaluation and registry modules
├── config.yaml          # Project and model configuration
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## 5. Getting Started

### Prerequisites

- Docker Desktop
- Git
- Kaggle account to download the dataset

### Prepare the dataset

Download `train.csv` from the Kaggle competition and place it at:

```text
data/train.csv
```

### Docker Compose Services

The project uses Docker Compose to orchestrate the following components:

| Service | Purpose |
|---|---|
| MLflow | Experiment tracking and model registry |
| FastAPI | Model serving and prediction requests |
| Prometheus | API and application metrics collection |
| Grafana | Monitoring dashboard |
| Trainer | One-time model training utility |

The trainer runs on demand using the `tools` profile, while the other services can run as background containers.


### Start MLflow

```bash
docker compose up -d mlflow
```

### Train and register the model

```bash
docker compose run --rm trainer python -m src.train
```

The training pipeline logs experiment parameters and evaluation metrics to MLflow and registers the trained model.

### Start the API and monitoring services

```bash
docker compose up -d --build api
docker compose up -d prometheus grafana
```

Check running services:

```bash
docker compose ps
```

## 6. API Endpoints

The FastAPI application provides the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Model readiness and version |
| POST | `/predict` | Predict house sale price |
| POST | `/admin/reload` | Reload the registered model |
| GET | `/metrics` | Expose Prometheus metrics |

Interactive API documentation:

`http://localhost:8000/docs`

Example prediction request:

```json
{
  "OverallQual": 7,
  "GrLivArea": 1710,
  "GarageCars": 2,
  "TotalBsmtSF": 856,
  "YearBuilt": 2003,
  "FullBath": 2,
  "BedroomAbvGr": 3,
  "Neighborhood": "CollgCr"
}
```

## 7. Experiment Tracking and Model Evaluation

MLflow tracks model parameters and evaluation metrics:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

The training pipeline also applies a configurable MAE quality gate before model promotion.

MLflow UI: `http://localhost:5001`

## 8. Monitoring

Prometheus collects API and application metrics, including:

- HTTP request counts and response statuses
- Prediction counts by model version
- Request latency
- Predicted sale price distribution
- Input feature distribution
- Python process metrics

Grafana visualizes metrics using Prometheus as its data source.

- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000`

## 9. Notes

- The dataset and local environment secrets are excluded from Git.
- The application and monitoring services are orchestrated using Docker Compose.
- The project is configured for local development and demonstration.