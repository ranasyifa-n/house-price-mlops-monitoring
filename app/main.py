
"""app/main.py — FastAPI application for house-price prediction."""
from __future__ import annotations

import logging
import time
import uuid

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.logging_config import setup_logging
from app.metrics import (
    FEATURE_GR_LIV_AREA,
    LATENCY,
    MODEL_INFO,
    PREDICTED_PRICE,
    PREDICTIONS,
    REQUESTS,
)
from app.model_loader import ModelStore
from app.schemas import HouseFeatures, PredictionResponse

setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="House Price Prediction API",
    description="Predict house sale prices using the Kaggle House Prices dataset.",
    version="1.0.0",
)

model_store = ModelStore()


@app.on_event("startup")
def startup_event():
    """Attempt to load the champion model when the API starts."""
    model_store.try_load()

    if model_store.current is not None:
        MODEL_INFO.labels(version=model_store.current.version).set(1)


@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    start = time.perf_counter()
    status = "500"

    try:
        response = await call_next(request)
        status = str(response.status_code)
        return response
    finally:
        endpoint = request.url.path
        REQUESTS.labels(endpoint=endpoint, status=status).inc()
        LATENCY.labels(endpoint=endpoint).observe(
            time.perf_counter() - start
        )


@app.get("/")
def root():
    return {
        "message": "House Price Prediction API",
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics",
    }


@app.get("/health")
def health():
    if model_store.current is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Train and register a model first.",
        )

    return {
        "status": "ok",
        "model_version": model_store.current.version,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(features: HouseFeatures):
    current = model_store.current

    if current is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not ready.",
        )

    start = time.perf_counter()
    request_id = str(uuid.uuid4())

    try:
        input_data = pd.DataFrame([features.model_dump()])
        sale_price = float(current.model.predict(input_data)[0])
        latency_ms = (time.perf_counter() - start) * 1000

        PREDICTIONS.labels(model_version=current.version).inc()
        PREDICTED_PRICE.observe(sale_price)

        if features.GrLivArea is not None:
            FEATURE_GR_LIV_AREA.observe(features.GrLivArea)

        logger.info(
            "prediction_success",
            extra={
                "request_id": request_id,
                "model_version": current.version,
                "predicted_sale_price": round(sale_price),
                "latency_ms": round(latency_ms, 2),
            },
        )

        return PredictionResponse(
            predicted_sale_price=round(sale_price),
            model_version=current.version,
            request_id=request_id,
            latency_ms=round(latency_ms, 2),
        )

    except Exception:
        logger.exception(
            "prediction_failed",
            extra={"request_id": request_id},
        )
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check application logs.",
        )


@app.post("/admin/reload")
def reload_model():
    try:
        old_version, new_version = model_store.reload()

        if old_version is not None:
            MODEL_INFO.labels(version=old_version).set(0)

        MODEL_INFO.labels(version=new_version).set(1)

        return {
            "status": "reloaded",
            "model_version": new_version,
        }

    except Exception as err:
        logger.exception("model_reload_failed")
        raise HTTPException(status_code=503, detail=str(err))


@app.get("/metrics")
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )
