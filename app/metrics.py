"""app/metrics.py — Prometheus metrics for API monitoring."""
from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter(
    "api_requests_total",
    "Total HTTP requests",
    ["endpoint", "status"],
)

PREDICTIONS = Counter(
    "predictions_total",
    "Total successful predictions",
    ["model_version"],
)

LATENCY = Histogram(
    "api_request_latency_seconds",
    "API request latency in seconds",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0, 2.5),
)

PREDICTED_PRICE = Histogram(
    "predicted_sale_price_usd",
    "Distribution of predicted sale prices in USD",
    buckets=(50000, 100000, 150000, 200000, 300000, 500000),
)

FEATURE_GR_LIV_AREA = Histogram(
    "input_gr_liv_area_sqft",
    "Distribution of above-ground living area input in square feet",
    buckets=(500, 1000, 1500, 2000, 2500, 3000, 4000, 5000),
)

MODEL_INFO = Gauge(
    "model_version_info",
    "Currently loaded model version",
    ["version"],
)

for status in ("200", "422", "500", "503"):
    REQUESTS.labels(endpoint="/predict", status=status)