
"""src/evaluate.py — model evaluation and quality gate."""
from __future__ import annotations

from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


class QualityGateError(Exception):
    """Raised when a model fails the quality gate."""


def evaluate(model, X, y) -> dict[str, float]:
    pred = model.predict(X)
    return {
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(root_mean_squared_error(y, pred)),
        "r2": float(r2_score(y, pred)),
    }


def quality_gate(metrics: dict[str, float], max_mae: float) -> None:
    """Reject models whose MAE exceeds the configured USD threshold."""
    if metrics["mae"] > max_mae:
        mae = format_usd(metrics["mae"])
        limit = format_usd(max_mae)
        raise QualityGateError(f"MAE {mae} exceeds the limit {limit}")


def format_usd(x: float) -> str:
    """Format a USD value for readable training output."""
    return f"${x:,.2f}"
