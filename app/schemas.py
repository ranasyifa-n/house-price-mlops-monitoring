"""app/schemas.py — API request and response validation."""
from pydantic import BaseModel, Field


class HouseFeatures(BaseModel):
    OverallQual: int | None = Field(default=None, ge=1, le=10)
    GrLivArea: int | None = Field(default=None, gt=0)
    GarageCars: int | None = Field(default=None, ge=0, le=5)
    TotalBsmtSF: int | None = Field(default=None, ge=0)
    YearBuilt: int | None = Field(default=None, ge=1800, le=2026)
    FullBath: int | None = Field(default=None, ge=0)
    BedroomAbvGr: int | None = Field(default=None, ge=0)
    Neighborhood: str | None = Field(default=None, min_length=1, max_length=50)


class PredictionResponse(BaseModel):
    predicted_sale_price: int = Field(
        description="Predicted house sale price in USD"
    )
    model_version: str
    request_id: str
    latency_ms: float