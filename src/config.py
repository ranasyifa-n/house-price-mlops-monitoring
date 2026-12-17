
"""src/config.py — configuration and Kaggle House Prices feature definitions."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

# Keep this feature list identical across training and API inference.
FEATURES = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "TotalBsmtSF",
    "YearBuilt",
    "FullBath",
    "BedroomAbvGr",
    "Neighborhood",
]

NUMERIC_FEATURES = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "TotalBsmtSF",
    "YearBuilt",
    "FullBath",
    "BedroomAbvGr",
]

CATEGORICAL_FEATURES = ["Neighborhood"]
TARGET = "SalePrice"


@dataclass(frozen=True)
class Config:
    model_name: str
    experiment: str
    data_path: Path
    test_size: float
    min_rows: int
    model_params: dict
    random_state: int
    max_mae: float
    tracking_uri: str


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path or os.getenv("CONFIG_PATH", ROOT / "config.yaml"))
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    model = dict(raw["model"])
    random_state = int(model.pop("random_state"))

    return Config(
        model_name=raw["project"]["model_name"],
        experiment=raw["project"]["experiment"],
        data_path=ROOT / raw["data"]["path"],
        test_size=float(raw["data"]["test_size"]),
        min_rows=int(raw["data"]["min_rows"]),
        model_params=model,
        random_state=random_state,
        max_mae=float(os.getenv("MAX_MAE", raw["quality_gate"]["max_mae"])),
        tracking_uri=os.getenv("MLFLOW_TRACKING_URI", raw["mlflow"]["tracking_uri"]),
    )
