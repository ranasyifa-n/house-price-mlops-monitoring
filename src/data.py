
"""src/data.py — load, validate, and split the Kaggle House Prices dataset."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import FEATURES, NUMERIC_FEATURES, TARGET


class DataValidationError(ValueError):
    """Raised when the training dataset is not valid."""


def load_data(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Place the Kaggle train.csv in the data folder."
        )
    return pd.read_csv(path)


def validate(df: pd.DataFrame, min_rows: int = 500) -> pd.DataFrame:
    """Validate required columns and target; feature gaps are handled by imputers."""
    missing = [column for column in FEATURES + [TARGET] if column not in df.columns]
    if missing:
        raise DataValidationError(f"Required columns are missing: {missing}")

    df = df.copy()
    problems = []

    if len(df) < min_rows:
        problems.append(f"only {len(df)} rows found (minimum {min_rows})")

    # Convert numeric inputs safely. Invalid values become NaN and are imputed.
    for column in NUMERIC_FEATURES:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # The target must be numeric, present, and positive.
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

    if df[TARGET].isna().any():
        problems.append(f"{df[TARGET].isna().sum()} missing/invalid SalePrice values")

    if (df[TARGET].dropna() <= 0).any():
        problems.append("SalePrice contains zero or negative values")

    if df["Neighborhood"].dropna().empty:
        problems.append("Neighborhood contains no usable values")

    if problems:
        raise DataValidationError("; ".join(problems))

    return df


def split(df: pd.DataFrame, test_size: float, random_state: int):
    """Use a fixed random seed for reproducible train/test splits."""
    return train_test_split(
        df[FEATURES],
        df[TARGET],
        test_size=test_size,
        random_state=random_state,
    )


def file_hash(path: str | Path) -> str:
    """Return the first 12 characters of the dataset SHA-256 hash."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]
