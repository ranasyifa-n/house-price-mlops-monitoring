
"""src/train.py — validate, preprocess, train, evaluate, and register with MLflow."""
from __future__ import annotations

import argparse
import subprocess
import sys
import warnings

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    load_config,
)
from src.data import DataValidationError, file_hash, load_data, split, validate
from src.evaluate import QualityGateError, evaluate, format_usd, quality_gate
from src.registry import alias_version, get_client

warnings.filterwarnings("ignore", message="Hint: Inferred schema contains integer")

TRUSTED_TYPES = [
    "sklearn.tree._tree.Tree",
    "numpy.dtype",
]


def build_pipeline(params: dict, random_state: int) -> Pipeline:
    """Keep preprocessing and model together to avoid training-serving skew."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    prep = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    model = RandomForestRegressor(
        random_state=random_state,
        n_jobs=-1,
        **params,
    )

    return Pipeline([
        ("preprocess", prep),
        ("model", model),
    ])


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _number(text: str):
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Train a Kaggle House Prices model and log it to MLflow"
    )
    ap.add_argument("--n-estimators", type=int)
    ap.add_argument("--max-depth", type=int)
    ap.add_argument("--max-features", type=_number)
    ap.add_argument("--max-mae", type=float, help="Override quality gate (USD)")
    ap.add_argument("--run-name", help="Optional MLflow run name")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config()
    params = dict(cfg.model_params)

    for key in ("n_estimators", "max_depth", "max_features"):
        if getattr(args, key) is not None:
            params[key] = getattr(args, key)

    max_mae = args.max_mae if args.max_mae is not None else cfg.max_mae
    run_name = args.run_name or (
        f"rf{params['n_estimators']}-depth{params['max_depth']}-mf{params['max_features']}"
    )

    # 1. Load and validate the dataset.
    try:
        df = validate(load_data(cfg.data_path), min_rows=cfg.min_rows)
    except (DataValidationError, FileNotFoundError) as err:
        print(f"[DATA VALIDATION FAILED] {err}")
        return 1

    X_train, X_test, y_train, y_test = split(
        df, cfg.test_size, cfg.random_state
    )

    client = get_client(cfg)
    mlflow.set_experiment(cfg.experiment)

    try:
        with mlflow.start_run(run_name=run_name) as run:
            # 2. Log reproducibility information and hyperparameters.
            mlflow.log_params({
                **params,
                "random_state": cfg.random_state,
                "test_size": cfg.test_size,
                "n_rows": len(df),
                "n_features": len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES),
            })
            mlflow.set_tags({
                "git_sha": git_sha(),
                "data_hash": file_hash(cfg.data_path),
                "max_mae_usd": max_mae,
                "dataset": "Kaggle House Prices Advanced Regression Techniques",
            })

            # 3. Train and evaluate.
            pipe = build_pipeline(params, cfg.random_state).fit(
                X_train, y_train
            )
            metrics = evaluate(pipe, X_test, y_test)
            mlflow.log_metrics(metrics)

            print(
                f"\nRun '{run_name}': "
                f"MAE {format_usd(metrics['mae'])} | "
                f"RMSE {format_usd(metrics['rmse'])} | "
                f"R2 {metrics['r2']:.3f}"
            )

            # 4. Reject models that fail the quality gate.
            quality_gate(metrics, max_mae)
            mlflow.set_tag("quality_gate", "passed")

            # 5. Register the successful model.
            info = mlflow.sklearn.log_model(
                pipe,
                name="model",
                registered_model_name=cfg.model_name,
                input_example=X_train.head(3),
                signature=infer_signature(
                    X_train, pipe.predict(X_train)
                ),
                skops_trusted_types=TRUSTED_TYPES,
            )

    except QualityGateError as err:
        client.set_tag(run.info.run_id, "quality_gate", "failed")
        print(f"[QUALITY GATE FAILED] {err}")
        print("Model was not registered. The MLflow run remains recorded.")
        return 1

    version = str(info.registered_model_version)
    client.set_registered_model_alias(
        cfg.model_name, "challenger", version
    )
    print(
        f"[QUALITY GATE PASSED] MAE <= {format_usd(max_mae)}. "
        f"Registered {cfg.model_name} v{version} as @challenger."
    )

    if alias_version(client, cfg.model_name, "champion") is None:
        client.set_registered_model_alias(
            cfg.model_name, "champion", version
        )
        print(f"First model registered: v{version} is now @champion.")
    else:
        print("Compare and promote with: python scripts/promote.py")

    return 0


if __name__ == "__main__":
    sys.exit(main())
