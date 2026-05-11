"""
Training orchestration: splits, metrics, train/evaluate, CV.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, train_test_split

from .models.base import ModelBackend, TrainResult


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    # MAPE — only meaningful if no zeros in y_true
    with np.errstate(divide="ignore", invalid="ignore"):
        mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, np.nan, y_true))) * 100
    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "mape": float(mape) if np.isfinite(mape) else float("nan"),
    }


def train_model(
    backend: ModelBackend,
    df: pd.DataFrame,
    features: list[str],
    target: str,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
) -> TrainResult:
    """Train a model on a single random train/test split."""
    missing = [c for c in features + [target] if c not in df.columns]
    if missing:
        raise ValueError(f"Columns not found in dataset: {missing}")

    # Drop rows where target is null — they can't be used
    data = df[features + [target]].dropna(subset=[target])
    if data.empty:
        raise ValueError("No rows remain after dropping null targets.")

    X = data[features]
    y = data[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    t0 = time.perf_counter()
    backend.fit(X_train, y_train)
    training_time = time.perf_counter() - t0

    y_pred = backend.predict(X_test)
    metrics = _compute_metrics(y_test.values, y_pred)
    residuals = (y_test.values - y_pred).tolist()

    return TrainResult(
        metrics=metrics,
        residuals=residuals,
        y_true=y_test.values.tolist(),
        y_pred=y_pred.tolist(),
        feature_importance=backend.feature_importance(),
        training_time_seconds=training_time,
        n_train=len(X_train),
        n_test=len(X_test),
    )


def cross_validate(
    backend: ModelBackend,
    df: pd.DataFrame,
    features: list[str],
    target: str,
    *,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """K-fold cross-validation; returns per-fold and aggregated metrics."""
    data = df[features + [target]].dropna(subset=[target])
    X = data[features]
    y = data[target]

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_metrics: list[dict[str, float]] = []

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X), start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Fresh backend instance per fold
        fresh = backend.__class__(hyperparameters=backend.hyperparameters)
        fresh.fit(X_train, y_train)
        y_pred = fresh.predict(X_test)
        fold_metrics.append(_compute_metrics(y_test.values, y_pred))

    # Aggregate mean + std for each metric
    keys = fold_metrics[0].keys()
    aggregated = {
        k: {
            "mean": float(np.mean([fm[k] for fm in fold_metrics])),
            "std": float(np.std([fm[k] for fm in fold_metrics])),
        }
        for k in keys
    }

    return {"folds": fold_metrics, "aggregated": aggregated, "n_splits": n_splits}
