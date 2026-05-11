"""
Model backend base class.

Every regressor implements a common fit/predict/save/load interface so the
API layer and UI can treat them uniformly. Regression-only for MVP.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ModelSpec:
    """User-facing description of a model: what it is, what hyperparameters it exposes."""
    name: str
    display_name: str
    description: str
    supports_probability: bool = False
    supports_feature_importance: bool = True
    default_hyperparameters: dict[str, Any] = field(default_factory=dict)
    hyperparameter_schema: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class TrainResult:
    metrics: dict[str, float]                       # R², RMSE, MAE, MAPE (if defined)
    residuals: list[float]                          # y_true - y_pred on the held-out split
    y_true: list[float]
    y_pred: list[float]
    feature_importance: dict[str, float] | None = None
    training_time_seconds: float = 0.0
    n_train: int = 0
    n_test: int = 0


class ModelBackend(ABC):
    """Abstract base for all regression model backends."""

    spec: ModelSpec

    def __init__(self, hyperparameters: dict[str, Any] | None = None):
        self.hyperparameters: dict[str, Any] = {
            **self.spec.default_hyperparameters,
            **(hyperparameters or {}),
        }
        self.model: Any = None
        self.feature_names: list[str] = []
        self.target_name: str = ""
        self.is_fitted = False

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ModelBackend":
        ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        ...

    def feature_importance(self) -> dict[str, float] | None:
        """Return {feature: importance} dict, or None if the model does not support it."""
        return None

    # ─── Persistence ─────────────────────────────────────────────────────────
    def save(self, path: str | Path) -> None:
        import joblib
        joblib.dump({
            "backend_name": self.spec.name,
            "hyperparameters": self.hyperparameters,
            "model": self.model,
            "feature_names": self.feature_names,
            "target_name": self.target_name,
        }, path)

    def load(self, path: str | Path) -> None:
        import joblib
        state = joblib.load(path)
        self.hyperparameters = state["hyperparameters"]
        self.model = state["model"]
        self.feature_names = state["feature_names"]
        self.target_name = state["target_name"]
        self.is_fitted = True
