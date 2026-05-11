"""Registry of all available model backends."""
from __future__ import annotations

from typing import Any

from .base import ModelBackend
from .gaussian_process import GaussianProcessBackend
from .gradient_boosting import GradientBoostingBackend
from .linear import LinearBackend
from .mlp import MLPBackend
from .random_forest import RandomForestBackend
from .xgboost_model import XGBoostBackend

MODEL_REGISTRY: dict[str, type[ModelBackend]] = {
    "linear": LinearBackend,
    "random_forest": RandomForestBackend,
    "gradient_boosting": GradientBoostingBackend,
    "xgboost": XGBoostBackend,
    "gaussian_process": GaussianProcessBackend,
    "mlp": MLPBackend,
}


def list_backends() -> list[dict[str, Any]]:
    """Return a list of {name, display_name, description, hyperparameter_schema} dicts."""
    return [
        {
            "name": cls.spec.name,
            "display_name": cls.spec.display_name,
            "description": cls.spec.description,
            "supports_feature_importance": cls.spec.supports_feature_importance,
            "default_hyperparameters": cls.spec.default_hyperparameters,
            "hyperparameter_schema": cls.spec.hyperparameter_schema,
        }
        for cls in MODEL_REGISTRY.values()
    ]


def get_backend(name: str, hyperparameters: dict[str, Any] | None = None) -> ModelBackend:
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model backend: '{name}'. "
            f"Available: {', '.join(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[name](hyperparameters=hyperparameters)
