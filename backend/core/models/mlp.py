"""Simple MLP Regressor backend (scikit-learn implementation — no PyTorch)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor

from .base import ModelBackend, ModelSpec


class MLPBackend(ModelBackend):
    spec = ModelSpec(
        name="mlp",
        display_name="Neural Network (MLP)",
        description=(
            "Small feed-forward neural network. Use when linear models underfit and "
            "trees don't capture the structure. Usually needs more data than tree methods."
        ),
        supports_feature_importance=False,
        default_hyperparameters={
            "hidden_layer_sizes": "64,32",      # comma-separated for UI friendliness
            "activation": "relu",
            "solver": "adam",
            "alpha": 0.0001,
            "learning_rate_init": 0.001,
            "max_iter": 500,
            "early_stopping": True,
            "random_state": 42,
        },
        hyperparameter_schema=[
            {"name": "hidden_layer_sizes", "type": "string", "default": "64,32",
             "label": "Hidden layers",
             "help": "Comma-separated neuron counts. '64,32' = two hidden layers."},
            {"name": "activation", "type": "select",
             "options": ["relu", "tanh", "logistic", "identity"], "default": "relu",
             "label": "Activation"},
            {"name": "solver", "type": "select",
             "options": ["adam", "lbfgs", "sgd"], "default": "adam",
             "label": "Solver",
             "help": "Adam is the default. L-BFGS is good for small datasets (<1000 rows)."},
            {"name": "alpha", "type": "float", "min": 0.0, "max": 1.0, "default": 0.0001,
             "label": "L2 regularization (α)"},
            {"name": "learning_rate_init", "type": "float", "min": 0.00001, "max": 1.0, "default": 0.001,
             "label": "Initial learning rate"},
            {"name": "max_iter", "type": "int", "min": 10, "max": 5000, "default": 500,
             "label": "Max epochs"},
            {"name": "early_stopping", "type": "bool", "default": True, "label": "Early stopping"},
            {"name": "random_state", "type": "int", "default": 42, "label": "Random seed"},
        ],
    )

    @staticmethod
    def _parse_layer_sizes(value: str | list[int]) -> tuple[int, ...]:
        if isinstance(value, str):
            return tuple(int(v.strip()) for v in value.split(",") if v.strip())
        return tuple(value)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MLPBackend":
        hp = self.hyperparameters
        layers = self._parse_layer_sizes(hp["hidden_layer_sizes"])
        self.model = MLPRegressor(
            hidden_layer_sizes=layers,
            activation=hp["activation"],
            solver=hp["solver"],
            alpha=hp["alpha"],
            learning_rate_init=hp["learning_rate_init"],
            max_iter=hp["max_iter"],
            early_stopping=hp["early_stopping"],
            random_state=hp["random_state"],
            verbose=False,
        )
        self.feature_names = list(X.columns)
        self.target_name = y.name or "target"
        self.model.fit(X.values, y.values)
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X.values)
