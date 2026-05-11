"""Gaussian Process Regressor backend."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, WhiteKernel

from .base import ModelBackend, ModelSpec


class GaussianProcessBackend(ModelBackend):
    spec = ModelSpec(
        name="gaussian_process",
        display_name="Gaussian Process",
        description=(
            "Non-parametric, probabilistic regression. Gives uncertainty estimates "
            "with every prediction. Ideal for small datasets (<1000 rows) where "
            "knowing how confident the model is matters."
        ),
        supports_feature_importance=False,   # GPs don't expose conventional feature importance
        default_hyperparameters={
            "kernel": "rbf",              # rbf | matern | matern52 | matern32
            "length_scale": 1.0,
            "alpha": 1e-10,
            "normalize_y": True,
            "n_restarts_optimizer": 5,
            "random_state": 42,
        },
        hyperparameter_schema=[
            {"name": "kernel", "type": "select",
             "options": ["rbf", "matern32", "matern52"], "default": "rbf",
             "label": "Kernel",
             "help": "RBF = smooth. Matérn 3/2 / 5/2 = less smooth, closer to real-world signals."},
            {"name": "length_scale", "type": "float", "min": 0.01, "max": 100.0, "default": 1.0,
             "label": "Initial length scale",
             "help": "Starting point for optimization. The fit will learn the best value."},
            {"name": "alpha", "type": "float", "min": 1e-12, "max": 1.0, "default": 1e-10,
             "label": "Noise level (α)",
             "help": "Added to the diagonal for numerical stability."},
            {"name": "normalize_y", "type": "bool", "default": True,
             "label": "Normalize target",
             "help": "Strongly recommended unless y is already zero-mean."},
            {"name": "n_restarts_optimizer", "type": "int", "min": 0, "max": 20, "default": 5,
             "label": "Optimizer restarts",
             "help": "More = more robust fit but slower."},
            {"name": "random_state", "type": "int", "default": 42, "label": "Random seed"},
        ],
    )

    def _build_kernel(self):
        kname = self.hyperparameters["kernel"]
        ls = self.hyperparameters["length_scale"]
        if kname == "rbf":
            base = RBF(length_scale=ls)
        elif kname == "matern32":
            base = Matern(length_scale=ls, nu=1.5)
        elif kname == "matern52":
            base = Matern(length_scale=ls, nu=2.5)
        else:
            base = RBF(length_scale=ls)
        return ConstantKernel(1.0) * base + WhiteKernel(noise_level=1e-5)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GaussianProcessBackend":
        hp = self.hyperparameters
        self.model = GaussianProcessRegressor(
            kernel=self._build_kernel(),
            alpha=hp["alpha"],
            normalize_y=hp["normalize_y"],
            n_restarts_optimizer=hp["n_restarts_optimizer"],
            random_state=hp["random_state"],
        )
        self.feature_names = list(X.columns)
        self.target_name = y.name or "target"
        # GP gets expensive >~5000 rows. Guard against it at the UI level, not here.
        self.model.fit(X.values, y.values)
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X.values)

    def predict_with_std(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """GP-specific: returns (mean, std) for uncertainty-aware plots."""
        mean, std = self.model.predict(X.values, return_std=True)
        return mean, std
