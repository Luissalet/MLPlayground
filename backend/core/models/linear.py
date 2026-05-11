"""Linear / Ridge / Lasso / ElasticNet regression."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge

from .base import ModelBackend, ModelSpec


class LinearBackend(ModelBackend):
    spec = ModelSpec(
        name="linear",
        display_name="Linear Regression",
        description=(
            "Simple, interpretable baseline. Assumes a linear relationship "
            "between features and target. Good starting point for any regression problem."
        ),
        supports_feature_importance=True,
        default_hyperparameters={
            "variant": "ols",         # ols | ridge | lasso | elasticnet
            "alpha": 1.0,             # regularization strength (ridge/lasso/en)
            "l1_ratio": 0.5,          # ElasticNet only
            "fit_intercept": True,
        },
        hyperparameter_schema=[
            {
                "name": "variant", "type": "select",
                "options": ["ols", "ridge", "lasso", "elasticnet"],
                "label": "Variant",
                "help": "OLS = classic. Ridge/Lasso/ElasticNet add regularization to prevent overfitting.",
            },
            {"name": "alpha", "type": "float", "min": 0.0, "max": 100.0, "default": 1.0,
             "label": "Regularization strength (α)",
             "help": "Ignored for OLS. Higher = stronger penalty on large coefficients."},
            {"name": "l1_ratio", "type": "float", "min": 0.0, "max": 1.0, "default": 0.5,
             "label": "L1 ratio (ElasticNet only)",
             "help": "0 = Ridge, 1 = Lasso, in-between = mix."},
            {"name": "fit_intercept", "type": "bool", "default": True, "label": "Fit intercept"},
        ],
    )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LinearBackend":
        variant = self.hyperparameters["variant"]
        alpha = self.hyperparameters["alpha"]
        fit_intercept = self.hyperparameters["fit_intercept"]

        if variant == "ridge":
            self.model = Ridge(alpha=alpha, fit_intercept=fit_intercept)
        elif variant == "lasso":
            self.model = Lasso(alpha=alpha, fit_intercept=fit_intercept, max_iter=10000)
        elif variant == "elasticnet":
            self.model = ElasticNet(
                alpha=alpha,
                l1_ratio=self.hyperparameters["l1_ratio"],
                fit_intercept=fit_intercept,
                max_iter=10000,
            )
        else:
            self.model = LinearRegression(fit_intercept=fit_intercept)

        self.feature_names = list(X.columns)
        self.target_name = y.name or "target"
        self.model.fit(X.values, y.values)
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X.values)

    def feature_importance(self) -> dict[str, float]:
        # Use absolute standardized coefficients as a proxy for importance
        coefs = self.model.coef_
        abs_coefs = np.abs(coefs)
        total = abs_coefs.sum() or 1.0
        return {name: float(v / total) for name, v in zip(self.feature_names, abs_coefs)}
