"""Gradient Boosting Regressor (scikit-learn implementation — NOT XGBoost)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from .base import ModelBackend, ModelSpec


class GradientBoostingBackend(ModelBackend):
    spec = ModelSpec(
        name="gradient_boosting",
        display_name="Gradient Boosting",
        description=(
            "Trees built sequentially, each correcting the errors of the previous. "
            "Often slightly more accurate than Random Forest on tabular data, "
            "but more sensitive to hyperparameters and slower to train."
        ),
        supports_feature_importance=True,
        default_hyperparameters={
            "n_estimators": 100,
            "learning_rate": 0.1,
            "max_depth": 3,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "subsample": 1.0,
            "random_state": 42,
        },
        hyperparameter_schema=[
            {"name": "n_estimators", "type": "int", "min": 10, "max": 1000, "default": 100,
             "label": "Number of boosting stages"},
            {"name": "learning_rate", "type": "float", "min": 0.001, "max": 1.0, "default": 0.1,
             "label": "Learning rate",
             "help": "Smaller = need more trees, but less overfitting. 0.1 is a good default."},
            {"name": "max_depth", "type": "int", "min": 1, "max": 15, "default": 3,
             "label": "Max tree depth",
             "help": "Gradient boosting works best with shallow trees (3-5)."},
            {"name": "min_samples_split", "type": "int", "min": 2, "max": 50, "default": 2,
             "label": "Min samples to split"},
            {"name": "min_samples_leaf", "type": "int", "min": 1, "max": 50, "default": 1,
             "label": "Min samples per leaf"},
            {"name": "subsample", "type": "float", "min": 0.1, "max": 1.0, "default": 1.0,
             "label": "Subsample fraction",
             "help": "<1.0 enables stochastic gradient boosting for regularization."},
            {"name": "random_state", "type": "int", "default": 42, "label": "Random seed"},
        ],
    )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GradientBoostingBackend":
        hp = self.hyperparameters
        self.model = GradientBoostingRegressor(
            n_estimators=hp["n_estimators"],
            learning_rate=hp["learning_rate"],
            max_depth=hp["max_depth"],
            min_samples_split=hp["min_samples_split"],
            min_samples_leaf=hp["min_samples_leaf"],
            subsample=hp["subsample"],
            random_state=hp["random_state"],
        )
        self.feature_names = list(X.columns)
        self.target_name = y.name or "target"
        self.model.fit(X.values, y.values)
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X.values)

    def feature_importance(self) -> dict[str, float]:
        imps = self.model.feature_importances_
        return {name: float(v) for name, v in zip(self.feature_names, imps)}
