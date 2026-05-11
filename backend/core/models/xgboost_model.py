"""XGBoost Regressor backend."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import ModelBackend, ModelSpec


class XGBoostBackend(ModelBackend):
    spec = ModelSpec(
        name="xgboost",
        display_name="XGBoost",
        description=(
            "Highly optimized gradient boosting implementation. Often the best "
            "tabular regression model out of the box. Handles missing values natively."
        ),
        supports_feature_importance=True,
        default_hyperparameters={
            "n_estimators": 200,
            "learning_rate": 0.1,
            "max_depth": 6,
            "min_child_weight": 1,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "reg_alpha": 0.0,
            "reg_lambda": 1.0,
            "random_state": 42,
        },
        hyperparameter_schema=[
            {"name": "n_estimators", "type": "int", "min": 10, "max": 2000, "default": 200,
             "label": "Number of boosting rounds"},
            {"name": "learning_rate", "type": "float", "min": 0.001, "max": 1.0, "default": 0.1,
             "label": "Learning rate (eta)"},
            {"name": "max_depth", "type": "int", "min": 1, "max": 20, "default": 6,
             "label": "Max tree depth"},
            {"name": "min_child_weight", "type": "int", "min": 1, "max": 20, "default": 1,
             "label": "Min child weight",
             "help": "Higher = more conservative / less overfitting."},
            {"name": "subsample", "type": "float", "min": 0.1, "max": 1.0, "default": 1.0,
             "label": "Row subsample per tree"},
            {"name": "colsample_bytree", "type": "float", "min": 0.1, "max": 1.0, "default": 1.0,
             "label": "Column subsample per tree"},
            {"name": "reg_alpha", "type": "float", "min": 0.0, "max": 10.0, "default": 0.0,
             "label": "L1 regularization (alpha)"},
            {"name": "reg_lambda", "type": "float", "min": 0.0, "max": 10.0, "default": 1.0,
             "label": "L2 regularization (lambda)"},
            {"name": "random_state", "type": "int", "default": 42, "label": "Random seed"},
        ],
    )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "XGBoostBackend":
        # Import lazily — XGBoost is one of the heaviest deps we include.
        from xgboost import XGBRegressor

        hp = self.hyperparameters
        self.model = XGBRegressor(
            n_estimators=hp["n_estimators"],
            learning_rate=hp["learning_rate"],
            max_depth=hp["max_depth"],
            min_child_weight=hp["min_child_weight"],
            subsample=hp["subsample"],
            colsample_bytree=hp["colsample_bytree"],
            reg_alpha=hp["reg_alpha"],
            reg_lambda=hp["reg_lambda"],
            random_state=hp["random_state"],
            n_jobs=-1,
            verbosity=0,
        )
        self.feature_names = list(X.columns)
        self.target_name = y.name or "target"
        self.model.fit(X.values, y.values)
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X.values)

    def feature_importance(self) -> dict[str, float]:
        # 'gain' is the most common measure
        imps = self.model.feature_importances_
        return {name: float(v) for name, v in zip(self.feature_names, imps)}
