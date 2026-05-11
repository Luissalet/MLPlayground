"""Random Forest Regressor backend."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from .base import ModelBackend, ModelSpec


class RandomForestBackend(ModelBackend):
    spec = ModelSpec(
        name="random_forest",
        display_name="Random Forest",
        description=(
            "Ensemble of decision trees. Handles non-linear relationships, "
            "mixed feature types, and requires little tuning. A strong default choice."
        ),
        supports_feature_importance=True,
        default_hyperparameters={
            "n_estimators": 100,
            "max_depth": None,          # None = grow until pure
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "max_features": "sqrt",
            "bootstrap": True,
            "random_state": 42,
        },
        hyperparameter_schema=[
            {"name": "n_estimators", "type": "int", "min": 10, "max": 1000, "default": 100,
             "label": "Number of trees",
             "help": "More trees = more accurate but slower. 100 is a good default."},
            {"name": "max_depth", "type": "int", "min": 1, "max": 50, "default": None, "nullable": True,
             "label": "Max depth (empty = unlimited)",
             "help": "Deeper trees overfit more. Try 5-20 for small data."},
            {"name": "min_samples_split", "type": "int", "min": 2, "max": 50, "default": 2,
             "label": "Min samples to split a node"},
            {"name": "min_samples_leaf", "type": "int", "min": 1, "max": 50, "default": 1,
             "label": "Min samples per leaf"},
            {"name": "max_features", "type": "select",
             "options": ["sqrt", "log2", "all"], "default": "sqrt",
             "label": "Features considered per split"},
            {"name": "random_state", "type": "int", "default": 42, "label": "Random seed"},
        ],
    )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RandomForestBackend":
        hp = self.hyperparameters
        mf = hp["max_features"]
        self.model = RandomForestRegressor(
            n_estimators=hp["n_estimators"],
            max_depth=hp["max_depth"],
            min_samples_split=hp["min_samples_split"],
            min_samples_leaf=hp["min_samples_leaf"],
            max_features=None if mf == "all" else mf,
            bootstrap=hp["bootstrap"],
            random_state=hp["random_state"],
            n_jobs=-1,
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
