"""
Smoke tests for the MVP slice: parse → analyze → pipeline → train → predict.

Run with:  pytest -xvs

These are *not* exhaustive — they just assert the happy path is wired up
so a broken import or signature change gets caught early.
"""
from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from core.analysis import (  # noqa: E402
    analyze_nulls,
    compute_column_stats,
    compute_dataset_quality,
    suggest_normalization,
)
from core.models.registry import get_backend, list_backends  # noqa: E402
from core.parsing import load_dataframe  # noqa: E402
from core.pipeline import PipelineEdge, PipelineNode, execute_pipeline  # noqa: E402
from core.training import train_model  # noqa: E402


@pytest.fixture
def toy_df() -> pd.DataFrame:
    """A small synthetic regression dataset: y = 2*a + 3*b + noise."""
    rng = np.random.default_rng(42)
    n = 200
    a = rng.normal(0, 1, n)
    b = rng.normal(0, 1, n)
    cat = rng.choice(["x", "y", "z"], n)
    y = 2 * a + 3 * b + rng.normal(0, 0.5, n)
    # Drop a few nulls to exercise imputation / null analysis
    a_with_nulls = a.copy()
    a_with_nulls[::37] = np.nan
    return pd.DataFrame({"a": a_with_nulls, "b": b, "cat": cat, "y": y})


def test_parsing_csv_roundtrip(toy_df: pd.DataFrame) -> None:
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w") as tmp:
        toy_df.to_csv(tmp.name, index=False)
        path = tmp.name
    df, report = load_dataframe(path)
    assert len(df) == len(toy_df)
    assert set(df.columns) == set(toy_df.columns)
    assert report.encoding is not None


def test_analysis_pipeline(toy_df: pd.DataFrame) -> None:
    stats = compute_column_stats(toy_df)
    assert len(stats) == toy_df.shape[1]

    null_rep = analyze_nulls(toy_df)
    # "a" has nulls, others don't
    assert any(n.column == "a" and n.null_count > 0 for n in null_rep)

    norm = suggest_normalization(stats)
    assert isinstance(norm, list)

    quality = compute_dataset_quality(toy_df, stats)
    assert 0 <= quality.overall_score <= 100


def test_pipeline_executes(toy_df: pd.DataFrame) -> None:
    nodes = [
        PipelineNode(id="src", type="source", config={}),
        PipelineNode(
            id="imp",
            type="impute",
            config={"imputeMethod": "mean", "imputeColumns": ["a"]},
        ),
        PipelineNode(
            id="oh",
            type="one_hot",
            config={"oneHotColumns": ["cat"]},
        ),
        PipelineNode(id="out", type="output", config={}),
    ]
    edges = [
        PipelineEdge(source="src", target="imp"),
        PipelineEdge(source="imp", target="oh"),
        PipelineEdge(source="oh", target="out"),
    ]
    result = execute_pipeline(nodes, edges, toy_df)
    assert result.success, result.error
    assert result.data is not None
    # No nulls in "a" after impute
    assert result.data["a"].isna().sum() == 0
    # One-hot expanded "cat"
    cat_cols = [c for c in result.data.columns if c.startswith("cat_")]
    assert len(cat_cols) >= 2


@pytest.mark.parametrize("backend_name", ["linear", "random_forest"])
def test_training_produces_reasonable_r2(toy_df: pd.DataFrame, backend_name: str) -> None:
    clean = toy_df.dropna()
    backend = get_backend(backend_name, {})
    result = train_model(
        backend, clean, features=["a", "b"], target="y",
        test_size=0.25, random_state=0,
    )
    # y is linear in a, b + small noise → both models should nail it
    assert result.metrics["r2"] > 0.85, result.metrics
    # Sanity: predict returns the right shape
    preds = backend.predict(clean[["a", "b"]].head(5))
    assert len(preds) == 5


def test_all_registered_backends_smoke(toy_df: pd.DataFrame) -> None:
    """Every backend in the registry must at least fit + predict."""
    clean = toy_df.dropna()
    specs = list_backends()
    assert len(specs) >= 4  # linear, rf, gbr, gp, mlp, xgb

    for spec in specs:
        if spec["name"] == "xgboost":
            # XGBoost is an optional heavy dep — skip if not installed
            try:
                import xgboost  # noqa: F401
            except ImportError:
                continue
        backend = get_backend(spec["name"], {})
        # Use small hyperparams for speed where applicable
        if spec["name"] in {"random_forest", "gradient_boosting", "xgboost"}:
            backend.hyperparameters["n_estimators"] = 10
        result = train_model(
            backend, clean, features=["a", "b"], target="y",
            test_size=0.25, random_state=0,
        )
        assert "r2" in result.metrics, f"{spec['name']}: no r2 metric"
