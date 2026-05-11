"""
Pipeline executor — transforms a DAG of preprocessing nodes into a clean
pandas DataFrame, and records normalization factors so they can be
re-applied at prediction time.

Direct conceptual port of dashboard-ia/src/lib/analysis/pipeline-executor.ts,
but pandas-native so each transform is a few lines instead of hand-rolled loops.
"""
from __future__ import annotations

import logging
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

NodeType = Literal[
    "source",
    "impute",
    "normalize",
    "one_hot",
    "drop_columns",
    "filter_rows",
    "remove_outliers",
    "rename_columns",
    "math_column",
    "output",
]


@dataclass
class NormalizationFactor:
    """Enough data to re-apply the normalization at inference time."""
    column: str
    method: Literal["min-max", "z-score"]
    min: float
    max: float
    mean: float
    std: float


@dataclass
class PipelineNode:
    id: str
    type: NodeType
    config: dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineEdge:
    source: str
    target: str


@dataclass
class NodeResult:
    rows: int
    cols: int
    status: Literal["ok", "error"] = "ok"
    error: str | None = None


@dataclass
class PipelineResult:
    success: bool
    data: pd.DataFrame | None
    node_results: dict[str, NodeResult]
    normalization_factors: list[NormalizationFactor]
    error: str | None = None


# ─── Individual transforms ───────────────────────────────────────────────────

def _resolve_numeric_columns(df: pd.DataFrame, specified: list[str] | None) -> list[str]:
    if specified:
        return [c for c in specified if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    return df.select_dtypes(include=[np.number]).columns.tolist()


def apply_impute(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    method = config.get("imputeMethod", "mean")
    columns = _resolve_numeric_columns(df, config.get("imputeColumns"))
    out = df.copy()

    if method == "drop_rows":
        return out.dropna(subset=columns).reset_index(drop=True)

    for col in columns:
        if out[col].isna().sum() == 0:
            continue
        if method == "mean":
            fill = out[col].mean()
        elif method == "median":
            fill = out[col].median()
        elif method == "mode":
            mode_vals = out[col].mode()
            fill = mode_vals.iloc[0] if not mode_vals.empty else 0
        elif method == "zero":
            fill = 0
        else:
            raise ValueError(f"Unknown impute method: {method}")
        out[col] = out[col].fillna(fill)

    return out


def apply_normalize(
    df: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, list[NormalizationFactor]]:
    method = config.get("normMethod", "z-score")
    columns = _resolve_numeric_columns(df, config.get("normColumns"))
    out = df.copy()
    factors: list[NormalizationFactor] = []

    for col in columns:
        series = out[col].astype(float)
        col_min, col_max = float(series.min()), float(series.max())
        col_mean, col_std = float(series.mean()), float(series.std(ddof=0) or 1.0)

        if method == "min-max":
            denom = (col_max - col_min) or 1.0
            out[col] = (series - col_min) / denom
        elif method == "z-score":
            out[col] = (series - col_mean) / (col_std or 1.0)
        else:
            raise ValueError(f"Unknown norm method: {method}")

        factors.append(
            NormalizationFactor(
                column=col, method=method, min=col_min, max=col_max,
                mean=col_mean, std=col_std,
            )
        )

    return out, factors


def apply_one_hot(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    columns = config.get("oneHotColumns", [])
    columns = [c for c in columns if c in df.columns]
    if not columns:
        return df
    return pd.get_dummies(df, columns=columns, dtype=int)


def apply_drop_columns(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    columns = [c for c in config.get("dropColumns", []) if c in df.columns]
    return df.drop(columns=columns)


def apply_filter_rows(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    col = config.get("filterColumn")
    op = config.get("filterOp", ">")
    raw_value = config.get("filterValue")

    if col not in df.columns:
        return df

    if op == "not_null":
        return df[df[col].notna()].reset_index(drop=True)

    # Try to coerce value to the column's dtype
    series = df[col]
    try:
        if pd.api.types.is_numeric_dtype(series):
            value = float(raw_value)
        else:
            value = raw_value
    except (TypeError, ValueError):
        return df

    ops = {
        ">":  lambda s, v: s > v,
        "<":  lambda s, v: s < v,
        ">=": lambda s, v: s >= v,
        "<=": lambda s, v: s <= v,
        "==": lambda s, v: s == v,
        "!=": lambda s, v: s != v,
    }
    if op not in ops:
        return df
    return df[ops[op](series, value)].reset_index(drop=True)


def apply_remove_outliers(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    method = config.get("outlierMethod", "iqr")
    threshold = config.get("outlierThreshold", 1.5 if method == "iqr" else 3.0)
    columns = _resolve_numeric_columns(df, config.get("outlierColumns"))

    mask = pd.Series(True, index=df.index)
    for col in columns:
        series = df[col]
        if method == "iqr":
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            lo, hi = q1 - threshold * iqr, q3 + threshold * iqr
            mask &= series.between(lo, hi, inclusive="both")
        elif method == "zscore":
            mean, std = series.mean(), series.std(ddof=0)
            if std == 0:
                continue
            z = (series - mean) / std
            mask &= z.abs() <= threshold

    return df[mask].reset_index(drop=True)


def apply_rename_columns(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    mapping = config.get("renameMap", {})
    return df.rename(columns=mapping)


def apply_math_column(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    new_name = config.get("mathNewName")
    expression = config.get("mathExpression", "")
    if not new_name or not expression:
        return df

    # Very restricted eval: we map col(Name) references to df["Name"], then
    # evaluate the arithmetic with pandas eval for safety + speed.
    local_env = {col: df[col] for col in df.columns}
    # Replace col(X) with the column reference syntax
    expr = expression
    import re
    expr = re.sub(r"col\(([^)]+)\)", lambda m: f"df[{m.group(1).strip()!r}]", expr)

    try:
        out = df.copy()
        out[new_name] = eval(expr, {"__builtins__": {}, "df": df, "np": np})
        return out
    except Exception as e:
        raise ValueError(f"Math column expression failed: {e}") from e


# ─── DAG execution ───────────────────────────────────────────────────────────

def topological_sort(nodes: list[PipelineNode], edges: list[PipelineEdge]) -> list[PipelineNode]:
    indeg: dict[str, int] = {n.id: 0 for n in nodes}
    graph: dict[str, list[str]] = defaultdict(list)
    for e in edges:
        graph[e.source].append(e.target)
        indeg[e.target] = indeg.get(e.target, 0) + 1

    queue = deque([nid for nid, d in indeg.items() if d == 0])
    order: list[str] = []
    while queue:
        nid = queue.popleft()
        order.append(nid)
        for child in graph[nid]:
            indeg[child] -= 1
            if indeg[child] == 0:
                queue.append(child)

    if len(order) != len(nodes):
        raise ValueError("Pipeline contains a cycle")

    id_to_node = {n.id: n for n in nodes}
    return [id_to_node[nid] for nid in order]


def execute_pipeline(
    nodes: list[PipelineNode],
    edges: list[PipelineEdge],
    source_data: pd.DataFrame,
) -> PipelineResult:
    results: dict[str, NodeResult] = {}
    norm_factors: list[NormalizationFactor] = []
    node_outputs: dict[str, pd.DataFrame] = {}

    # Build parent map
    parents: dict[str, list[str]] = defaultdict(list)
    for e in edges:
        parents[e.target].append(e.source)

    try:
        ordered = topological_sort(nodes, edges)
    except ValueError as e:
        return PipelineResult(success=False, data=None, node_results={},
                              normalization_factors=[], error=str(e))

    final_df: pd.DataFrame | None = None

    for node in ordered:
        try:
            # Source nodes seed from the loaded dataset
            if node.type == "source":
                df = source_data.copy()
            else:
                parent_ids = parents.get(node.id, [])
                if not parent_ids:
                    raise ValueError(f"Node {node.id} ({node.type}) has no parent")
                # Single-input assumption for simplicity
                df = node_outputs[parent_ids[0]].copy()

            # Dispatch
            if node.type == "source" or node.type == "output":
                pass  # no transform
            elif node.type == "impute":
                df = apply_impute(df, node.config)
            elif node.type == "normalize":
                df, factors = apply_normalize(df, node.config)
                norm_factors.extend(factors)
            elif node.type == "one_hot":
                df = apply_one_hot(df, node.config)
            elif node.type == "drop_columns":
                df = apply_drop_columns(df, node.config)
            elif node.type == "filter_rows":
                df = apply_filter_rows(df, node.config)
            elif node.type == "remove_outliers":
                df = apply_remove_outliers(df, node.config)
            elif node.type == "rename_columns":
                df = apply_rename_columns(df, node.config)
            elif node.type == "math_column":
                df = apply_math_column(df, node.config)
            else:
                raise ValueError(f"Unknown node type: {node.type}")

            node_outputs[node.id] = df
            results[node.id] = NodeResult(rows=len(df), cols=len(df.columns), status="ok")

            if node.type == "output":
                final_df = df

        except Exception as e:
            log.exception("Pipeline node %s failed", node.id)
            results[node.id] = NodeResult(rows=0, cols=0, status="error", error=str(e))
            return PipelineResult(
                success=False, data=None, node_results=results,
                normalization_factors=norm_factors, error=f"Node '{node.id}' failed: {e}"
            )

    # If no output node was present, use the last-executed node's output
    if final_df is None and node_outputs:
        final_df = node_outputs[ordered[-1].id]

    return PipelineResult(
        success=True, data=final_df, node_results=results,
        normalization_factors=norm_factors,
    )
