"""
Dataset analysis — descriptive stats, null analysis, correlation,
normalization suggestions, and dataset quality scoring.

Python port of dashboard-ia/src/lib/analysis/dataset-analysis.ts, but
using pandas/numpy/scipy natively so it's a fraction of the code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

ColumnType = Literal["numeric", "categorical", "datetime", "boolean"]
NullMechanism = Literal["MCAR", "MAR", "NMAR", "Unknown"]
ImputationMethod = Literal["mean", "median", "mode", "drop_rows", "drop_column", "knn"]


@dataclass
class ColumnStats:
    name: str
    type: ColumnType
    count: int
    null_count: int
    null_percentage: float
    unique_values: int
    # Numeric-only fields
    mean: float | None = None
    median: float | None = None
    mode: float | str | None = None
    std: float | None = None
    variance: float | None = None
    min: float | None = None
    max: float | None = None
    range: float | None = None
    q1: float | None = None
    q3: float | None = None
    iqr: float | None = None
    skewness: float | None = None
    kurtosis: float | None = None
    outlier_count: int | None = None
    outlier_lower_bound: float | None = None
    outlier_upper_bound: float | None = None


@dataclass
class FrequencyBin:
    label: str
    count: int
    percentage: float
    cumulative: float


@dataclass
class NullReport:
    column: str
    null_count: int
    null_percentage: float
    mechanism: NullMechanism
    suggested_imputation: list[ImputationMethod]


@dataclass
class NormalizationSuggestion:
    column: str
    current_range: tuple[float, float]
    current_mean: float
    current_std: float
    suggested_method: Literal["min-max", "z-score", "none"]
    reason: str
    needs_encoding: bool
    encoding_type: Literal["one-hot", "label", "ordinal"] | None = None


@dataclass
class DatasetQuality:
    overall_score: float                # 0..100
    completeness: float                 # 0..100 (non-null %)
    uniqueness: float                   # 0..100 (avg unique ratio)
    consistency: float                  # 0..100 (based on outlier ratio)
    balancedness: float                 # 0..100 (how balanced target distributions look)
    dimensionality: dict[str, float] = field(default_factory=dict)  # rows, columns, ratio
    issues: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)


# ─── Type inference ──────────────────────────────────────────────────────────

def infer_column_type(series: pd.Series) -> ColumnType:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    return "categorical"


# ─── Descriptive stats ───────────────────────────────────────────────────────

def compute_column_stats(df: pd.DataFrame) -> list[ColumnStats]:
    stats_out: list[ColumnStats] = []
    n = len(df)

    for col in df.columns:
        series = df[col]
        col_type = infer_column_type(series)
        non_null = series.dropna()

        base = ColumnStats(
            name=str(col),
            type=col_type,
            count=int(non_null.size),
            null_count=int(series.isna().sum()),
            null_percentage=float(series.isna().mean() * 100) if n else 0.0,
            unique_values=int(non_null.nunique()),
        )

        if col_type == "numeric" and not non_null.empty:
            values = non_null.to_numpy(dtype=float)
            q1, median, q3 = np.percentile(values, [25, 50, 75])
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outlier_mask = (values < lower) | (values > upper)

            base.mean = float(np.mean(values))
            base.median = float(median)
            try:
                mode_result = stats.mode(values, keepdims=False)
                base.mode = float(mode_result.mode)
            except Exception:
                base.mode = None
            base.std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            base.variance = float(np.var(values, ddof=1)) if len(values) > 1 else 0.0
            base.min = float(np.min(values))
            base.max = float(np.max(values))
            base.range = base.max - base.min
            base.q1 = float(q1)
            base.q3 = float(q3)
            base.iqr = float(iqr)
            base.skewness = float(stats.skew(values, bias=False)) if len(values) > 2 else 0.0
            base.kurtosis = float(stats.kurtosis(values, bias=False)) if len(values) > 3 else 0.0
            base.outlier_count = int(outlier_mask.sum())
            base.outlier_lower_bound = float(lower)
            base.outlier_upper_bound = float(upper)
        elif col_type == "categorical" and not non_null.empty:
            mode_val = non_null.mode()
            base.mode = str(mode_val.iloc[0]) if not mode_val.empty else None

        stats_out.append(base)

    return stats_out


# ─── Frequency tables ────────────────────────────────────────────────────────

def compute_frequency_table(
    series: pd.Series, *, max_bins: int = 20, max_categories: int = 50
) -> list[FrequencyBin]:
    non_null = series.dropna()
    if non_null.empty:
        return []

    col_type = infer_column_type(series)

    if col_type == "numeric":
        values = non_null.to_numpy(dtype=float)
        # Freedman-Diaconis for good default bin count
        if len(values) > 1:
            iqr = np.subtract(*np.percentile(values, [75, 25]))
            bin_width = 2 * iqr / (len(values) ** (1 / 3)) if iqr > 0 else 0
            n_bins = (
                min(max_bins, max(5, int(np.ceil((values.max() - values.min()) / bin_width))))
                if bin_width > 0
                else min(max_bins, 10)
            )
        else:
            n_bins = 1
        counts, edges = np.histogram(values, bins=n_bins)
        total = counts.sum()
        bins: list[FrequencyBin] = []
        cumulative = 0.0
        for count, (lo, hi) in zip(counts, zip(edges[:-1], edges[1:])):
            percentage = (count / total) * 100 if total else 0.0
            cumulative += percentage
            bins.append(
                FrequencyBin(
                    label=f"[{lo:.3g}, {hi:.3g})",
                    count=int(count),
                    percentage=float(percentage),
                    cumulative=float(cumulative),
                )
            )
        return bins

    # Categorical / boolean
    value_counts = non_null.astype(str).value_counts().head(max_categories)
    total = value_counts.sum()
    bins = []
    cumulative = 0.0
    for label, count in value_counts.items():
        percentage = (count / total) * 100 if total else 0.0
        cumulative += percentage
        bins.append(
            FrequencyBin(
                label=str(label),
                count=int(count),
                percentage=float(percentage),
                cumulative=float(cumulative),
            )
        )
    return bins


# ─── Correlation matrix ──────────────────────────────────────────────────────

def compute_correlation_matrix(
    df: pd.DataFrame, columns: list[str] | None = None, method: Literal["pearson", "spearman"] = "pearson"
) -> dict[str, Any]:
    numeric_df = df.select_dtypes(include=[np.number])
    if columns:
        numeric_df = numeric_df[[c for c in columns if c in numeric_df.columns]]
    if numeric_df.empty or numeric_df.shape[1] < 2:
        return {"columns": [], "matrix": []}

    corr = numeric_df.corr(method=method).round(4)
    # Replace NaN with None for JSON serialization safety
    return {
        "columns": list(map(str, corr.columns)),
        "matrix": [[(None if pd.isna(v) else float(v)) for v in row] for row in corr.values.tolist()],
        "method": method,
    }


# ─── Null analysis ───────────────────────────────────────────────────────────

def analyze_nulls(df: pd.DataFrame) -> list[NullReport]:
    reports: list[NullReport] = []
    n = len(df)

    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        if null_count == 0:
            continue

        null_pct = (null_count / n) * 100 if n else 0.0
        mechanism = _guess_mechanism(df, col)
        col_type = infer_column_type(series)
        suggestions = _suggest_imputation(col_type, null_pct)

        reports.append(
            NullReport(
                column=str(col),
                null_count=null_count,
                null_percentage=float(null_pct),
                mechanism=mechanism,
                suggested_imputation=suggestions,
            )
        )
    return reports


def _guess_mechanism(df: pd.DataFrame, col: str) -> NullMechanism:
    """
    Very lightweight MCAR/MAR heuristic:
    - If null indicator of `col` correlates with any other column → MAR
    - Otherwise → MCAR (or Unknown if too few rows)
    """
    n = len(df)
    if n < 30:
        return "Unknown"

    null_indicator = df[col].isna().astype(int)
    if null_indicator.sum() == 0 or null_indicator.sum() == n:
        return "MCAR"

    # Check correlation between null_indicator and other numeric columns
    for other in df.columns:
        if other == col:
            continue
        other_series = df[other]
        if not pd.api.types.is_numeric_dtype(other_series):
            continue
        try:
            r, p = stats.pointbiserialr(null_indicator, other_series.fillna(other_series.mean()))
            if abs(r) > 0.2 and p < 0.05:
                return "MAR"
        except Exception:
            continue

    return "MCAR"


def _suggest_imputation(col_type: ColumnType, null_pct: float) -> list[ImputationMethod]:
    if null_pct > 70:
        return ["drop_column"]
    if null_pct > 40:
        return ["drop_column", "knn"] if col_type == "numeric" else ["drop_column", "mode"]
    if col_type == "numeric":
        return ["median", "mean", "knn", "drop_rows"]
    return ["mode", "drop_rows"]


# ─── Normalization suggestions ───────────────────────────────────────────────

def suggest_normalization(stats_list: list[ColumnStats]) -> list[NormalizationSuggestion]:
    out: list[NormalizationSuggestion] = []
    for s in stats_list:
        if s.type == "numeric":
            if s.std is None or s.mean is None or s.min is None or s.max is None:
                continue
            range_val = (s.max - s.min) if s.max is not None else 0.0

            if abs(s.skewness or 0) > 1.5:
                method, reason = "z-score", "Highly skewed distribution — standardization preserves shape"
            elif range_val > 1000 or s.mean > 100:
                method, reason = "min-max", "Large value range — scale to [0, 1] for ML models"
            elif 0 <= (s.min or 0) and (s.max or 0) <= 1:
                method, reason = "none", "Already in [0, 1] range"
            else:
                method, reason = "z-score", "Standard choice for general-purpose ML"

            out.append(
                NormalizationSuggestion(
                    column=s.name,
                    current_range=(float(s.min), float(s.max)),
                    current_mean=float(s.mean),
                    current_std=float(s.std),
                    suggested_method=method,
                    reason=reason,
                    needs_encoding=False,
                )
            )
        elif s.type == "categorical":
            out.append(
                NormalizationSuggestion(
                    column=s.name,
                    current_range=(0.0, float(s.unique_values)),
                    current_mean=0.0,
                    current_std=0.0,
                    suggested_method="none",
                    reason=(
                        "One-hot encoding recommended for ≤10 categories; label encoding otherwise."
                    ),
                    needs_encoding=True,
                    encoding_type="one-hot" if s.unique_values <= 10 else "label",
                )
            )
    return out


# ─── Dataset quality score ───────────────────────────────────────────────────

def compute_dataset_quality(df: pd.DataFrame, stats_list: list[ColumnStats]) -> DatasetQuality:
    n_rows, n_cols = df.shape
    issues: list[str] = []
    recommendations: list[str] = []

    # Completeness
    total_cells = n_rows * n_cols
    null_cells = int(df.isna().sum().sum())
    completeness = (1 - null_cells / total_cells) * 100 if total_cells else 100.0

    # Uniqueness — avg unique/count ratio
    uniqueness_scores = [
        (s.unique_values / s.count) * 100 if s.count else 0 for s in stats_list
    ]
    uniqueness = float(np.mean(uniqueness_scores)) if uniqueness_scores else 0.0

    # Consistency — inverse of outlier ratio (numeric columns only)
    numeric_stats = [s for s in stats_list if s.type == "numeric" and s.outlier_count is not None]
    if numeric_stats:
        total_outliers = sum(s.outlier_count or 0 for s in numeric_stats)
        total_numeric = sum(s.count for s in numeric_stats)
        consistency = (1 - total_outliers / total_numeric) * 100 if total_numeric else 100.0
    else:
        consistency = 100.0

    # Balancedness — for categorical columns, measure entropy
    cat_stats = [s for s in stats_list if s.type == "categorical"]
    if cat_stats:
        balances = []
        for s in cat_stats:
            col = df[s.name].dropna().astype(str)
            if col.empty:
                continue
            probs = col.value_counts(normalize=True).values
            # Normalized entropy: H / log(K)
            if len(probs) > 1:
                h = stats.entropy(probs)
                max_h = np.log(len(probs))
                balances.append((h / max_h) * 100 if max_h else 100)
            else:
                balances.append(0)
        balancedness = float(np.mean(balances)) if balances else 100.0
    else:
        balancedness = 100.0

    # Dimensionality
    ratio = n_rows / n_cols if n_cols else 0
    dimensionality = {"rows": n_rows, "columns": n_cols, "ratio": float(ratio)}

    # Issues + recommendations
    if completeness < 80:
        issues.append(f"High missingness: {null_cells} null cells ({100-completeness:.1f}%)")
        recommendations.append("Review null columns and impute or drop them before training.")
    if n_rows < 50:
        issues.append(f"Very small sample size ({n_rows} rows)")
        recommendations.append("Collect more data or use cross-validation with care.")
    if ratio < 10:
        issues.append("Fewer than 10 rows per column — risk of overfitting.")
        recommendations.append("Reduce features via selection, or regularize heavily.")
    if any((s.unique_values == 1) for s in stats_list):
        constants = [s.name for s in stats_list if s.unique_values == 1]
        issues.append(f"Constant columns detected: {', '.join(constants)}")
        recommendations.append("Drop constant columns — they carry no information.")

    # Overall score — weighted average
    overall = completeness * 0.4 + consistency * 0.3 + balancedness * 0.2 + uniqueness * 0.1

    return DatasetQuality(
        overall_score=float(round(overall, 1)),
        completeness=float(round(completeness, 1)),
        uniqueness=float(round(uniqueness, 1)),
        consistency=float(round(consistency, 1)),
        balancedness=float(round(balancedness, 1)),
        dimensionality=dimensionality,
        issues=issues,
        recommendations=recommendations,
    )
