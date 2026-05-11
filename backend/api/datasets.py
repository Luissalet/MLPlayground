"""Dataset loading, profiling, and preview endpoints."""
from __future__ import annotations

import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from pydantic import BaseModel

from core.analysis import (
    analyze_nulls,
    compute_column_stats,
    compute_correlation_matrix,
    compute_dataset_quality,
    compute_frequency_table,
    suggest_normalization,
)
from core.parsing import load_dataframe
from core.session import get_session

router = APIRouter(prefix="/datasets", tags=["datasets"])


class DatasetSummary(BaseModel):
    id: str
    name: str
    rows: int
    cols: int
    columns: list[str]
    is_processed: bool
    parse_report: dict[str, Any]


@router.post("/upload", response_model=DatasetSummary)
async def upload_dataset(file: UploadFile = File(...)):
    """Upload a CSV/Excel/Parquet file and create a dataset in the session."""
    if not file.filename:
        raise HTTPException(400, "No filename provided.")

    # Write upload to a temp file so pandas can seek
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        df, report = load_dataframe(tmp_path)
    except Exception as e:
        raise HTTPException(400, f"Failed to parse file: {e}") from e
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    entry = get_session().add_dataset(
        name=file.filename, df=df, report=asdict(report),
    )
    return DatasetSummary(
        id=entry.id,
        name=entry.name,
        rows=len(df),
        cols=len(df.columns),
        columns=[str(c) for c in df.columns],
        is_processed=entry.is_processed,
        parse_report=entry.report,
    )


@router.get("", response_model=list[DatasetSummary])
async def list_datasets():
    return [
        DatasetSummary(
            id=e.id, name=e.name, rows=len(e.df), cols=len(e.df.columns),
            columns=[str(c) for c in e.df.columns],
            is_processed=e.is_processed, parse_report=e.report,
        )
        for e in get_session().list_datasets()
    ]


@router.get("/{dataset_id}/preview")
async def preview_dataset(
    dataset_id: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
):
    """Paginated preview of the raw dataset."""
    try:
        entry = get_session().get_dataset(dataset_id)
    except KeyError:
        raise HTTPException(404, f"Dataset not found: {dataset_id}")
    df = entry.df.iloc[offset:offset + limit]
    # Replace NaN with None for JSON safety
    records = df.where(df.notna(), None).to_dict(orient="records")
    return {
        "total_rows": int(len(entry.df)),
        "columns": [str(c) for c in entry.df.columns],
        "rows": records,
    }


@router.get("/{dataset_id}/profile")
async def profile_dataset(dataset_id: str):
    """Full EDA report: per-column stats, nulls, normalization, quality score."""
    try:
        entry = get_session().get_dataset(dataset_id)
    except KeyError:
        raise HTTPException(404, f"Dataset not found: {dataset_id}")
    df = entry.df
    stats_list = compute_column_stats(df)
    null_reports = analyze_nulls(df)
    norm_suggestions = suggest_normalization(stats_list)
    quality = compute_dataset_quality(df, stats_list)

    return {
        "stats": [asdict(s) for s in stats_list],
        "nulls": [asdict(n) for n in null_reports],
        "normalization": [asdict(n) for n in norm_suggestions],
        "quality": asdict(quality),
    }


@router.get("/{dataset_id}/frequency")
async def frequency(
    dataset_id: str,
    column: str = Query(...),
    max_bins: int = Query(20, ge=1, le=200),
):
    try:
        entry = get_session().get_dataset(dataset_id)
    except KeyError:
        raise HTTPException(404, f"Dataset not found: {dataset_id}")
    if column not in entry.df.columns:
        raise HTTPException(400, f"Column not found: {column}")
    bins = compute_frequency_table(entry.df[column], max_bins=max_bins)
    return {"column": column, "bins": [asdict(b) for b in bins]}


class CorrelationRequest(BaseModel):
    columns: list[str] | None = None
    method: str = "pearson"


@router.post("/{dataset_id}/correlation")
async def correlation(dataset_id: str, body: CorrelationRequest):
    try:
        entry = get_session().get_dataset(dataset_id)
    except KeyError:
        raise HTTPException(404, f"Dataset not found: {dataset_id}")
    if body.method not in {"pearson", "spearman"}:
        raise HTTPException(400, "method must be 'pearson' or 'spearman'")
    return compute_correlation_matrix(entry.df, columns=body.columns, method=body.method)


@router.delete("/{dataset_id}")
async def delete_dataset(dataset_id: str):
    get_session().delete_dataset(dataset_id)
    return {"ok": True}
