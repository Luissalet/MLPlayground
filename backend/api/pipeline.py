"""Pipeline execution endpoint."""
from __future__ import annotations

from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from core.pipeline import (
    PipelineEdge,
    PipelineNode,
    execute_pipeline,
)
from core.session import get_session

router = APIRouter(prefix="/pipeline", tags=["pipeline"])


class PipelineNodeSchema(BaseModel):
    id: str
    type: str
    config: dict[str, Any] = {}


class PipelineEdgeSchema(BaseModel):
    source: str
    target: str


class RunPipelineRequest(BaseModel):
    dataset_id: str
    nodes: list[PipelineNodeSchema]
    edges: list[PipelineEdgeSchema]
    save_as: str | None = None                 # If set, saves processed DF back to session


@router.post("/run")
async def run_pipeline(body: RunPipelineRequest):
    try:
        entry = get_session().get_dataset(body.dataset_id)
    except KeyError:
        raise HTTPException(404, f"Dataset not found: {body.dataset_id}")

    nodes = [PipelineNode(id=n.id, type=n.type, config=n.config) for n in body.nodes]
    edges = [PipelineEdge(source=e.source, target=e.target) for e in body.edges]

    result = execute_pipeline(nodes, edges, entry.df)
    response: dict[str, Any] = {
        "success": result.success,
        "error": result.error,
        "node_results": {nid: asdict(nr) for nid, nr in result.node_results.items()},
        "normalization_factors": [asdict(f) for f in result.normalization_factors],
    }
    if result.success and result.data is not None:
        response["preview"] = {
            "columns": [str(c) for c in result.data.columns],
            "rows_total": len(result.data),
            "rows": result.data.head(50).where(result.data.head(50).notna(), None).to_dict(orient="records"),
        }
        if body.save_as:
            saved = get_session().add_dataset(
                name=body.save_as, df=result.data, report={"source": "pipeline", "parent_id": body.dataset_id},
            )
            saved.is_processed = True
            response["saved_dataset_id"] = saved.id

    return response
