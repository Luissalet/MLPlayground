"""Model training, prediction, and management endpoints."""
from __future__ import annotations

import io
import time
import uuid
from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from core.models import get_backend, list_backends
from core.session import TrainedModel, get_session
from core.training import cross_validate, train_model

router = APIRouter(prefix="/models", tags=["models"])


@router.get("/backends")
async def available_backends():
    """List all model backends with their hyperparameter schemas."""
    return {"backends": list_backends()}


class TrainRequest(BaseModel):
    dataset_id: str
    backend: str                                # e.g. "linear"
    features: list[str]
    target: str
    hyperparameters: dict[str, Any] = {}
    test_size: float = 0.2
    random_state: int = 42
    notes: str = ""


@router.post("/train")
async def train(body: TrainRequest):
    try:
        entry = get_session().get_dataset(body.dataset_id)
    except KeyError:
        raise HTTPException(404, f"Dataset not found: {body.dataset_id}")

    try:
        backend = get_backend(body.backend, body.hyperparameters)
    except ValueError as e:
        raise HTTPException(400, str(e))

    try:
        result = train_model(
            backend, entry.df, body.features, body.target,
            test_size=body.test_size, random_state=body.random_state,
        )
    except Exception as e:
        raise HTTPException(400, f"Training failed: {e}") from e

    model = TrainedModel(
        id=str(uuid.uuid4()),
        backend_name=backend.spec.name,
        display_name=backend.spec.display_name,
        features=body.features,
        target=body.target,
        hyperparameters=backend.hyperparameters,
        result=result,
        backend=backend,
        created_at=time.time(),
        notes=body.notes,
    )
    get_session().add_model(model)

    return {
        "model_id": model.id,
        "backend": model.backend_name,
        "display_name": model.display_name,
        "result": _serialize_result(result),
    }


class CrossValidateRequest(BaseModel):
    dataset_id: str
    backend: str
    features: list[str]
    target: str
    hyperparameters: dict[str, Any] = {}
    n_splits: int = 5
    random_state: int = 42


@router.post("/cross-validate")
async def cv(body: CrossValidateRequest):
    try:
        entry = get_session().get_dataset(body.dataset_id)
    except KeyError:
        raise HTTPException(404, f"Dataset not found: {body.dataset_id}")

    backend = get_backend(body.backend, body.hyperparameters)
    try:
        result = cross_validate(
            backend, entry.df, body.features, body.target,
            n_splits=body.n_splits, random_state=body.random_state,
        )
    except Exception as e:
        raise HTTPException(400, f"Cross-validation failed: {e}") from e
    return result


@router.get("")
async def list_models():
    return {
        "models": [
            {
                "id": m.id,
                "backend": m.backend_name,
                "display_name": m.display_name,
                "features": m.features,
                "target": m.target,
                "hyperparameters": m.hyperparameters,
                "metrics": m.result.metrics,
                "created_at": m.created_at,
                "notes": m.notes,
            }
            for m in get_session().list_models()
        ]
    }


@router.get("/{model_id}")
async def model_detail(model_id: str):
    try:
        m = get_session().get_model(model_id)
    except KeyError:
        raise HTTPException(404, f"Model not found: {model_id}")
    return {
        "id": m.id,
        "backend": m.backend_name,
        "display_name": m.display_name,
        "features": m.features,
        "target": m.target,
        "hyperparameters": m.hyperparameters,
        "result": _serialize_result(m.result),
        "created_at": m.created_at,
        "notes": m.notes,
    }


class PredictRequest(BaseModel):
    model_id: str
    rows: list[dict[str, Any]]


@router.post("/predict")
async def predict(body: PredictRequest):
    import pandas as pd

    try:
        m = get_session().get_model(body.model_id)
    except KeyError:
        raise HTTPException(404, f"Model not found: {body.model_id}")

    X = pd.DataFrame(body.rows)
    missing = [f for f in m.features if f not in X.columns]
    if missing:
        raise HTTPException(400, f"Missing features in input: {missing}")
    X = X[m.features]

    preds = m.backend.predict(X)
    out: dict[str, Any] = {"predictions": preds.tolist()}

    # If this model supports uncertainty, return it.
    if hasattr(m.backend, "predict_with_std"):
        try:
            mean, std = m.backend.predict_with_std(X)
            out["uncertainty"] = std.tolist()
        except Exception:
            pass

    return out


@router.get("/{model_id}/export")
async def export_model(model_id: str):
    """Download the trained model as a joblib file."""
    import joblib

    try:
        m = get_session().get_model(model_id)
    except KeyError:
        raise HTTPException(404, f"Model not found: {model_id}")

    buffer = io.BytesIO()
    joblib.dump({
        "backend_name": m.backend_name,
        "hyperparameters": m.hyperparameters,
        "model": m.backend.model,
        "feature_names": m.features,
        "target_name": m.target,
    }, buffer)
    buffer.seek(0)

    filename = f"{m.backend_name}_{m.id[:8]}.joblib"
    return StreamingResponse(
        buffer, media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.delete("/{model_id}")
async def delete_model(model_id: str):
    get_session().delete_model(model_id)
    return {"ok": True}


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _serialize_result(result) -> dict[str, Any]:
    return {
        "metrics": result.metrics,
        "residuals": result.residuals,
        "y_true": result.y_true,
        "y_pred": result.y_pred,
        "feature_importance": result.feature_importance,
        "training_time_seconds": result.training_time_seconds,
        "n_train": result.n_train,
        "n_test": result.n_test,
    }
