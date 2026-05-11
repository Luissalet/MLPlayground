"""
Project save/load endpoints. Stubs for now — writes a .mlpx (zip of
parquet + JSON) but keeps the implementation minimal for MVP.
"""
from __future__ import annotations

import io
import json
import tempfile
import time
import zipfile
from pathlib import Path

import joblib
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from core.session import TrainedModel, get_session
from core.models import get_backend

router = APIRouter(prefix="/projects", tags=["projects"])


@router.post("/save")
async def save_project(filename: str = "project"):
    """Serialize the current session to a .mlpx zip file."""
    sess = get_session()
    buffer = io.BytesIO()

    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        manifest = {
            "version": "0.1.0",
            "created_at": time.time(),
            "datasets": [],
            "models": [],
        }

        for ds in sess.list_datasets():
            ds_path = f"datasets/{ds.id}.parquet"
            tmp = io.BytesIO()
            ds.df.to_parquet(tmp, index=False)
            zf.writestr(ds_path, tmp.getvalue())
            manifest["datasets"].append({
                "id": ds.id,
                "name": ds.name,
                "path": ds_path,
                "is_processed": ds.is_processed,
                "report": ds.report,
            })

        for m in sess.list_models():
            model_path = f"models/{m.id}.joblib"
            tmp = io.BytesIO()
            joblib.dump({
                "backend_name": m.backend_name,
                "hyperparameters": m.hyperparameters,
                "model": m.backend.model,
                "feature_names": m.features,
                "target_name": m.target,
            }, tmp)
            zf.writestr(model_path, tmp.getvalue())
            manifest["models"].append({
                "id": m.id,
                "backend": m.backend_name,
                "display_name": m.display_name,
                "features": m.features,
                "target": m.target,
                "hyperparameters": m.hyperparameters,
                "metrics": m.result.metrics,
                "created_at": m.created_at,
                "notes": m.notes,
                "path": model_path,
            })

        zf.writestr("project.json", json.dumps(manifest, indent=2, default=str))

    buffer.seek(0)
    out_name = filename if filename.endswith(".mlpx") else f"{filename}.mlpx"
    return StreamingResponse(
        buffer, media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{out_name}"'},
    )


@router.post("/load")
async def load_project(file: UploadFile = File(...)):
    """Load a .mlpx zip, replacing the current session."""
    import pandas as pd

    data = await file.read()
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise HTTPException(400, "Not a valid .mlpx file.")

    try:
        manifest = json.loads(zf.read("project.json").decode("utf-8"))
    except KeyError:
        raise HTTPException(400, "Project file is missing project.json")

    sess = get_session()
    sess.datasets.clear()
    sess.models.clear()

    # Load datasets
    for ds_meta in manifest.get("datasets", []):
        df = pd.read_parquet(io.BytesIO(zf.read(ds_meta["path"])))
        entry = sess.add_dataset(
            name=ds_meta["name"], df=df, report=ds_meta.get("report", {}),
        )
        # Preserve original id
        sess.datasets[ds_meta["id"]] = sess.datasets.pop(entry.id)
        sess.datasets[ds_meta["id"]].id = ds_meta["id"]
        sess.datasets[ds_meta["id"]].is_processed = ds_meta.get("is_processed", False)

    # Load models
    for m_meta in manifest.get("models", []):
        state = joblib.load(io.BytesIO(zf.read(m_meta["path"])))
        backend = get_backend(state["backend_name"], state["hyperparameters"])
        backend.model = state["model"]
        backend.feature_names = state["feature_names"]
        backend.target_name = state["target_name"]
        backend.is_fitted = True

        # NOTE: we lose train/test residuals on round-trip — that's a trade-off
        # for MVP. Recompute on-demand later if needed.
        from core.models.base import TrainResult
        empty_result = TrainResult(
            metrics=m_meta.get("metrics", {}),
            residuals=[], y_true=[], y_pred=[],
            feature_importance=backend.feature_importance(),
            n_train=0, n_test=0,
        )
        model = TrainedModel(
            id=m_meta["id"], backend_name=m_meta["backend"],
            display_name=m_meta["display_name"],
            features=m_meta["features"], target=m_meta["target"],
            hyperparameters=m_meta["hyperparameters"],
            result=empty_result, backend=backend,
            created_at=m_meta["created_at"], notes=m_meta.get("notes", ""),
        )
        sess.add_model(model)

    return {
        "ok": True,
        "loaded_datasets": len(manifest.get("datasets", [])),
        "loaded_models": len(manifest.get("models", [])),
    }


@router.post("/clear")
async def clear_project():
    sess = get_session()
    with sess.lock:
        sess.datasets.clear()
        sess.models.clear()
    return {"ok": True}
