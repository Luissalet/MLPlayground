"""
In-memory session state — holds the currently loaded dataset, pipeline
output, and trained models. Single-user desktop app, so a process-global
singleton is the simplest correct thing.
"""
from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .models.base import ModelBackend, TrainResult


@dataclass
class DatasetEntry:
    id: str
    name: str
    df: pd.DataFrame
    report: dict[str, Any]                     # from ParseReport
    is_processed: bool = False                 # True once run through a pipeline


@dataclass
class TrainedModel:
    id: str
    backend_name: str
    display_name: str
    features: list[str]
    target: str
    hyperparameters: dict[str, Any]
    result: TrainResult
    backend: ModelBackend
    created_at: float                          # unix seconds
    notes: str = ""


@dataclass
class Session:
    datasets: dict[str, DatasetEntry] = field(default_factory=dict)
    models: dict[str, TrainedModel] = field(default_factory=dict)
    pipelines: dict[str, dict[str, Any]] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    # ─── Datasets ────────────────────────────────────────────────────────────
    def add_dataset(self, name: str, df: pd.DataFrame, report: dict[str, Any]) -> DatasetEntry:
        with self.lock:
            ds_id = str(uuid.uuid4())
            entry = DatasetEntry(id=ds_id, name=name, df=df, report=report)
            self.datasets[ds_id] = entry
            return entry

    def get_dataset(self, dataset_id: str) -> DatasetEntry:
        with self.lock:
            if dataset_id not in self.datasets:
                raise KeyError(f"Dataset not found: {dataset_id}")
            return self.datasets[dataset_id]

    def list_datasets(self) -> list[DatasetEntry]:
        with self.lock:
            return list(self.datasets.values())

    def delete_dataset(self, dataset_id: str) -> None:
        with self.lock:
            self.datasets.pop(dataset_id, None)

    # ─── Models ──────────────────────────────────────────────────────────────
    def add_model(self, model: TrainedModel) -> None:
        with self.lock:
            self.models[model.id] = model

    def get_model(self, model_id: str) -> TrainedModel:
        with self.lock:
            if model_id not in self.models:
                raise KeyError(f"Model not found: {model_id}")
            return self.models[model_id]

    def list_models(self) -> list[TrainedModel]:
        with self.lock:
            return list(self.models.values())

    def delete_model(self, model_id: str) -> None:
        with self.lock:
            self.models.pop(model_id, None)


# Module-level singleton
_session: Session | None = None
_session_lock = threading.Lock()


def get_session() -> Session:
    global _session
    if _session is None:
        with _session_lock:
            if _session is None:
                _session = Session()
    return _session
