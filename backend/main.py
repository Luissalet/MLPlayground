"""
ML Playground — Python sidecar entry point.

Launches a FastAPI server on a free localhost port and prints the port to stdout
so the Tauri shell can pick it up. Loopback-only: never exposed to the network.
"""
import logging
import socket
import sys
import os
from contextlib import closing

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.datasets import router as datasets_router
from api.pipeline import router as pipeline_router
from api.models import router as models_router
from api.projects import router as projects_router
from api.health import router as health_router
from core.session import get_session

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
log = logging.getLogger("ml-playground")


def find_free_port() -> int:
    """Return an OS-assigned free TCP port on 127.0.0.1."""
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(("127.0.0.1", 0))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return s.getsockname()[1]


def build_app() -> FastAPI:
    app = FastAPI(
        title="ML Playground Engine",
        version="0.1.0",
        description="Local Python sidecar for ML Playground desktop app.",
    )

    # Tauri uses a custom scheme (tauri://localhost in prod, http://localhost:1420 in dev)
    # Accept anything from localhost / tauri scheme.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],            # safe: server binds to 127.0.0.1 only
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Warm up the singleton session on startup so first request is cheap
    @app.on_event("startup")
    async def _startup() -> None:
        get_session()
        log.info("ML Playground engine ready.")

    app.include_router(health_router)
    app.include_router(datasets_router)
    app.include_router(pipeline_router)
    app.include_router(models_router)
    app.include_router(projects_router)

    return app


app = build_app()


def main() -> None:
    # Port can be pinned via PORT env var (helpful for dev) or auto-assigned.
    port_env = os.environ.get("ML_PLAYGROUND_PORT")
    port = int(port_env) if port_env else find_free_port()

    # CRITICAL: this line is parsed by the Tauri shell to learn the port.
    # Format is stable — do not change without updating src-tauri/src/main.rs.
    print(f"ML_PLAYGROUND_PORT={port}", flush=True)

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=port,
        log_level="info",
        access_log=False,
    )


if __name__ == "__main__":
    main()
