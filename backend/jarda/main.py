"""Ponto de entrada FastAPI do Jarda Cognitive Cockpit."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from jarda.api.routes_chat import router as chat_router
from jarda.api.routes_governance import router as gov_router
from jarda.api.routes_graph import router as graph_router
from jarda.api.routes_lab import router as lab_router
from jarda.api.routes_autonomy import router as autonomy_router
from jarda.config import Settings
from jarda.runtime.orchestrator import JardaOrchestrator


def create_app(settings: Settings | None = None, allow_onnx: bool = True) -> FastAPI:
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        orchestrator = JardaOrchestrator(cfg, allow_onnx=allow_onnx)
        await orchestrator.initialize(seed_if_empty=True)
        app.state.orchestrator = orchestrator
        try:
            yield
        finally:
            await orchestrator.close()

    app = FastAPI(
        title="Jarda — Arquitetura Cognitiva Visão + Data + Neurônio Digital",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173", "http://127.0.0.1:8000", "null"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(chat_router)
    app.include_router(graph_router)
    app.include_router(gov_router)
    app.include_router(lab_router)
    app.include_router(autonomy_router)

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok", "app": "jarda"}

    frontend_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if frontend_dist.exists():
        app.mount("/", StaticFiles(directory=frontend_dist.as_posix(), html=True), name="frontend")

    return app


app = create_app()


def run() -> None:
    uvicorn.run("jarda.main:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    run()
