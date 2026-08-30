"""Read-only FastAPI surface over bounded experiment artifacts.

Endpoints never mutate artifacts, resolve every path beneath configured
roots, and cap JSON, image, and trace sizes.  ``POST /runs/stream`` is the
only compute endpoint: it runs the bounded synthetic smoke and emits exactly
one terminal ``result`` SSE event.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Mapping

import anyio
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from drive_vla_world import service
from drive_vla_world.artifact_reader import (
    ArtifactNotFoundError,
    ArtifactTooLargeError,
    artifact_image,
    dataset_image,
)
from drive_vla_world.settings import WorkbenchSettings

app = FastAPI(title="DriveVLA-World Workbench API", version="1.0.0")
settings = WorkbenchSettings.from_env()


class StreamRequest(BaseModel):
    steps: int = Field(default=8, ge=1, le=12)
    seed: int = Field(default=7, ge=0, le=2**31 - 1)


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


@app.exception_handler(ArtifactNotFoundError)
async def _not_found_handler(request: Request, exc: ArtifactNotFoundError) -> JSONResponse:
    return _error(404, str(exc))


@app.exception_handler(ArtifactTooLargeError)
async def _too_large_handler(request: Request, exc: ArtifactTooLargeError) -> JSONResponse:
    return _error(413, str(exc))


@app.exception_handler(ValueError)
async def _invalid_handler(request: Request, exc: ValueError) -> JSONResponse:
    return _error(422, str(exc))


@app.exception_handler(Exception)
async def _dataset_error_handler(request: Request, exc: Exception) -> JSONResponse:
    from drive_vla_world.data.errors import DatasetFileError

    if isinstance(exc, DatasetFileError):
        return _error(422, str(exc))
    return _error(500, "internal error")


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "artifact_root": str(settings.artifact_root),
        "data_root_configured": settings.data_root is not None,
    }


@app.get("/datasets/summary")
def datasets_summary() -> dict[str, Any]:
    return service.datasets_summary(settings)


@app.get("/experiments")
def experiments() -> list[dict[str, Any]]:
    return service.list_experiments(settings)


@app.get("/experiments/{experiment_id}")
def experiment_detail(experiment_id: str) -> dict[str, Any]:
    return service.experiment_detail(settings, experiment_id)


@app.get("/experiments/{experiment_id}/metrics")
def experiment_metrics(experiment_id: str) -> dict[str, Any]:
    return service.experiment_metrics(settings, experiment_id)


@app.get("/experiments/{experiment_id}/failures")
def experiment_failures(experiment_id: str) -> Any:
    return service.experiment_failures(settings, experiment_id)


@app.get("/experiments/{experiment_id}/trace")
def experiment_trace(experiment_id: str) -> Any:
    return service.experiment_trace(settings, experiment_id)


@app.get("/experiments/{experiment_id}/replay")
def experiment_replay(experiment_id: str) -> dict[str, Any]:
    return service.replay_index(settings, experiment_id)


@app.get("/experiments/{experiment_id}/replay/{sample}")
def experiment_replay_sample(experiment_id: str, sample: str) -> dict[str, Any]:
    return service.replay_sample(settings, experiment_id, sample)


@app.get("/experiments/{experiment_id}/trajectory/{sample}")
def experiment_trajectory(experiment_id: str, sample: str) -> dict[str, Any]:
    entry = service.replay_sample(settings, experiment_id, sample)
    return {
        "sample_token": entry["sample_token"],
        "source_label": entry["source_label"],
        "instruction": entry.get("instruction"),
        "instruction_provenance": entry.get("instruction_provenance"),
        "waypoints": entry.get("waypoints"),
        "metrics": entry.get("metrics"),
    }


@app.get("/experiments/{experiment_id}/bev/{horizon}/{sample}")
def experiment_bev(experiment_id: str, horizon: str, sample: str) -> Response:
    entry = service.replay_sample(settings, experiment_id, sample)
    relative = (entry.get("bev") or {}).get(horizon)
    if not relative:
        raise ArtifactNotFoundError(f"horizon {horizon} is not recorded for {sample}")
    return Response(
        content=artifact_image(settings, experiment_id, relative),
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/experiments/{experiment_id}/image")
def experiment_image(experiment_id: str, path: str) -> Response:
    return Response(
        content=artifact_image(settings, experiment_id, path),
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/datasets/image")
def datasets_image(path: str) -> Response:
    return Response(
        content=dataset_image(settings, path),
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/ablations")
def ablations() -> list[dict[str, Any]]:
    return service.ablation_comparisons(settings)


def _sse(event: str, payload: Mapping[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(dict(payload), default=str)}\n\n"


@app.post("/runs/stream")
async def runs_stream(request: StreamRequest) -> StreamingResponse:
    steps = min(request.steps, settings.max_stream_steps)
    run_root = settings.artifact_root / f"smoke-{uuid.uuid4().hex[:12]}"

    async def event_stream() -> AsyncIterator[str]:
        yield _sse("start", {"steps": steps, "seed": request.seed, "source": "synthetic"})
        try:
            def _run() -> dict[str, Any]:
                from drive_vla_world.training.smoke import run_smoke

                result = run_smoke(run_root, steps=steps, seed=request.seed)
                return {"initial_loss": result.initial_loss, "final_loss": result.final_loss, "steps": result.steps, "run_dir": result.run_dir}

            outcome = await anyio.to_thread.run_sync(_run)
            yield _sse("result", {"status": "completed", **outcome})
        except Exception as exc:  # noqa: BLE001 - terminal event must always fire once
            yield _sse("result", {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/")
def root() -> dict[str, str]:
    return {"service": "drive-vla-world workbench", "docs": "/docs"}


class _ApiPrefixedStaticApp:
    """ASGI wrapper: serve the built workbench at / and the API under /api.

    The frontend calls ``/api/...``; requests are rewritten onto the FastAPI
    app so one uvicorn process serves both surfaces without a proxy.
    """

    def __init__(self, api_app: FastAPI, static_dir: Path) -> None:
        from starlette.staticfiles import StaticFiles

        self.api_app = api_app
        self.static = StaticFiles(directory=static_dir, html=True)

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] == "http" and scope.get("path", "").startswith("/api"):
            rewritten = dict(scope)
            rewritten["path"] = scope["path"][len("/api"):] or "/"
            rewritten["root_path"] = scope.get("root_path", "") + "/api"
            await self.api_app(rewritten, receive, send)
            return
        if scope["type"] in {"http", "websocket"} and scope.get("path", "") in {"/health", "/docs", "/openapi.json"}:
            await self.api_app(scope, receive, send)
            return
        await self.static(scope, receive, send)


def _build_asgi() -> Any:
    dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if dist.is_dir():
        return _ApiPrefixedStaticApp(app, dist)
    return app


asgi = _build_asgi()
