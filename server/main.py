"""kronos-fast-serve — Hardened FastAPI wrapper around the Kronos candlestick model.

Contract (JSON over HTTP):
  GET  /health    -> {status, device, threads, available, loaded}   (no auth)
  POST /forecast  -> sampled price paths                            (Bearer KRONOS_SERVICE_TOKEN)

Run via factory so importing this module never requires secrets:
  uvicorn main:create_app --factory --host 0.0.0.0 --port 8000 --workers 1
"""

from __future__ import annotations

import hmac
import json
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from forecaster import Forecaster
from gate import Busy, InferenceGate
from validation import MAX_BODY_BYTES, MODELS, ValidationError, validate_forecast


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite JSON constant {name}")


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"code": code, "message": message})


def _bearer_ok(header: str | None, token: str) -> bool:
    if not header or not header.lower().startswith("bearer "):
        return False
    supplied = header[7:].strip().encode("utf-8")
    return hmac.compare_digest(supplied, token.encode("utf-8"))


def _parse_int_env(name: str, default: int, *, minimum: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        value = default
    else:
        try:
            value = int(raw.strip())
        except ValueError as exc:
            raise RuntimeError(f"{name} must be an integer >= {minimum}") from exc
    if value < minimum:
        raise RuntimeError(f"{name} must be >= {minimum}")
    return value


def create_app(
    *,
    token: str | None = None,
    forecaster: Any | None = None,
    max_queue: int | None = None,
    threads: int | None = None,
    max_batch: int | None = None,
) -> FastAPI:
    token = (os.environ.get("KRONOS_SERVICE_TOKEN", "") if token is None else token).strip()
    if not token:
        # Never echo any value; an empty token simply refuses to start.
        raise RuntimeError("KRONOS_SERVICE_TOKEN is required")

    if max_queue is None:
        max_queue = _parse_int_env("KRONOS_MAX_QUEUE", 4, minimum=0)
    elif isinstance(max_queue, bool) or not isinstance(max_queue, int) or max_queue < 0:
        raise RuntimeError("max_queue must be an integer >= 0")

    if threads is None:
        threads = _parse_int_env("KRONOS_THREADS", 4, minimum=1)
    elif isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise RuntimeError("threads must be an integer >= 1")

    if max_batch is None:
        max_batch = _parse_int_env("KRONOS_MAX_BATCH", 32, minimum=1)
    elif isinstance(max_batch, bool) or not isinstance(max_batch, int) or max_batch < 1:
        raise RuntimeError("max_batch must be an integer >= 1")

    if forecaster is None:
        forecaster = Forecaster(threads=threads, max_batch=max_batch)

    available_models = list(forecaster.available)
    preload = [m.strip() for m in os.environ.get("KRONOS_PRELOAD", "").split(",") if m.strip()]
    for name in preload:
        if name not in MODELS:
            raise RuntimeError("KRONOS_PRELOAD contains an unknown model name")
        if name not in available_models:
            raise RuntimeError(f"KRONOS_PRELOAD model '{name}' is not available in this server instance")

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:  # pragma: no cover - exercised on startup
        for name in preload:
            forecaster.predictor(name)
        yield

    gate = InferenceGate(max_queue)
    app = FastAPI(title="kronos-fast-serve", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "device": forecaster.device,
            "threads": threads,
            "available": forecaster.available,
            "loaded": forecaster.loaded,
        }

    @app.post("/forecast")
    async def forecast(request: Request) -> JSONResponse:
        if not _bearer_ok(request.headers.get("authorization"), token):
            return _error(401, "unauthorized", "missing or invalid bearer token")

        declared = request.headers.get("content-length")
        if declared is not None and declared.isdigit() and int(declared) > MAX_BODY_BYTES:
            return _error(413, "body_too_large", "request body exceeds 2 MB")
        chunks: list[bytes] = []
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > MAX_BODY_BYTES:
                return _error(413, "body_too_large", "request body exceeds 2 MB")
            chunks.append(chunk)
        try:
            payload = json.loads(b"".join(chunks), parse_constant=_reject_constant)
        except (ValueError, UnicodeDecodeError):
            return _error(422, "invalid_json", "body is not valid JSON")

        try:
            req = validate_forecast(payload, available_models=forecaster.available)
        except ValidationError as exc:
            return _error(422, exc.code, exc.message)

        def run() -> dict:
            with gate.slot(req.priority):
                return forecaster.forecast(req)

        try:
            result = await run_in_threadpool(run)
        except Busy:
            return _error(429, "busy", "inference queue is full")
        except Exception as exc:
            # Class + redacted message only: never log the token or request payloads.
            import logging

            detail = str(exc).replace(token, "[redacted]")[:300]
            logging.getLogger("kronos").error("inference failed: %s: %s", type(exc).__name__, detail)
            return _error(500, "inference_failed", "inference failed")
        return JSONResponse(content=result)

    app.state.gate = gate
    app.state.started_at = time.time()
    return app
