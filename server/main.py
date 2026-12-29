"""kronos-fast-serve — Hardened FastAPI wrapper around the Kronos candlestick model.

Contract (JSON over HTTP):
  GET  /health    -> {status, device, threads, available, loaded}   (no auth)
  POST /forecast  -> sampled price paths                            (Bearer KRONOS_SERVICE_TOKEN)

The service refuses to start without KRONOS_SERVICE_TOKEN.
"""

from __future__ import annotations

import hmac
import json
import os
import time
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


def create_app(
    *,
    token: str | None = None,
    forecaster: Any | None = None,
    max_queue: int | None = None,
    threads: int | None = None,
) -> FastAPI:
    token = (os.environ.get("KRONOS_SERVICE_TOKEN", "") if token is None else token).strip()
    if not token:
        # Never echo any value; an empty token simply refuses to start.
        raise RuntimeError("KRONOS_SERVICE_TOKEN is required")
    if max_queue is None:
        max_queue = int(os.environ.get("KRONOS_MAX_QUEUE", "4"))
    if threads is None:
        threads = int(os.environ.get("KRONOS_THREADS", "4"))
    if forecaster is None:
        forecaster = Forecaster(threads=threads, max_batch=int(os.environ.get("KRONOS_MAX_BATCH", "32")))

    gate = InferenceGate(max_queue)
    app = FastAPI(title="kronos-fast-serve", docs_url=None, redoc_url=None, openapi_url=None)

    preload = [m.strip() for m in os.environ.get("KRONOS_PRELOAD", "").split(",") if m.strip()]
    for name in preload:
        if name not in MODELS:
            raise RuntimeError("KRONOS_PRELOAD contains an unknown model name")

    @app.on_event("startup")
    def _preload() -> None:  # pragma: no cover - exercised in the container
        for name in preload:
            forecaster.predictor(name)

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
            return _error(422, "body_too_large", "request body exceeds 2 MB")
        chunks: list[bytes] = []
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > MAX_BODY_BYTES:
                return _error(422, "body_too_large", "request body exceeds 2 MB")
            chunks.append(chunk)
        try:
            payload = json.loads(b"".join(chunks), parse_constant=_reject_constant)
        except (ValueError, UnicodeDecodeError):
            return _error(422, "invalid_json", "body is not valid JSON")

        try:
            req = validate_forecast(payload)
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


app = create_app()
