# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Subset-model image manifest (`available_models.json` + `KRONOS_AVAILABLE_MODELS`) enforcing consistent `/health` reporting, `KRONOS_PRELOAD` checks, and `422 model_not_available` validation.
- Strict `--require-http` and `--require-forecaster` flags on `server/test_main.py`, plus CPU PyTorch parity, Ruff linting, and TypeScript `npm pack` tarball smoke checks in GitHub Actions CI.
- Full GitHub Community Standards files (`CODE_OF_CONDUCT.md`, `SECURITY.md`, Issue Forms, PR template, `CHANGELOG.md`, `dependabot.yml`, `.editorconfig`, `server/pyproject.toml`).

### Changed
- Oversized request bodies (> 2 MB, both `Content-Length` and chunked streams) now return HTTP `413 Payload Too Large` (`code: "body_too_large"`), mapped to `invalid_request` in `KronosClient`.
- `server/main.py` now uses FastAPI `lifespan` instead of deprecated `@app.on_event("startup")` and launches cleanly via `uvicorn main:create_app --factory`.
- `server/parity_check.py` now checks all four output series (`terminalClose`, `minLow`, `maxHigh`, `quoteVolumeSum`) with matching `max_batch` chunking and `numpy` + `torch` seeding.
- `sdk/typescript` `KronosClient` TTL cache and in-flight coalescing keys are now content-addressed (`kronosForecastStoreKey`) while preserving asymmetric `|live` / `|background` isolation, and local input validation matches `server/validation.py`.

### Fixed
- **Data-loss guard:** `createPostgresKronosForecastStore().purgeOlderThanDays()` now throws `RangeError` on non-integer or `< 1` values (preventing `0.5 -> Math.floor(0.5) = 0` from deleting all cached rows).
- **Validation overflow:** Huge JSON integers (e.g., `10**400`) and timestamps exceeding pandas' year-2262 nanosecond bound now fail closed with HTTP `422` instead of HTTP `500`.
- **Startup bounds:** `KRONOS_MAX_BATCH <= 0`, `KRONOS_THREADS <= 0`, and `KRONOS_MAX_QUEUE < 0` fail fast at startup and in `Forecaster.__init__`.
- Unknown-field validation errors no longer reflect caller-supplied field names; `KronosClient` guards error code parsing against token reflection.
- Removed redundant `init: true` from `docker-compose.yml` (`tini` is already the container entrypoint).

## [0.1.0] - 2026-12-29

### Added
- Drop-in rotary KV-cache and shared-history decoder (`server/fast_inference.py`) for `shiyu-coder/Kronos` with bit-equal parity (`0.000e+00` measured on `mini` and `small`).
- Offline FastAPI + CPU PyTorch microservice (`server/`) with build-time HuggingFace weight baking, selectable `KRONOS_DOWNLOAD_MODELS`, constant-time Bearer auth, `live`-over-`background` FIFO priority gate, `parity_check.py`, and `benchmark.py`.
- Zero-dependency TypeScript SDK (`sdk/typescript/`) with `KronosClient`, deterministic 48-bit SHA-256 seeding, NumPy-matched `summarizeKronosForecast`, and In-Memory / Metered / PostgreSQL replay cache stores.
