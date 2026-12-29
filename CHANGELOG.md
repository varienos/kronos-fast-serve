# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-29

### Added
- Drop-in rotary KV-cache and shared-history decoder (`server/fast_inference.py`) for `shiyu-coder/Kronos` with bit-equal parity verified on `Kronos-mini` and `Kronos-small`.
- Hardened offline FastAPI + CPU PyTorch microservice (`server/`) with build-time HuggingFace weight baking (`HF_HUB_OFFLINE=1`), selectable subset downloads (`KRONOS_DOWNLOAD_MODELS` + `available_models.json` manifest), constant-time Bearer auth, `live`-over-`background` FIFO priority gate, HTTP `413` 2 MB streaming cap, strict OHLC/overflow/2262 validation, FastAPI `lifespan`, `uvicorn main:create_app --factory`, 4-series `parity_check.py`, and reproducible `benchmark.py`.
- Zero-dependency TypeScript SDK (`sdk/typescript/`) with content-addressed TTL caching, immutable bar snapshots, asymmetric `live`/`background` in-flight coalescing, deterministic 48-bit SHA-256 seeding, NumPy-matched `summarizeKronosForecast`, and In-Memory / Metered / PostgreSQL replay stores (with fail-closed positive-integer `purgeOlderThanDays`).
- GitHub Actions CI (Ruff lint, mandatory `--require-http` & `--require-forecaster`, CPU PyTorch KV-cache parity, TypeScript typecheck/Vitest/build/`npm pack` consumer smoke test) and full GitHub Community Standards files.

[Unreleased]: https://github.com/varienos/kronos-fast-serve/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/varienos/kronos-fast-serve/releases/tag/v0.1.0
