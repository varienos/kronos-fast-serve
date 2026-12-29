# Contributing

Contributions that preserve **parity with upstream Kronos**, **offline/fail-closed runtime safety**, and **zero runtime bloat** are welcome. Please also review our [Code of Conduct](CODE_OF_CONDUCT.md) and [Security Policy](SECURITY.md).

## Requirements

- **Python server:** Python `>=3.12` (stdlib-only for validation/gate tests; `fastapi` + `httpx` for HTTP contract tests; `server/requirements.txt` for PyTorch parity tests; `ruff` for linting)
- **TypeScript SDK:** Node.js `>=20` at runtime; Node.js `>=22.12` for running the Vitest 5 dev test suite

## Ground Rules

1. **Keep `server/model/` verbatim.** Do not patch files under `server/model/`; attach optimizations in `server/fast_inference.py` so `parity_check.py` and `benchmark.py` continue to compare against unmodified upstream code.
2. **Prove parity on every inference change.** Run `python server/test_fast_inference.py --require-torch` and `python server/parity_check.py --model mini` (plus `small` and `base` when touching attention/cache code).
3. **Never leak secrets or caller data.** Error responses and logs must never echo `KRONOS_SERVICE_TOKEN`, unknown field names, or raw bar arrays.
4. **Verify server, linter, and SDK before opening a PR:**
   - Lint: `ruff check --config server/pyproject.toml server/`
   - Server contract tests: `python3 server/test_main.py --require-http`
   - Local server dev run: `KRONOS_SERVICE_TOKEN=dev-token uvicorn main:create_app --factory --app-dir server --host 127.0.0.1 --port 8000 --workers 1`
   - TypeScript SDK: `cd sdk/typescript && npm run typecheck && npm test && npm run build`
