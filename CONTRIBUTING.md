# Contributing

Contributions that preserve **bit-equal parity with upstream Kronos**, **offline/fail-closed runtime safety**, and **zero runtime bloat** are welcome.

## Ground Rules

1. **Keep `server/model/` verbatim.** Do not patch files under `server/model/`; attach optimizations in `server/fast_inference.py` so `parity_check.py` and `benchmark.py` continue to compare against unmodified upstream code.
2. **Prove parity on every inference change.** Run `python test_fast_inference.py --require-torch` and `python parity_check.py --model mini` (plus `small` and `base` when touching attention/cache code).
3. **Never leak secrets or request data.** Error responses and logs must never echo `KRONOS_SERVICE_TOKEN` or raw bar arrays.
4. **Verify both server and SDK.**
   - Server contract tests: `python3 server/test_main.py`
   - TypeScript SDK: `cd sdk/typescript && npm run typecheck && npm test && npm run build`
