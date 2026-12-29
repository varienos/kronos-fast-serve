## Summary

<!-- Describe what changed and why. -->

## Verification

- [ ] `server/model/` remains an unmodified verbatim copy of upstream `shiyu-coder/Kronos`
- [ ] `ruff check --config server/pyproject.toml server/` passes
- [ ] `python3 server/test_main.py --require-http` passes
- [ ] `python3 server/test_fast_inference.py --require-torch` passes (required for any inference/cache change)
- [ ] `cd sdk/typescript && npm run typecheck && npm test && npm run build` passes
- [ ] No tokens, secrets, or unverified benchmark numbers were introduced
- [ ] Documentation / `CHANGELOG.md` updated where applicable
