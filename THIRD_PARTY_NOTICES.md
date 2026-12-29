# Third-Party Notices

This repository vendors an unmodified copy of the upstream Kronos model definition
under `server/model/`:

- **Project:** [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos)
- **Commit:** `67b630e67f6a18c9e9be918d9b4337c960db1e9a`
- **License:** MIT License (`Copyright (c) 2025 ShiYu`)
- **Verbatim license file:** `server/model/LICENSE`

`server/model/` is intentionally kept unchanged; the KV-cache sampling loop in
`server/fast_inference.py` attaches per predictor instance at runtime so
`server/parity_check.py` and `server/benchmark.py` can always compare directly
against the unmodified upstream implementation.
