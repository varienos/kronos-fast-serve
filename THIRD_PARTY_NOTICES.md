# Third-Party Notices

## Vendored Source (`server/model/`)

This repository vendors an unmodified copy of the upstream Kronos model definition
under `server/model/`:

- **Project:** [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos)
- **Commit:** `67b630e67f6a18c9e9be918d9b4337c960db1e9a`
- **License:** MIT License (`Copyright (c) 2025 ShiYu`)
- **Verbatim license file:** [`server/model/LICENSE`](server/model/LICENSE)

`server/model/` is intentionally kept unchanged; the KV-cache sampling loop in
`server/fast_inference.py` attaches per predictor instance at runtime so
`server/parity_check.py` and `server/benchmark.py` can always compare directly
against the unmodified upstream implementation.

## Pretrained Model Weights (Downloaded at Build Time)

This repository does **not** commit pretrained model weight binaries. During
`docker build`, `server/download_models.py` downloads selected HuggingFace
repositories via `huggingface_hub.snapshot_download` (default branch unless
pinned):

- `NeoQuasar/Kronos-mini` + `NeoQuasar/Kronos-Tokenizer-2k`
- `NeoQuasar/Kronos-small` + `NeoQuasar/Kronos-Tokenizer-base`
- `NeoQuasar/Kronos-base` + `NeoQuasar/Kronos-Tokenizer-base`

Before redistributing a built container image containing baked weights, verify
the current model-card license terms and exact HuggingFace revisions for each
downloaded repository.
