# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `0.1.x` | Yes |

## Reporting a Vulnerability

**Do not report security vulnerabilities through public GitHub issues.**

Please report suspected vulnerabilities privately using **GitHub Security Advisories** (*Security* tab -> *Report a vulnerability*). Include:

- Affected component (`server/` or `sdk/typescript/`) and commit/version
- Minimal reproduction steps or proof-of-concept
- Expected vs. actual security impact

We will acknowledge reports within 5 business days and coordinate a fix before public disclosure.

## Security Model & Boundaries

`kronos-fast-serve` is designed as an **internal/private inference microservice**:

1. **Authentication:** `POST /forecast` requires a non-empty `KRONOS_SERVICE_TOKEN` verified with constant-time comparison (`hmac.compare_digest`). The server refuses to start when the token is empty or whitespace-only. `GET /health` is unauthenticated and exposes only status, device, thread count, and available/loaded model names.
2. **Network Isolation:** Bind the service to loopback (`127.0.0.1`) or a private container network behind TLS if crossing hosts. The Docker image sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` after build time so the running container requires zero outbound network access and runs as non-root user `kronos`.
3. **Input, Concurrency & Resource Limits:** Request bodies are capped at 2 MB (both `Content-Length` and streaming reads return HTTP `413 body_too_large`). Non-finite JSON constants (`NaN`, `Infinity`), huge integer overflows, out-of-range timestamps, and non-contiguous bar series are rejected fail-closed with HTTP `422`. Concurrency is bounded by `InferenceGate` (`429 busy`). Note that a single authenticated `POST /forecast` request scales in CPU time with `paths × horizon` (capped at `100 × 120`, chunked by `KRONOS_MAX_BATCH`); keep `KRONOS_SERVICE_TOKEN` restricted to trusted callers.
4. **Build-Time Weights Supply Chain:** `server/download_models.py` fetches HuggingFace snapshots from the default branch unless revisions are pinned. Verify upstream HuggingFace model revisions and hashes before deploying built images in high-assurance environments.
5. **Credential & Error Hygiene:** HTTP error responses never echo `KRONOS_SERVICE_TOKEN`, unknown field names, or request bar arrays. Server-side inference failure logs record only the exception class and a truncated (`<=300` chars) token-redacted message. The TypeScript SDK never includes `serviceUrl` or `serviceToken` in thrown errors, `getLastError()`, or log metadata.
