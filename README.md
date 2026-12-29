# kronos-fast-serve

[![CI](https://github.com/varienos/kronos-fast-serve/actions/workflows/ci.yml/badge.svg)](https://github.com/varienos/kronos-fast-serve/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**KV-cached inference, hardened offline FastAPI microservice, and zero-dependency TypeScript SDK for [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos) candlestick foundation models.**

---

## Why `kronos-fast-serve`?

Upstream `shiyu-coder/Kronos` provides strong financial foundation models, but running it in research pipelines or production trading systems hits three practical bottlenecks:

1. **Redundant autoregressive computation:** Upstream `auto_regressive_inference` re-encodes the entire lookback window on *every generated bar* and encodes the same history *once per Monte Carlo path*.
2. **Active dropout during inference:** Upstream model loading leaves both `KronosTokenizer` and `Kronos` in `.train()` mode unless `.eval()` is called explicitly.
3. **No production serving or client layer:** Missing offline Docker packaging, strict OHLC contiguity/overflow validation, live-over-background concurrency isolation, secret-safe error handling, and deterministic forecast replay caching.

`kronos-fast-serve` solves all three without modifying a single line of upstream `model/`:

- **Drop-in Rotary KV-Cache + Shared-History Decoding (`server/fast_inference.py`):** Encodes shared history once per request and caches per-layer rotary K/V tensors across Kronos's hierarchical two-stage (`s1`/`s2` + `dep_layer.cross_attn`) decoding loop while `history + horizon <= max_context` (falling back automatically to upstream when the window slides or `model.training` is true).
- **Hardened Offline Microservice (`server/`):** FastAPI + CPU PyTorch container with build-time HuggingFace weight baking (`HF_HUB_OFFLINE=1`), selectable model subsets (`KRONOS_DOWNLOAD_MODELS` + `available_models.json` manifest), constant-time Bearer auth, strict OHLC contiguity/overflow validation, HTTP `413` 2 MB streaming cap, and a `live`-over-`background` FIFO priority gate.
- **Zero-Dependency TypeScript SDK (`sdk/typescript/`):** Typed HTTP client (Node.js `>=20` runtime, zero runtime npm dependencies) with content-addressed TTL caching, asymmetric `live`/`background` in-flight coalescing, fail-closed response validation, deterministic 48-bit SHA-256 seeding, NumPy-matched quantile summaries, and pluggable replay stores (In-Memory, Metered, PostgreSQL).

---

## Measured Speedup & Parity

Measured with [`server/benchmark.py`](server/benchmark.py) inside the offline CPU container (`python:3.12-slim`, CPU PyTorch `2.15.0`, `KRONOS_THREADS=4`, Docker Desktop arm64 Linux VM on Apple Silicon, `bars=400`, `horizon=15`, `paths=30`, `seed=20261127`):

| Model | Context | Upstream (`predict_batch`) | Cached (`fast_inference`) | Speedup | Max Relative Diff | Exact Bit-Equal |
| :--- | :---: | ---: | ---: | :---: | :---: | :---: |
| `Kronos-mini` | 2048 | `26.734 s` | `4.360 s` | **6.13×** | `0.000e+00` | Yes |
| `Kronos-small` | 512 | `208.098 s` | `24.700 s` | **8.43×** | `0.000e+00` | Yes |

> **Parity scope note:** Bit-equality (`0.000e+00`) above was verified on the listed CPU PyTorch build and fixed seed/thread settings using `parity_check.py` (all 4 output series) and `benchmark.py`. `test_fast_inference.py` exercises random-weight models across batch/window shapes against a `1e-4` relative tolerance; floating-point operation order on other hardware or PyTorch builds may differ within tolerance. Reproduce on your own machine with:
>
> ```bash
> docker run --rm --network none -e KRONOS_THREADS=4 --entrypoint python kronos-fast-serve benchmark.py --model small --paths 30
> ```

---

## Three Ways to Use

### 1. Drop-In Python KV-Cache (2 Lines)

Run from `server/` (or set `PYTHONPATH=server`) alongside `shiyu-coder/Kronos` dependencies — upstream `server/model/` stays untouched:

```bash
PYTHONPATH=server python3 - <<'PY'
from model import Kronos, KronosPredictor, KronosTokenizer
from fast_inference import attach

tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
tokenizer.eval()
model.eval()

predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=512)
attach(predictor)  # KV-cached sampling; auto-falls back if window slides or model.training
print("KV-cache attached:", predictor.max_context)
PY
```

### 2. Offline Docker / FastAPI Microservice

```bash
cp .env.example .env
# Edit .env and set a strong KRONOS_SERVICE_TOKEN (service refuses to start if empty)

# Optional: bake only the models you need to keep image size small
# KRONOS_DOWNLOAD_MODELS=mini,small docker compose up --build
docker compose up --build
```

Check service health (unauthenticated — reports only models baked into this image):

```bash
curl -s http://127.0.0.1:8090/health
# {"status":"ok","device":"cpu","threads":4,"available":["mini","small","base"],"loaded":["mini"]}
```

Send a valid runnable `POST /forecast` request (generates 64 contiguous synthetic 1-minute bars):

```bash
python3 - <<'PY' | curl -sS -X POST http://127.0.0.1:8090/forecast \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${KRONOS_SERVICE_TOKEN}" \
  --data-binary @-
import json, math
bar_ms, start_ms, price = 60_000, 1_764_000_000_000, 60_000.0
bars = []
for i in range(64):
    close = price + math.sin(i / 8.0) * 15.0
    bars.append([start_ms + i * bar_ms, price, max(price, close) + 5.0, min(price, close) - 5.0, close, 8.5, 8.5 * close])
    price = close
print(json.dumps({
    "model": "mini", "barMs": bar_ms, "bars": bars, "horizon": 15,
    "paths": 2, "temperature": 1.0, "topP": 0.9, "topK": 0, "seed": 20261127, "priority": "live"
}))
PY
```

Response shape (one value per sampled path; `paths: 2` example):

```json
{
  "model": "mini",
  "horizon": 15,
  "paths": 2,
  "lastBarOpenMs": 1764003780000,
  "lastClose": 60120.5,
  "terminalClose": [60142.1, 60095.4],
  "minLow": [59980.4, 59960.0],
  "maxHigh": [60210.8, 60180.2],
  "quoteVolumeSum": [1452000.0, 1398400.0],
  "elapsedMs": 620
}
```

### 3. Zero-Dependency TypeScript SDK (`sdk/typescript`)

Runtime requires Node.js `>=20` (development test runner Vitest 5 requires Node.js `>=22.12`).

```ts
import {
  KronosClient,
  createMemoryKronosForecastStore,
  kronosForecastSeed,
  summarizeKronosForecast,
  type KronosBar,
} from "kronos-fast-serve-sdk";

const barMs = 60_000;
const startMs = 1_764_000_000_000;
const bars: KronosBar[] = Array.from({ length: 120 }, (_, i) => {
  const open = 60_000 + Math.sin(i / 10) * 100;
  const close = open + (i % 2 === 0 ? 12 : -8);
  return {
    openMs: startMs + i * barMs,
    open,
    high: Math.max(open, close) + 15,
    low: Math.min(open, close) - 15,
    close,
    volume: 10,
    quoteVolume: 10 * close,
  };
});

const store = createMemoryKronosForecastStore();
const config = {
  enabled: true,
  model: "mini" as const,
  paths: 10,
  lookbackBars: 400,
  temperature: 1.0,
  topP: 0.9,
  topK: 0,
  timeoutMs: 30_000,
  cacheTtlSeconds: 60,
  serviceUrl: "http://127.0.0.1:8090",
  serviceToken: process.env.KRONOS_SERVICE_TOKEN ?? null,
};

const client = new KronosClient({
  getConfig: () => config,
  forecastStore: { store, read: true, awaitPut: true },
});

const seed = kronosForecastSeed({
  symbol: "BTCUSDT",
  barMs,
  lastBarOpenMs: bars[bars.length - 1]!.openMs,
  horizon: 15,
  lookback: Math.min(config.lookbackBars, 2048),
  config,
});

const forecast = await client.forecast({
  symbol: "BTCUSDT",
  barMs,
  bars,
  horizon: 15,
  seed,
  priority: "live",
});

const summary = summarizeKronosForecast(forecast, "long");
console.log({
  upShare: summary.upShare,
  medianTerminalReturnPct: summary.medianTerminalReturnPct,
  spreadPct: summary.spreadPct,
  p10AdversePrice: summary.adverseExtremeQuantile(0.1),
});
```

For durable backtest/live replay parity, apply [`sdk/typescript/sql/kronos_replay_forecasts.sql`](sdk/typescript/sql/kronos_replay_forecasts.sql) and pass any `pg.Pool` to `createPostgresKronosForecastStore(pool)`.

---

## Supported Models

| `model` | HuggingFace Model | Tokenizer | Context Window (bars) |
| :--- | :--- | :--- | :---: |
| `mini` | `NeoQuasar/Kronos-mini` | `NeoQuasar/Kronos-Tokenizer-2k` | `2048` |
| `small` | `NeoQuasar/Kronos-small` | `NeoQuasar/Kronos-Tokenizer-base` | `512` |
| `base` | `NeoQuasar/Kronos-base` | `NeoQuasar/Kronos-Tokenizer-base` | `512` |

---

## API Contract & Runtime Safety

### Request Rules (`POST /forecast`)
- `bars`: oldest-first, strictly contiguous (`openMs[i] - openMs[i-1] === barMs`), length `64..context`, format `[openMs, open, high, low, close, volume, amount]`. Positive finite prices, `high >= low`, non-negative volume/amount, timestamps within `0..9_223_372_036_000` (including the projected horizon).
- `horizon`: `1..120` · `paths`: `1..100` · `temperature`: `0.1..2.0` (default `1.0`) · `topP`: `0.1..1.0` (default `0.9`) · `topK`: `0..1000` (default `0`) · `seed`: optional integer `0..2^63-1` (`0..2^53-1` in JavaScript SDK) · `priority`: `"live"` (default) or `"background"`.
- Path extremes include predicted closes (`minLow = min(low.min(), close.min())`, `maxHigh = max(high.max(), close.max())`) so `0 < minLow <= terminalClose <= maxHigh` always holds (non-positive or non-finite sampled prices fail closed with HTTP `500 inference_failed`).
- `quoteVolumeSum` is the raw unclipped horizon sum of the model's `amount` channel per path.

### Concurrency Priority Gate (`server/gate.py`)
- Single inference at a time (process-wide lock, `--workers 1`).
- Up to `KRONOS_MAX_QUEUE` (default `4`) `"live"` requests wait FIFO; overflow receives HTTP `429 {"code":"busy"}`.
- `"background"` requests run **only** when the gate is idle *and* the queue is empty; otherwise they receive an immediate HTTP `429` so backfill/replay traffic never starves live calls.

### Error Codes (No Credential, Field-Name, or Payload Echo)

| HTTP | `code` | Meaning |
| :---: | :--- | :--- |
| `401` | `unauthorized` | Missing or invalid Bearer token |
| `413` | `body_too_large` | Request body exceeds 2 MB (checked via `Content-Length` and streaming reads) |
| `422` | `invalid_json`, `invalid_body`, `unknown_field`, `invalid_model`, `model_not_available`, `missing_field`, `invalid_field`, `out_of_range`, `invalid_bars*`, `invalid_bar_*`, `bars_not_contiguous`, `invalid_priority` | Validation failure (including non-finite JSON `NaN`/`Infinity`, huge integer overflows, and unbaked subset models) |
| `429` | `busy` | Live queue full, or `background` request arrived while occupied |
| `500` | `inference_failed` | Model/runtime error (redacted class + message logged server-side only) |

---

## Verification & Tests

### Server (Pure Python `>=3.12` stdlib — zero dependencies)
```bash
python3 server/test_main.py
```

### Server (With FastAPI + HTTPX contract checks & Ruff)
```bash
ruff check --config server/pyproject.toml server/
python3 server/test_main.py --require-http
```

### Server (Full PyTorch Parity & Benchmark inside Docker)
```bash
docker build -t kronos-fast-serve ./server

# Random-weight parity + window-slide & training-mode fallback checks (also runs during docker build)
docker run --rm --network none --entrypoint python kronos-fast-serve test_fast_inference.py --require-torch

# End-to-end 4-series parity check against unmodified upstream KronosPredictor.predict_batch
docker run --rm --network none -e KRONOS_THREADS=4 --entrypoint python kronos-fast-serve parity_check.py --model mini

# Reproducible local speedup benchmark
docker run --rm --network none -e KRONOS_THREADS=4 --entrypoint python kronos-fast-serve benchmark.py --model small --paths 30
```

### TypeScript SDK
```bash
cd sdk/typescript
npm ci
npm run typecheck
npm test
npm run build
```

---

## Community, Security & License

- **License:** [MIT License](LICENSE)
- **Third-Party Attribution & Model Weights:** [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) (vendored `shiyu-coder/Kronos` at commit `67b630e67f6a18c9e9be918d9b4337c960db1e9a`, MIT License)
- **Contributing:** [CONTRIBUTING.md](CONTRIBUTING.md)
- **Code of Conduct:** [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)
- **Security Policy:** [SECURITY.md](SECURITY.md)
- **Changelog:** [CHANGELOG.md](CHANGELOG.md)
