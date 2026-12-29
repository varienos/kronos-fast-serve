# kronos-fast-serve

**Bit-equal KV-cached inference, hardened offline FastAPI microservice, and zero-dependency TypeScript SDK for [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos) candlestick foundation models.**

---

## Why `kronos-fast-serve`?

Upstream `shiyu-coder/Kronos` provides strong financial foundation models, but running it in research pipelines or production trading systems hits three practical bottlenecks:

1. **Redundant autoregressive computation:** Upstream `auto_regressive_inference` re-encodes the entire lookback window on *every generated bar* and encodes the same history *once per Monte Carlo path*.
2. **Active dropout during inference:** Upstream model loading leaves both `KronosTokenizer` and `Kronos` in `.train()` mode unless `.eval()` is called explicitly.
3. **No production serving or client layer:** Missing offline Docker packaging, request contiguity/NaN validation, live-over-background concurrency isolation, secret-safe error handling, and deterministic forecast replay caching.

`kronos-fast-serve` solves all three without modifying a single line of upstream `model/`:

- **Drop-in Rotary KV-Cache + Shared-History Decoding (`server/fast_inference.py`):** Encodes shared history once per request and caches per-layer rotary K/V tensors across Kronos's hierarchical two-stage (`s1`/`s2` + `dep_layer.cross_attn`) decoding loop — producing **bit-equal (`0.000e+00` diff)** forecasts when `history + horizon <= max_context`.
- **Hardened Offline Microservice (`server/`):** FastAPI + CPU PyTorch container with build-time HuggingFace weight baking (`HF_HUB_OFFLINE=1`), selectable model subsets (`KRONOS_DOWNLOAD_MODELS`), constant-time Bearer auth, strict OHLC contiguity/NaN/2 MB body validation, and a `live`-over-`background` FIFO priority gate.
- **Zero-Dependency TypeScript SDK (`sdk/typescript/`):** Typed HTTP client with asymmetric in-flight coalescing, TTL caching, fail-closed response validation, deterministic 48-bit SHA-256 seeding, NumPy-matched quantile summaries, and content-addressed replay stores (In-Memory, Metered, and PostgreSQL).

---

## Measured Speedup & Bit-Equal Parity

Measured with [`server/benchmark.py`](server/benchmark.py) inside the offline CPU container (`python:3.12-slim`, CPU PyTorch `2.15.0`, `KRONOS_THREADS=4`, Docker Desktop arm64 Linux VM on Apple Silicon, `bars=400`, `horizon=15`, `paths=30`, `seed=20261127`):

| Model | Context | Upstream (`predict_batch`) | Cached (`fast_inference`) | Speedup | Max Relative Diff | Bit-Equal |
| :--- | :---: | ---: | ---: | :---: | :---: | :---: |
| `Kronos-mini` | 2048 | `26.734 s` | `4.360 s` | **6.13×** | `0.000e+00` | Yes |
| `Kronos-small` | 512 | `208.098 s` | `24.700 s` | **8.43×** | `0.000e+00` | Yes |

> Speedup scales with lookback length, horizon, and sampled path count. Reproduce on your own hardware and CPU/BLAS build with:
>
> ```bash
> docker run --rm --network none -e KRONOS_THREADS=4 --entrypoint python kronos-fast-serve benchmark.py --model small --paths 30
> ```

---

## Three Ways to Use

### 1. Drop-In Python KV-Cache (2 Lines)

If you already run `shiyu-coder/Kronos` directly in Python, attach the cached loop per predictor instance — upstream `model/` stays untouched:

```python
from model import Kronos, KronosPredictor, KronosTokenizer
from fast_inference import attach

tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
tokenizer.eval()
model.eval()

predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=512)
attach(predictor)  # bit-equal cached sampling; auto-falls back if window slides or model.training
```

### 2. Offline Docker / FastAPI Microservice

```bash
cp .env.example .env
# Edit .env and set a strong KRONOS_SERVICE_TOKEN (service refuses to start if empty)

# Optional: bake only the models you need to keep image size small
# KRONOS_DOWNLOAD_MODELS=mini,small docker compose up --build
docker compose up --build
```

Check service health (unauthenticated):

```bash
curl -s http://127.0.0.1:8090/health
# {"status":"ok","device":"cpu","threads":4,"available":["mini","small","base"],"loaded":["mini"]}
```

Request sampled paths (`POST /forecast`, `Authorization: Bearer $KRONOS_SERVICE_TOKEN`):

```json
{
  "model": "small",
  "barMs": 60000,
  "bars": [
    [1764000000000, 60000.0, 60015.0, 59990.0, 60010.0, 8.5, 510085.0]
  ],
  "horizon": 15,
  "paths": 30,
  "temperature": 1.0,
  "topP": 0.9,
  "topK": 0,
  "seed": 20261127,
  "priority": "live"
}
```

Response shape (one value per sampled path):

```json
{
  "model": "small",
  "horizon": 15,
  "paths": 30,
  "lastBarOpenMs": 1764023940000,
  "lastClose": 60120.5,
  "terminalClose": [60142.1, "..."],
  "minLow": [59980.4, "..."],
  "maxHigh": [60210.8, "..."],
  "quoteVolumeSum": [1452000.0, "..."],
  "elapsedMs": 620
}
```

### 3. Zero-Dependency TypeScript SDK (`sdk/typescript`)

```ts
import {
  KronosClient,
  createMemoryKronosForecastStore,
  kronosForecastSeed,
  summarizeKronosForecast,
} from "kronos-fast-serve-sdk";

const store = createMemoryKronosForecastStore();
const config = {
  enabled: true,
  model: "small" as const,
  paths: 30,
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
  barMs: 60_000,
  lastBarOpenMs: bars[bars.length - 1]!.openMs,
  horizon: 15,
  lookback: Math.min(config.lookbackBars, 512),
  config,
});

const forecast = await client.forecast({
  symbol: "BTCUSDT",
  barMs: 60_000,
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
- `bars`: oldest-first, strictly contiguous (`openMs[i] - openMs[i-1] === barMs`), length `64..context`, format `[openMs, open, high, low, close, volume, amount]`. Positive finite prices, `high >= low`, non-negative volume/amount.
- `horizon`: `1..120` · `paths`: `1..100` · `temperature`: `0.1..2.0` (default `1.0`) · `topP`: `0.1..1.0` (default `0.9`) · `topK`: `0..1000` (default `0`) · `seed`: optional integer `0..2^63-1` · `priority`: `"live"` (default) or `"background"`.
- Path extremes include predicted closes (`minLow = min(low.min(), close.min())`, `maxHigh = max(high.max(), close.max())`) so `minLow <= terminalClose <= maxHigh` always holds.
- `quoteVolumeSum` is the raw unclipped horizon sum of the model's `amount` channel per path.

### Concurrency Priority Gate (`server/gate.py`)
- Single inference at a time (process-wide lock, `--workers 1`).
- Up to `KRONOS_MAX_QUEUE` (default `4`) `"live"` requests wait FIFO; overflow receives HTTP `429 {"code":"busy"}`.
- `"background"` requests run **only** when the gate is idle *and* the queue is empty; otherwise they receive an immediate HTTP `429` so backfill/replay traffic never starves live calls.

### Error Codes (No Credential or Payload Echo)

| HTTP | `code` | Meaning |
| :---: | :--- | :--- |
| `401` | `unauthorized` | Missing or invalid Bearer token |
| `422` | `body_too_large`, `invalid_json`, `invalid_body`, `unknown_field`, `invalid_model`, `out_of_range`, `invalid_field`, `invalid_bars*`, `invalid_bar_*`, `bars_not_contiguous`, `invalid_priority` | Validation failure (including non-finite JSON `NaN`/`Infinity` and bodies > 2 MB) |
| `429` | `busy` | Live queue full, or `background` request arrived while occupied |
| `500` | `inference_failed` | Model/runtime error (redacted class + message logged server-side only) |

---

## Verification & Tests

### Server (Pure Python stdlib — zero dependencies)
```bash
python3 server/test_main.py
```

### Server (Full PyTorch Parity & Benchmark inside Docker)
```bash
docker build -t kronos-fast-serve ./server

# Random-weight exact parity + window-slide & training-mode fallback checks (also runs during docker build)
docker run --rm --network none --entrypoint python kronos-fast-serve test_fast_inference.py --require-torch

# End-to-end parity check against unmodified upstream KronosPredictor.predict_batch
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

## Repository Structure

```text
kronos-fast-serve/
├── docker-compose.yml
├── .env.example
├── server/
│   ├── Dockerfile               # Offline image build with selectable KRONOS_DOWNLOAD_MODELS
│   ├── fast_inference.py        # Rotary KV-cache + shared-history decoder (drop-in attach())
│   ├── forecaster.py            # Lazy model loader (.eval() fix) + chunked path sampling
│   ├── gate.py                  # Live-over-background bounded FIFO inference gate
│   ├── validation.py            # Strict pure-Python request & OHLC contiguity validator
│   ├── main.py                  # Hardened FastAPI server
│   ├── download_models.py       # Build-time HuggingFace snapshot downloader
│   ├── parity_check.py          # Bit-equal parity verifier (in-process & HTTP)
│   ├── benchmark.py             # Reproducible upstream vs cached speedup benchmark
│   ├── test_fast_inference.py   # Random-weight PyTorch parity & fallback tests
│   ├── test_main.py             # Validation, gate, HTTP & forecaster contract tests
│   └── model/                   # Verbatim vendored shiyu-coder/Kronos (MIT)
└── sdk/typescript/
    ├── src/
    │   ├── client.ts            # KronosClient, deterministic seeding & replay store keys
    │   ├── forecast.ts          # NumPy-exact quantile & spread distribution summary
    │   ├── store.ts             # In-Memory, Metered & PostgreSQL replay stores
    │   └── index.ts
    ├── sql/
    │   └── kronos_replay_forecasts.sql
    └── test/
```

---

## Attribution & License

- **This project:** [MIT License](LICENSE).
- **Vendored Kronos model (`server/model/`):** Verbatim copy of [`shiyu-coder/Kronos`](https://github.com/shiyu-coder/Kronos) at commit `67b630e67f6a18c9e9be918d9b4337c960db1e9a`, MIT License (`Copyright (c) 2025 ShiYu`). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [`server/model/LICENSE`](server/model/LICENSE).
