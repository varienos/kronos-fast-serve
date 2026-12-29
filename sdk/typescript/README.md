# kronos-fast-serve-sdk

Zero-dependency TypeScript HTTP client, deterministic 48-bit SHA-256 seeding, NumPy-matched quantile distribution summary, and content-addressed replay cache stores (In-Memory, Metered, PostgreSQL) for [`kronos-fast-serve`](../../README.md).

## Requirements

- **Runtime:** Node.js `>=20` (ESM, uses `node:crypto` and built-in `fetch`, zero runtime npm dependencies)
- **Development / running tests (`vitest` 5):** Node.js `>=22.12`

## Quick Example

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
  forecastStore: { store: createMemoryKronosForecastStore(), read: true, awaitPut: true },
});

const seed = kronosForecastSeed({
  symbol: "BTCUSDT",
  barMs,
  lastBarOpenMs: bars[bars.length - 1]!.openMs,
  horizon: 15,
  lookback: Math.min(config.lookbackBars, 2048),
  config,
});

const forecast = await client.forecast({ symbol: "BTCUSDT", barMs, bars, horizon: 15, seed });
const summary = summarizeKronosForecast(forecast, "long");
console.log(summary.upShare, summary.medianTerminalReturnPct, summary.adverseExtremeQuantile(0.1));
```

## PostgreSQL Replay Cache

Apply `sql/kronos_replay_forecasts.sql` to your database and pass any `pg.Pool`-compatible client to `createPostgresKronosForecastStore(pool)`.
