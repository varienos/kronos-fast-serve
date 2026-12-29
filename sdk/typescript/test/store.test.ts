import { describe, expect, it, vi } from "vitest";
import type { KronosForecast } from "../src/forecast.js";
import {
  createMemoryKronosForecastStore,
  createMeteredKronosForecastStore,
  createPostgresKronosForecastStore,
  type PostgresQueryExecutor,
} from "../src/store.js";

const SAMPLE: KronosForecast = {
  model: "mini",
  horizon: 15,
  paths: 2,
  lastBarOpenMs: 1_700_000_000_000,
  lastClose: 100,
  terminalClose: [101, 99],
  minLow: [98, 97],
  maxHigh: [102, 101],
  elapsedMs: 42,
};

describe("forecast stores", () => {
  it("memory store preserves first write and reports size", async () => {
    const store = createMemoryKronosForecastStore();
    expect(await store.get("k1")).toBeNull();
    await store.put("k1", SAMPLE, { symbol: "BTCUSDT", barMs: 60_000, seed: 1 });
    await store.put("k1", { ...SAMPLE, elapsedMs: 999 }, { symbol: "BTCUSDT", barMs: 60_000, seed: 1 });
    expect(store.size).toBe(1);
    expect((await store.get("k1"))?.elapsedMs).toBe(42);
  });

  it("metered store tracks hits and service misses", async () => {
    const inner = createMemoryKronosForecastStore();
    const metered = createMeteredKronosForecastStore(inner);
    expect(await metered.get("missing")).toBeNull();
    await metered.put("present", SAMPLE, { symbol: "BTCUSDT", barMs: 60_000, seed: 1 });
    expect(await metered.get("present")).toEqual(SAMPLE);
    expect(metered.hits()).toBe(1);
    expect(metered.serviceCalls()).toBe(1);
  });

  it("postgres store reads, writes idempotently, and batch-purges old entries", async () => {
    const query = vi
      .fn()
      .mockResolvedValueOnce({ rows: [{ forecast: SAMPLE }], rowCount: 1 })
      .mockResolvedValueOnce({ rows: [], rowCount: 1 })
      .mockResolvedValueOnce({ rows: [], rowCount: 5_000 })
      .mockResolvedValueOnce({ rows: [], rowCount: 12 });
    const db: PostgresQueryExecutor = { query };
    const store = createPostgresKronosForecastStore(db);

    expect(await store.get("a".repeat(64))).toEqual(SAMPLE);
    await store.put("a".repeat(64), SAMPLE, { symbol: "BTCUSDT", barMs: 60_000, seed: 7 });
    expect(await store.purgeOlderThanDays(30)).toBe(5_012);
    expect(query).toHaveBeenCalledTimes(4);
  });

  it("postgres purgeOlderThanDays rejects fractional, zero, negative, and non-finite inputs without running SQL", async () => {
    const query = vi.fn();
    const store = createPostgresKronosForecastStore({ query });
    for (const invalid of [0.5, 1.5, 0, -1, Number.NaN, Number.POSITIVE_INFINITY]) {
      await expect(store.purgeOlderThanDays(invalid)).rejects.toThrow(RangeError);
    }
    expect(query).not.toHaveBeenCalled();
  });
});
