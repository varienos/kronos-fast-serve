import { describe, expect, it, vi } from "vitest";
import {
  KRONOS_MAX_OPEN_MS,
  KRONOS_STORE_MAX_PENDING_WRITES,
  KronosClient,
  KronosError,
  kronosForecastSeed,
  kronosForecastStoreKey,
  type KronosBar,
  type KronosForecastStore,
  type KronosRuntimeConfig,
} from "../src/client.js";

const TOKEN = "sentinel_kronos_token_7f3a91";
const BAR_MS = 60_000;

const BASE_CONFIG: KronosRuntimeConfig = {
  enabled: true,
  model: "small",
  paths: 5,
  lookbackBars: 400,
  temperature: 1,
  topP: 0.9,
  topK: 0,
  timeoutMs: 5_000,
  cacheTtlSeconds: 60,
  serviceUrl: "http://kronos.internal:8000/",
  serviceToken: TOKEN,
};

function makeBars(count: number, start = 1_700_000_000_000): KronosBar[] {
  return Array.from({ length: count }, (_, i) => ({
    openMs: start + i * BAR_MS,
    open: 100 + i * 0.01,
    high: 101 + i * 0.01,
    low: 99 + i * 0.01,
    close: 100.5 + i * 0.01,
    volume: 10,
    quoteVolume: 1_000,
  }));
}

function okBody(bars: KronosBar[], overrides: Record<string, unknown> = {}) {
  const last = bars[bars.length - 1]!;
  return {
    model: "small",
    horizon: 15,
    paths: 5,
    lastBarOpenMs: last.openMs,
    lastClose: last.close,
    terminalClose: [100, 101, 102, 103, 104],
    minLow: [99, 99.5, 100, 101, 102],
    maxHigh: [101, 102, 103, 104, 105],
    quoteVolumeSum: [12_000, 14_500, 13_200, 11_800, 15_100],
    elapsedMs: 1234,
    ...overrides,
  };
}

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

function build(config: Partial<KronosRuntimeConfig>, fetchImpl: typeof fetch, now = () => 1_000_000) {
  const warn = vi.fn();
  const client = new KronosClient({
    getConfig: () => ({ ...BASE_CONFIG, ...config }),
    fetchImpl,
    now,
    logger: { warn },
  });
  return { client, warn };
}

const req = (bars: KronosBar[], extra: Record<string, unknown> = {}) => ({
  symbol: "BTCUSDT",
  barMs: BAR_MS,
  bars,
  horizon: 15,
  ...extra,
});

describe("KronosClient", () => {
  it("fails locally with disabled or not_configured without hitting the network", async () => {
    const fetchImpl = vi.fn();
    const bars = makeBars(100);
    await expect(build({ enabled: false }, fetchImpl as never).client.forecast(req(bars))).rejects.toMatchObject({ kind: "disabled" });
    await expect(build({ serviceUrl: null }, fetchImpl as never).client.forecast(req(bars))).rejects.toMatchObject({ kind: "not_configured" });
    await expect(build({ serviceToken: null }, fetchImpl as never).client.forecast(req(bars))).rejects.toMatchObject({ kind: "not_configured" });
    await expect(build({ serviceUrl: "ftp://x" }, fetchImpl as never).client.forecast(req(bars))).rejects.toMatchObject({ kind: "not_configured" });
    expect(fetchImpl).not.toHaveBeenCalled();
  });

  it("rejects unknown models and invalid sampling configs locally with invalid_request", async () => {
    const fetchImpl = vi.fn();
    const bars = makeBars(100);
    await expect(build({ model: "large" as never }, fetchImpl as never).client.forecast(req(bars))).rejects.toMatchObject({ kind: "invalid_request" });
    await expect(build({ paths: 0 }, fetchImpl as never).client.forecast(req(bars))).rejects.toMatchObject({ kind: "invalid_request" });
    await expect(build({ paths: 101 }, fetchImpl as never).client.forecast(req(bars))).rejects.toMatchObject({ kind: "invalid_request" });
    await expect(build({ temperature: 0.05 }, fetchImpl as never).client.forecast(req(bars))).rejects.toMatchObject({ kind: "invalid_request" });
    await expect(build({ topP: 1.5 }, fetchImpl as never).client.forecast(req(bars))).rejects.toMatchObject({ kind: "invalid_request" });
    await expect(build({ topK: -1 }, fetchImpl as never).client.forecast(req(bars))).rejects.toMatchObject({ kind: "invalid_request" });
    expect(fetchImpl).not.toHaveBeenCalled();
  });

  it("builds the request payload, priority, and Bearer header properly and preserves quoteVolumeSum", async () => {
    const bars = makeBars(100);
    const fetchImpl = vi.fn(async () => json(okBody(bars)));
    const { client } = build({}, fetchImpl as never);
    const result = await client.forecast(req(bars, { priority: "background" }));
    expect(result.terminalClose).toHaveLength(5);
    expect(result.quoteVolumeSum).toEqual([12_000, 14_500, 13_200, 11_800, 15_100]);
    expect(fetchImpl).toHaveBeenCalledTimes(1);
    const [url, init] = fetchImpl.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("http://kronos.internal:8000/forecast");
    expect((init.headers as Record<string, string>).authorization).toBe(`Bearer ${TOKEN}`);
    const sent = JSON.parse(init.body as string);
    expect(sent).toMatchObject({
      model: "small",
      barMs: BAR_MS,
      horizon: 15,
      paths: 5,
      temperature: 1,
      topP: 0.9,
      topK: 0,
      priority: "background",
    });
    expect(sent.bars).toHaveLength(100);
    expect(sent.bars[0]).toEqual([bars[0]!.openMs, bars[0]!.open, bars[0]!.high, bars[0]!.low, bars[0]!.close, 10, 1000]);
    expect(JSON.stringify(sent)).not.toContain(TOKEN);
  });

  it("defaults priority to live and clamps lookback to model context window", async () => {
    const bars = makeBars(700);
    const fetchImpl = vi.fn(async () => json(okBody(bars.slice(-512))));
    const { client } = build({ lookbackBars: 2048 }, fetchImpl as never);
    await client.forecast(req(bars));
    const sent = JSON.parse((fetchImpl.mock.calls[0] as unknown as [string, RequestInit])[1].body as string);
    expect(sent.priority).toBe("live");
    expect(sent.bars).toHaveLength(512);
  });

  it("validates local input constraints aligned with server/validation.py before making HTTP calls", async () => {
    const fetchImpl = vi.fn();
    const { client } = build({}, fetchImpl as never);
    await expect(client.forecast(req(makeBars(10)))).rejects.toMatchObject({ kind: "invalid_request" });
    await expect(client.forecast(req(makeBars(100), { barMs: 500 }))).rejects.toMatchObject({ kind: "invalid_request" });
    await expect(client.forecast(req(makeBars(100), { barMs: 86_400_001 }))).rejects.toMatchObject({ kind: "invalid_request" });
    await expect(client.forecast(req(makeBars(100), { horizon: 0 }))).rejects.toMatchObject({ kind: "invalid_request" });

    const gap = makeBars(100);
    gap[50] = { ...gap[50]!, openMs: gap[50]!.openMs + BAR_MS };
    await expect(client.forecast(req(gap))).rejects.toMatchObject({ kind: "invalid_request" });

    const badPrice = makeBars(100);
    badPrice[5] = { ...badPrice[5]!, low: 0 };
    await expect(client.forecast(req(badPrice))).rejects.toMatchObject({ kind: "invalid_request" });

    const inverted = makeBars(100);
    inverted[5] = { ...inverted[5]!, high: 98, low: 102 };
    await expect(client.forecast(req(inverted))).rejects.toMatchObject({ kind: "invalid_request" });

    const negVol = makeBars(100);
    negVol[5] = { ...negVol[5]!, volume: -1 };
    await expect(client.forecast(req(negVol))).rejects.toMatchObject({ kind: "invalid_request" });

    const past2262 = makeBars(100, KRONOS_MAX_OPEN_MS - 100 * BAR_MS);
    await expect(client.forecast(req(past2262, { horizon: 15 }))).rejects.toMatchObject({ kind: "invalid_request" });

    expect(fetchImpl).not.toHaveBeenCalled();
  });

  it.each([
    [401, "unauthorized"],
    [413, "invalid_request"],
    [422, "invalid_request"],
    [429, "busy"],
    [500, "remote"],
  ])("maps HTTP %i to %s without leaking credentials", async (status, kind) => {
    const fetchImpl = vi.fn(async () => json({ code: "body_too_large", detail: TOKEN }, status));
    const { client } = build({}, fetchImpl as never);
    const error = await client.forecast(req(makeBars(100))).catch((e) => e);
    expect(error).toBeInstanceOf(KronosError);
    expect(error.kind).toBe(kind);
    expect(error.status).toBe(status);
    expect(error.message).not.toContain(TOKEN);
  });

  it("refuses to echo an alphanumeric bearer token even if a hostile server embeds it in error.code", async () => {
    const fetchImpl = vi.fn(async () => json({ code: TOKEN }, 422));
    const { client } = build({}, fetchImpl as never);
    const error = await client.forecast(req(makeBars(100))).catch((e) => e);
    expect(error).toMatchObject({ kind: "invalid_request", status: 422 });
    expect(error.message).not.toContain(TOKEN);
    expect(JSON.stringify(client.getLastError())).not.toContain(TOKEN);
  });

  it("aborts with timeout when request exceeds timeoutMs", async () => {
    const fetchImpl = vi.fn((_url: string, init: RequestInit) =>
      new Promise<Response>((_resolve, reject) => {
        init.signal!.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
      }),
    );
    const { client } = build({ timeoutMs: 1_000 }, fetchImpl as never);
    vi.useFakeTimers();
    try {
      const pending = client.forecast(req(makeBars(100))).catch((e) => e);
      await vi.advanceTimersByTimeAsync(1_100);
      const error = await pending;
      expect(error).toMatchObject({ kind: "timeout" });
    } finally {
      vi.useRealTimers();
    }
  });

  it("maps network errors to remote and redacts tokens from logs/errors", async () => {
    const fetchImpl = vi.fn(async () => {
      throw new TypeError(`fetch failed ${TOKEN}`);
    });
    const { client, warn } = build({}, fetchImpl as never);
    const error = await client.forecast(req(makeBars(100))).catch((e) => e);
    expect(error).toMatchObject({ kind: "remote" });
    expect(error.message).not.toContain(TOKEN);
    expect(JSON.stringify(client.getLastError())).not.toContain(TOKEN);
    expect(JSON.stringify(warn.mock.calls)).not.toContain(TOKEN);
  });

  describe("invalid response handling", () => {
    const bars = makeBars(100);
    const cases: Array<[string, Record<string, unknown>]> = [
      ["terminalClose length", { terminalClose: [100, 101] }],
      ["NaN/null value", { minLow: [99, null, 100, 101, 102] }],
      ["negative price", { maxHigh: [101, 102, 103, 104, -1] }],
      ["lastBarOpenMs mismatch", { lastBarOpenMs: 1 }],
      ["lastClose mismatch", { lastClose: 12345 }],
      ["minLow > terminalClose", { minLow: [105, 99.5, 100, 101, 102] }],
      ["terminalClose > maxHigh", { maxHigh: [99, 102, 103, 104, 105] }],
      ["quoteVolumeSum length mismatch", { quoteVolumeSum: [1, 2] }],
      ["quoteVolumeSum non-finite", { quoteVolumeSum: [1, 2, null, 4, 5] }],
      ["paths mismatch", { paths: 4 }],
      ["model mismatch", { model: "base" }],
      ["horizon mismatch", { horizon: 14 }],
      ["negative elapsedMs", { elapsedMs: -1 }],
    ];
    it.each(cases)("%s -> invalid_response", async (_name, overrides) => {
      const fetchImpl = vi.fn(async () => json(okBody(bars, overrides)));
      const { client } = build({}, fetchImpl as never);
      await expect(client.forecast(req(bars))).rejects.toMatchObject({ kind: "invalid_response" });
    });

    it("accepts responses omitting optional quoteVolumeSum", async () => {
      const body = okBody(bars);
      delete (body as { quoteVolumeSum?: unknown }).quoteVolumeSum;
      const fetchImpl = vi.fn(async () => json(body));
      const { client } = build({}, fetchImpl as never);
      const res = await client.forecast(req(bars));
      expect("quoteVolumeSum" in res).toBe(false);
    });

    it("rejects non-JSON response bodies", async () => {
      const fetchImpl = vi.fn(async () => new Response("not json", { status: 200 }));
      const { client } = build({}, fetchImpl as never);
      await expect(client.forecast(req(bars))).rejects.toMatchObject({ kind: "invalid_response" });
    });

    it("does not cache invalid responses", async () => {
      const responses = [json(okBody(bars, { lastClose: 1 })), json(okBody(bars))];
      const fetchImpl = vi.fn(async () => responses.shift()!);
      const { client } = build({}, fetchImpl as never);
      await expect(client.forecast(req(bars))).rejects.toMatchObject({ kind: "invalid_response" });
      await expect(client.forecast(req(bars))).resolves.toMatchObject({ paths: 5 });
      expect(fetchImpl).toHaveBeenCalledTimes(2);
    });
  });

  describe("caching and in-flight coalescing", () => {
    it("serves identical requests from TTL cache and refreshes on expiry or revised OHLCV at the same timestamp", async () => {
      const bars = makeBars(100);
      const revised = bars.map((bar, index) => (index === 10 ? { ...bar, close: bar.close + 0.5 } : bar));
      const next = makeBars(101);
      let clock = 1_000_000;
      const fetchImpl = vi.fn(async (_url: string, init: RequestInit) => {
        const sent = JSON.parse(init.body as string);
        const lastBar = sent.bars[sent.bars.length - 1];
        return json(
          okBody([{ openMs: lastBar[0], open: lastBar[1], high: lastBar[2], low: lastBar[3], close: lastBar[4], volume: 1, quoteVolume: 1 }]),
        );
      });
      const { client } = build({ cacheTtlSeconds: 30 }, fetchImpl as never, () => clock);
      await client.forecast(req(bars));
      await client.forecast(req(bars));
      expect(fetchImpl).toHaveBeenCalledTimes(1);
      // Same timestamps, revised OHLCV -> cache miss!
      await client.forecast(req(revised));
      expect(fetchImpl).toHaveBeenCalledTimes(2);
      await client.forecast(req(next));
      expect(fetchImpl).toHaveBeenCalledTimes(3);
      clock += 31_000;
      await client.forecast(req(bars));
      expect(fetchImpl).toHaveBeenCalledTimes(4);
    });

    it("does not coalesce concurrent requests that share timestamps but differ in OHLCV content", async () => {
      const bars = makeBars(100);
      const revised = bars.map((bar, index) => (index === 12 ? { ...bar, close: bar.close + 0.25 } : bar));
      let release!: () => void;
      const gate = new Promise<void>((resolve) => {
        release = resolve;
      });
      const fetchImpl = vi.fn(async (_url: string, init: RequestInit) => {
        await gate;
        const sent = JSON.parse(init.body as string);
        const lastBar = sent.bars[sent.bars.length - 1];
        return json(
          okBody([{ openMs: lastBar[0], open: lastBar[1], high: lastBar[2], low: lastBar[3], close: lastBar[4], volume: 1, quoteVolume: 1 }]),
        );
      });
      const { client } = build({ cacheTtlSeconds: 0 }, fetchImpl as never);
      const a = client.forecast(req(bars));
      const b = client.forecast(req(revised));
      release();
      await Promise.all([a, b]);
      expect(fetchImpl).toHaveBeenCalledTimes(2);
    });

    it("disables in-memory cache when cacheTtlSeconds=0", async () => {
      const bars = makeBars(100);
      const fetchImpl = vi.fn(async () => json(okBody(bars)));
      const { client } = build({ cacheTtlSeconds: 0 }, fetchImpl as never);
      await client.forecast(req(bars));
      await client.forecast(req(bars));
      expect(fetchImpl).toHaveBeenCalledTimes(2);
    });

    it("separates cache entries when model or paths change", async () => {
      const bars = makeBars(100);
      const fetchImpl = vi.fn(async (_url: string, init: RequestInit) => {
        const sent = JSON.parse(init.body as string);
        return json(
          okBody(bars, {
            model: sent.model,
            paths: sent.paths,
            terminalClose: Array(sent.paths).fill(100),
            minLow: Array(sent.paths).fill(99),
            maxHigh: Array(sent.paths).fill(101),
            quoteVolumeSum: Array(sent.paths).fill(1000),
          }),
        );
      });
      let config: Partial<KronosRuntimeConfig> = {};
      const client = new KronosClient({ getConfig: () => ({ ...BASE_CONFIG, ...config }), fetchImpl: fetchImpl as never });
      await client.forecast(req(bars));
      config = { model: "mini" };
      const second = await client.forecast(req(bars));
      expect(second.model).toBe("mini");
      config = { model: "mini", paths: 6 };
      await client.forecast(req(bars));
      expect(fetchImpl).toHaveBeenCalledTimes(3);
    });

    it("coalesces concurrent identical calls into one HTTP request", async () => {
      const bars = makeBars(100);
      let release!: () => void;
      const gate = new Promise<void>((resolve) => {
        release = resolve;
      });
      const fetchImpl = vi.fn(async () => {
        await gate;
        return json(okBody(bars));
      });
      const { client } = build({ cacheTtlSeconds: 0 }, fetchImpl as never);
      const a = client.forecast(req(bars));
      const b = client.forecast(req(bars));
      release();
      const [ra, rb] = await Promise.all([a, b]);
      expect(fetchImpl).toHaveBeenCalledTimes(1);
      expect(ra).toEqual(rb);
    });

    it("enforces asymmetric coalescing: live never joins background; background joins live", async () => {
      const bars = makeBars(100);
      let release!: () => void;
      const gate = new Promise<void>((resolve) => {
        release = resolve;
      });
      const fetchImpl = vi.fn(async () => {
        await gate;
        return json(okBody(bars));
      });
      const { client } = build({ cacheTtlSeconds: 0 }, fetchImpl as never);
      const tick = () => new Promise((resolve) => setTimeout(resolve, 10));
      const background = client.forecast(req(bars, { priority: "background" }));
      await tick();
      const live = client.forecast(req(bars, { priority: "live" }));
      await tick();
      expect(fetchImpl).toHaveBeenCalledTimes(2);
      const joinsLive = client.forecast(req(bars, { priority: "background" }));
      await tick();
      expect(fetchImpl).toHaveBeenCalledTimes(2);
      release();
      await Promise.all([background, live, joinsLive]);
    });
  });

  it("times out hung response bodies and clears inFlight", async () => {
    const bars = makeBars(100);
    const stuck = new ReadableStream({
      start() {
        // intentionally never closes
      },
    });
    const fetchImpl = vi.fn(async () => new Response(stuck, { status: 200 }));
    const { client } = build({ timeoutMs: 1_000 }, fetchImpl as never);
    vi.useFakeTimers();
    try {
      const pending = client.forecast(req(bars)).catch((e) => e);
      await vi.advanceTimersByTimeAsync(1_100);
      expect(await pending).toMatchObject({ kind: "timeout" });
      expect((client as unknown as { inFlight: Map<string, unknown> }).inFlight.size).toBe(0);
    } finally {
      vi.useRealTimers();
    }
  });

  it("prevents unhandledRejection when a pre-aborted caller leaves a shared call that later fails", async () => {
    const bars = makeBars(100);
    let release!: () => void;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const fetchImpl = vi.fn(async () => {
      await gate;
      return json({}, 500);
    });
    const { client } = build({ cacheTtlSeconds: 0 }, fetchImpl as never);
    const unhandled = vi.fn();
    process.on("unhandledRejection", unhandled);
    try {
      const first = client.forecast(req(bars)).catch(() => undefined);
      const controller = new AbortController();
      controller.abort(new Error("pre-aborted"));
      await expect(client.forecast(req(bars, { signal: controller.signal }))).rejects.toThrow("pre-aborted");
      release();
      await first;
      await new Promise((resolve) => setTimeout(resolve, 20));
      expect(unhandled).not.toHaveBeenCalled();
    } finally {
      process.off("unhandledRejection", unhandled);
    }
  });

  it("respects caller AbortSignal while awaiting", async () => {
    const bars = makeBars(100);
    const fetchImpl = vi.fn(() => new Promise<Response>(() => undefined));
    const { client } = build({}, fetchImpl as never);
    const controller = new AbortController();
    const pending = client.forecast(req(bars, { signal: controller.signal })).catch((e) => e);
    await Promise.resolve();
    controller.abort(new Error("caller aborted"));
    expect(await pending).toMatchObject({ message: "caller aborted" });
  });

  describe("health", () => {
    it("returns null without hitting network when unconfigured", async () => {
      const fetchImpl = vi.fn();
      const { client } = build({ serviceToken: null }, fetchImpl as never);
      expect(await client.health()).toBeNull();
      expect(fetchImpl).not.toHaveBeenCalled();
    });

    it("parses healthy response without sending Bearer token", async () => {
      const fetchImpl = vi.fn(async () =>
        json({ status: "ok", device: "cpu", threads: 4, available: ["mini", "small", "base"], loaded: ["small"] }),
      );
      const { client } = build({}, fetchImpl as never);
      expect(await client.health()).toEqual({
        reachable: true,
        available: ["mini", "small", "base"],
        loaded: ["small"],
        device: "cpu",
      });
      const init = (fetchImpl.mock.calls[0] as unknown as [string, RequestInit])[1];
      expect(JSON.stringify(init)).not.toContain(TOKEN);
    });

    it("returns reachable=false on network or HTTP errors", async () => {
      const failing = vi.fn(async () => {
        throw new Error("down");
      });
      expect(await build({}, failing as never).client.health()).toMatchObject({ reachable: false });
      const bad = vi.fn(async () => json({}, 503));
      expect(await build({}, bad as never).client.health()).toMatchObject({ reachable: false });
    });
  });
});

describe("deterministic seeding and replay store", () => {
  const SEED = 123456789012;
  const seededFetch = (bars: KronosBar[]) => vi.fn(async (_url?: unknown, _init?: RequestInit) => json(okBody(bars)));
  const memoryStore = () => {
    const rows = new Map<string, unknown>();
    const store: KronosForecastStore = {
      get: async (key) => (rows.get(key) as never) ?? null,
      put: async (key, value) => {
        rows.set(key, value);
      },
    };
    return { rows, store };
  };
  const buildStored = (
    fetchImpl: typeof fetch,
    forecastStore: { store: KronosForecastStore; read?: boolean; awaitPut?: boolean },
    warn = vi.fn(),
  ) => ({
    client: new KronosClient({ getConfig: () => BASE_CONFIG, fetchImpl, now: () => 1_000_000, logger: { warn }, forecastStore }),
    warn,
  });

  it("includes seed in HTTP body only when supplied", async () => {
    const bars = makeBars(100);
    const fetchImpl = seededFetch(bars);
    const { client } = build({ cacheTtlSeconds: 0 }, fetchImpl as never);
    await client.forecast(req(bars, { seed: SEED }));
    await client.forecast(req(bars));
    const [seeded, plain] = fetchImpl.mock.calls.map((call) => JSON.parse(String((call[1] as RequestInit).body)));
    expect(seeded.seed).toBe(SEED);
    expect("seed" in plain).toBe(false);
  });

  it("rejects out-of-range seeds locally", async () => {
    const bars = makeBars(100);
    const fetchImpl = vi.fn();
    const { client } = build({}, fetchImpl as never);
    for (const seed of [-1, 1.5, Number.MAX_SAFE_INTEGER + 2, Number.NaN]) {
      await expect(client.forecast(req(bars, { seed }))).rejects.toMatchObject({ kind: "invalid_request" });
    }
    expect(fetchImpl).not.toHaveBeenCalled();
  });

  it("produces content-addressed store keys sensitive to symbol, seed, timestamps, and OHLC content", () => {
    const bars = makeBars(100);
    const key = (symbol: string, seed: number | undefined, input = bars) =>
      kronosForecastStoreKey(BASE_CONFIG, { symbol, barMs: BAR_MS, horizon: 15, seed }, input);
    expect(key("BTCUSDT", SEED)).toBe(key("BTCUSDT", SEED));
    expect(
      new Set([
        key("BTCUSDT", SEED),
        key("ETHUSDT", SEED),
        key("BTCUSDT", SEED + 1),
        key("BTCUSDT", undefined),
        key("BTCUSDT", SEED, makeBars(100, 1_700_000_060_000)),
        key(
          "BTCUSDT",
          SEED,
          bars.map((bar, index) => (index === 3 ? { ...bar, close: bar.close + 1 } : bar)),
        ),
      ]).size,
    ).toBe(6);
  });

  it("derives deterministic 48-bit seeds across input variations", () => {
    const base = {
      symbol: "BTCUSDT",
      barMs: BAR_MS,
      lastBarOpenMs: 1_700_000_000_000,
      horizon: 15,
      lookback: 400,
      config: BASE_CONFIG,
    };
    const seed = kronosForecastSeed(base);
    expect(kronosForecastSeed(base)).toBe(seed);
    expect(Number.isInteger(seed) && seed >= 0 && seed <= Number.MAX_SAFE_INTEGER).toBe(true);
    const others = [
      { ...base, symbol: "ETHUSDT" },
      { ...base, lastBarOpenMs: base.lastBarOpenMs + BAR_MS },
      { ...base, horizon: 16 },
      { ...base, lookback: 399 },
      { ...base, config: { ...BASE_CONFIG, paths: 6 } },
      { ...base, config: { ...BASE_CONFIG, temperature: 0.9 } },
      { ...base, config: { ...BASE_CONFIG, model: "base" as const } },
    ];
    expect(new Set([seed, ...others.map(kronosForecastSeed)]).size).toBe(others.length + 1);
  });

    it("replays cached forecasts without hitting the server when read=true", async () => {
      const bars = makeBars(100);
      const { rows, store } = memoryStore();
      const first = seededFetch(bars);
      await buildStored(first as never, { store, read: true, awaitPut: true }).client.forecast(req(bars, { seed: SEED }));
      expect(first).toHaveBeenCalledTimes(1);
      expect(rows.size).toBe(1);
      const second = seededFetch(bars);
      const replayed = await buildStored(second as never, { store, read: true, awaitPut: true }).client.forecast(
        req(bars, { seed: SEED }),
      );
      expect(second).not.toHaveBeenCalled();
      expect(replayed.terminalClose).toEqual([100, 101, 102, 103, 104]);
    });

    it("snapshots bar objects immutably so caller mutation during async store.get cannot poison cache or HTTP body", async () => {
      const bars = makeBars(100);
      const originalClose = bars[10]!.close;
      const originalKey = kronosForecastStoreKey(BASE_CONFIG, { symbol: "BTCUSDT", barMs: BAR_MS, horizon: 15, seed: SEED }, bars);
      let storedKey: string | null = null;
      const store: KronosForecastStore = {
        get: async () => {
          // Mutate caller's bar object while async store lookup is pending.
          bars[10]!.close = originalClose + 999;
          return null;
        },
        put: async (key) => {
          storedKey = key;
        },
      };
      const fetchImpl = seededFetch(bars.map((b) => ({ ...b })));
      await buildStored(fetchImpl as never, { store, read: true, awaitPut: true }).client.forecast(req(bars, { seed: SEED }));
      const sent = JSON.parse(String((fetchImpl.mock.calls[0]![1] as RequestInit).body));
      expect(sent.bars[10][4]).toBe(originalClose);
      expect(storedKey).toBe(originalKey);
    });

  it("isolates live callers from store write errors, sync throws, hangs, and queue saturation", async () => {
    const bars = makeBars(100);
    const baseline = await build({ cacheTtlSeconds: 0 }, seededFetch(bars) as never).client.forecast(req(bars, { seed: SEED }));

    const failingStore: KronosForecastStore = {
      get: async () => null,
      put: async () => {
        throw new Error("disk full");
      },
    };
    const { client: c1, warn: w1 } = buildStored(seededFetch(bars) as never, { store: failingStore });
    await expect(c1.forecast(req(bars, { seed: SEED }))).resolves.toEqual(baseline);
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(w1).toHaveBeenCalledWith(expect.objectContaining({ kind: "store_write" }), expect.any(String));

    const hungStore: KronosForecastStore = { get: async () => null, put: () => new Promise<void>(() => undefined) };
    const { client: c2 } = buildStored(seededFetch(bars) as never, { store: hungStore });
    const started = Date.now();
    await expect(c2.forecast(req(bars, { seed: SEED }))).resolves.toEqual(baseline);
    expect(Date.now() - started).toBeLessThan(1_000);

    const put = vi.spyOn(hungStore, "put");
    const warn = vi.fn();
    const total = KRONOS_STORE_MAX_PENDING_WRITES + 3;
    const client = new KronosClient({
      getConfig: () => ({ ...BASE_CONFIG, cacheTtlSeconds: 0 }),
      now: () => 1_000_000,
      logger: { warn },
      forecastStore: { store: hungStore },
      fetchImpl: (async (_url: unknown, init?: RequestInit) =>
        json(
          okBody(
            JSON.parse(String(init?.body)).bars.map((row: number[]) => ({ openMs: row[0], close: row[4] })) as KronosBar[],
          ),
        )) as never,
    });
    for (let i = 0; i < total; i++) {
      const shifted = makeBars(100, 1_700_000_000_000 + i * 7_200_000);
      await client.forecast(req(shifted, { seed: i + 1 }));
    }
    expect(put).toHaveBeenCalledTimes(KRONOS_STORE_MAX_PENDING_WRITES);
    expect(warn.mock.calls.filter(([ctx]) => (ctx as { kind?: string }).kind === "store_write_dropped")).toHaveLength(1);
  });
});
