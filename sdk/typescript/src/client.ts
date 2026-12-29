/**
 * Hardened TypeScript HTTP client for kronos-fast-serve.
 *
 * Features:
 * - Dynamic per-call config resolution (supports live config reloads without restart)
 * - Strict credential hygiene (service URL and bearer token never appear in errors or logs)
 * - Content-addressed TTL caching and asymmetric in-flight coalescing (live never joins background)
 * - Deterministic 48-bit SHA-256 seeding and persistent forecast replay caching
 * - Client-side pre-validation aligned with server/validation.py and fail-closed response checks
 */
import { createHash } from "node:crypto";
import type { KronosForecast, KronosModel } from "./forecast.js";

export interface KronosRuntimeConfig {
  /** Master switch; when false, requests fail locally with ``disabled``. */
  enabled: boolean;
  /** Model variant: ``mini`` | ``small`` | ``base``. */
  model: KronosModel;
  /** Number of Monte Carlo paths to sample (1..100). */
  paths: number;
  /** Desired history length (64..2048); clamped to the selected model's context window. */
  lookbackBars: number;
  temperature: number;
  topP: number;
  /** ``0`` disables top-k filtering (0..1000). */
  topK: number;
  /** End-to-end request timeout in milliseconds (covers response body reading too). */
  timeoutMs: number;
  /** In-memory TTL cache duration in seconds; ``0`` disables caching. */
  cacheTtlSeconds: number;
  /** Base HTTP(S) URL of kronos-fast-serve. */
  serviceUrl: string | null;
  /** Bearer token for ``POST /forecast`` (secret — never logged or returned in errors). */
  serviceToken: string | null;
}

export type KronosErrorKind =
  | "disabled"
  | "not_configured"
  | "timeout"
  | "busy"
  | "unauthorized"
  | "invalid_request"
  | "remote"
  | "invalid_response";

export class KronosError extends Error {
  constructor(
    public readonly kind: KronosErrorKind,
    message: string,
    public readonly status?: number,
  ) {
    super(message);
    this.name = "KronosError";
  }
}

/** Single OHLCV bar mapped to ``[openMs, open, high, low, close, volume, quoteVolume]``. */
export interface KronosBar {
  openMs: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  quoteVolume: number;
}

export interface KronosForecastRequest {
  symbol: string;
  barMs: number;
  /** Oldest-first, strictly contiguous bars. Client sends the trailing ``lookback`` bars. */
  bars: readonly KronosBar[];
  horizon: number;
  /** Defaults to ``live``. ``background`` immediately receives 429 when the server gate is busy. */
  priority?: "live" | "background";
  /**
   * Optional deterministic sampling seed in ``0..2^53-1``.
   * Identical inputs + seed yield identical paths across live and replay runs.
   */
  seed?: number;
  signal?: AbortSignal;
}

/**
 * Persistent content-addressed forecast store keyed by ``kronosForecastStoreKey``.
 * - On live paths, writes run asynchronously off the critical path (errors are logged, never thrown).
 * - On replay/backtest paths, enable ``read: true`` and ``awaitPut: true`` to reproduce cached forecasts.
 */
export interface KronosForecastStore {
  get(key: string): Promise<KronosForecast | null>;
  put(key: string, value: KronosForecast, meta: { symbol: string; barMs: number; seed: number }): Promise<void>;
}

export interface KronosClientStoreOptions {
  store: KronosForecastStore;
  /** Query the persistent store before calling the server (default: false — write-only on live paths). */
  read?: boolean;
  /** Wait for store writes to finish before resolving (default: false — fire-and-forget on live paths). */
  awaitPut?: boolean;
}

export interface KronosServiceHealth {
  reachable: boolean;
  available: string[];
  loaded: string[];
  device: string | null;
}

export interface KronosLastError {
  kind: KronosErrorKind;
  message: string;
  at: string;
}

export interface KronosClientOptions {
  getConfig: () => Promise<KronosRuntimeConfig> | KronosRuntimeConfig;
  fetchImpl?: typeof fetch;
  now?: () => number;
  logger?: { warn: (obj: Record<string, unknown>, msg?: string) => void };
  /** Optional persistent forecast store (only seeded calls are read/written). */
  forecastStore?: KronosClientStoreOptions;
}

/** Maximum concurrent detached store writes before excess writes are dropped with rate-limited warnings. */
export const KRONOS_STORE_MAX_PENDING_WRITES = 32;
export const KRONOS_SEED_MAX = Number.MAX_SAFE_INTEGER;
export const KRONOS_BAR_MS_MIN = 1_000;
export const KRONOS_BAR_MS_MAX = 86_400_000;
/** Strictly below pandas nanosecond Timestamp.max (~9_223_372_036_854 ms, year 2262). */
export const KRONOS_MAX_OPEN_MS = 9_223_372_036_000;

/** Content-addressed SHA-256 cache key covering symbol, bar contents, model settings, horizon, and seed. */
export function kronosForecastStoreKey(
  config: KronosRuntimeConfig,
  request: Pick<KronosForecastRequest, "symbol" | "barMs" | "horizon" | "seed">,
  bars: readonly KronosBar[],
): string {
  const hash = createHash("sha256");
  for (const b of bars) hash.update(`${b.openMs},${b.open},${b.high},${b.low},${b.close},${b.volume},${b.quoteVolume};`);
  const last = bars[bars.length - 1]!;
  return createHash("sha256")
    .update(
      [
        "kronos-forecast-v1",
        request.symbol,
        request.barMs,
        last.openMs,
        request.horizon,
        config.model,
        config.paths,
        bars.length,
        config.temperature,
        config.topP,
        config.topK,
        request.seed ?? "none",
        hash.digest("hex"),
      ].join("|"),
    )
    .digest("hex");
}

/**
 * Deterministic 48-bit SHA-256 sampling seed derived from symbol, timestamp, horizon, lookback, and sampling params.
 * Fits safely inside IEEE-754 integers (JSON) and PyTorch/NumPy seed ranges.
 */
export function kronosForecastSeed(input: {
  symbol: string;
  barMs: number;
  lastBarOpenMs: number;
  horizon: number;
  lookback: number;
  config: Pick<KronosRuntimeConfig, "model" | "paths" | "temperature" | "topP" | "topK">;
}): number {
  const { symbol, barMs, lastBarOpenMs, horizon, lookback, config } = input;
  const digest = createHash("sha256")
    .update(
      [
        "kronos-seed-v1",
        symbol,
        barMs,
        lastBarOpenMs,
        horizon,
        lookback,
        config.model,
        config.paths,
        config.temperature,
        config.topP,
        config.topK,
      ].join("|"),
    )
    .digest();
  return digest.readUIntBE(0, 6);
}

/** Context window upper bound per Kronos model (matches server contract). */
export const KRONOS_MODEL_CONTEXT: Record<KronosModel, number> = {
  mini: 2048,
  small: 512,
  base: 512,
};
export const KRONOS_MIN_BARS = 64;

/** Effective history bars: min(configured lookbackBars, model context window). */
export function kronosEffectiveLookback(config: Pick<KronosRuntimeConfig, "model" | "lookbackBars">): number {
  const context = KRONOS_MODEL_CONTEXT[config.model];
  if (!context) throw new KronosError("invalid_request", "Unsupported Kronos model");
  return Math.min(config.lookbackBars, context);
}

const HEALTH_TIMEOUT_MS = 5_000;
const CACHE_MAX_ENTRIES = 64;

const KNOWN_SERVER_ERROR_LABELS: Readonly<Record<string, string>> = {
  unauthorized: "unauthorized",
  body_too_large: "body_too_large",
  invalid_json: "invalid_json",
  invalid_body: "invalid_body",
  unknown_field: "unknown_field",
  invalid_model: "invalid_model",
  model_not_available: "model_not_available",
  missing_field: "missing_field",
  invalid_field: "invalid_field",
  out_of_range: "out_of_range",
  invalid_priority: "invalid_priority",
  invalid_bars: "invalid_bars",
  invalid_bars_length: "invalid_bars_length",
  invalid_bar_row: "invalid_bar_row",
  invalid_bar_value: "invalid_bar_value",
  bars_not_contiguous: "bars_not_contiguous",
  busy: "busy",
  inference_failed: "inference_failed",
};

const isPositiveFinite = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value) && value > 0;

const isFiniteNumber = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value);

function sameNumber(a: number, b: number): boolean {
  return Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(a), Math.abs(b));
}

interface Endpoint {
  baseUrl: string;
  token: string;
}

export class KronosClient {
  private readonly fetchImpl: typeof fetch;
  private readonly now: () => number;
  private readonly cache = new Map<string, { expiresAt: number; value: KronosForecast }>();
  private readonly inFlight = new Map<string, Promise<KronosForecast>>();
  private lastError: KronosLastError | null = null;
  private pendingWrites = 0;
  private droppedWrites = 0;
  private lastDropWarnAt = -Infinity;

  constructor(private readonly options: KronosClientOptions) {
    this.fetchImpl = options.fetchImpl ?? fetch;
    this.now = options.now ?? Date.now;
  }

  getLastError(): KronosLastError | null {
    return this.lastError;
  }

  /** Returns whether both a valid HTTP(S) service URL and bearer token are configured (without exposing them). */
  async isConfigured(): Promise<boolean> {
    return this.resolveEndpoint(await this.options.getConfig()) !== null;
  }

  async forecast(request: KronosForecastRequest): Promise<KronosForecast> {
    const config = await this.options.getConfig();
    if (!config.enabled) throw this.fail("disabled", "Kronos is disabled");
    const endpoint = this.resolveEndpoint(config);
    if (!endpoint) throw this.fail("not_configured", "Kronos service is not configured");

    let lookback: number;
    try {
      lookback = kronosEffectiveLookback(config);
    } catch (error) {
      throw error instanceof KronosError ? this.fail(error.kind, error.message) : error;
    }
    this.validateSamplingConfig(config);
    if (request.seed !== undefined && !(Number.isInteger(request.seed) && request.seed >= 0 && request.seed <= KRONOS_SEED_MAX)) {
      throw this.fail("invalid_request", "seed must be an integer within 0..2^53-1");
    }
    const bars = this.prepareBars(request, lookback);
    // Content-addressed key covers bar OHLCV contents so revised bars at the same timestamp never return stale forecasts.
    const key = kronosForecastStoreKey(config, request, bars);

    const nowMs = this.now();
    if (config.cacheTtlSeconds > 0) {
      const hit = this.cache.get(key);
      if (hit && hit.expiresAt > nowMs) return hit.value;
      if (hit) this.cache.delete(key);
    }

    // Asymmetric coalescing: live never joins an in-flight background call (which might 429 busy),
    // while background calls may safely share an already-running live call.
    const priority = request.priority ?? "live";
    const liveKey = `${key}|live`;
    const ownKey = `${key}|${priority}`;
    let shared = this.inFlight.get(liveKey) ?? this.inFlight.get(ownKey);
    if (!shared) {
      shared = this.stored(key, config, request, bars)
        .then(async (hit) => {
          if (hit) return hit;
          const value = await this.call(endpoint, config, request, bars);
          await this.persist(key, request, value);
          return value;
        })
        .then((value) => {
          if (config.cacheTtlSeconds > 0) this.store(key, value, this.now() + config.cacheTtlSeconds * 1000);
          return value;
        })
        .finally(() => {
          this.inFlight.delete(ownKey);
        });
      this.inFlight.set(ownKey, shared);
    }
    return this.awaitWithSignal(shared, request.signal);
  }

  private async stored(
    storeKey: string,
    config: KronosRuntimeConfig,
    request: KronosForecastRequest,
    bars: KronosBar[],
  ): Promise<KronosForecast | null> {
    const options = this.options.forecastStore;
    if (!options?.read || request.seed === undefined) return null;
    try {
      const hit = await options.store.get(storeKey);
      if (!hit) return null;
      return this.validate({ ...hit }, config, request, bars);
    } catch (error) {
      this.options.logger?.warn(
        { kind: "store_read", error: error instanceof Error ? error.name : "unknown" },
        "kronos forecast store read failed",
      );
      return null;
    }
  }

  private async persist(storeKey: string, request: KronosForecastRequest, value: KronosForecast): Promise<void> {
    const options = this.options.forecastStore;
    if (!options || request.seed === undefined) return;
    if (!options.awaitPut && this.pendingWrites >= KRONOS_STORE_MAX_PENDING_WRITES) {
      this.droppedWrites++;
      const now = Date.now();
      if (now - this.lastDropWarnAt >= 60_000) {
        this.options.logger?.warn(
          { kind: "store_write_dropped", dropped: this.droppedWrites },
          "kronos forecast store write skipped (too many pending writes)",
        );
        this.lastDropWarnAt = now;
        this.droppedWrites = 0;
      }
      return;
    }
    let write: Promise<void>;
    try {
      write = Promise.resolve(
        options.store.put(storeKey, value, {
          symbol: request.symbol,
          barMs: request.barMs,
          seed: request.seed!,
        }),
      );
    } catch (error) {
      write = Promise.reject(error);
    }
    const settle = write.catch((error: unknown) => {
      this.options.logger?.warn(
        { kind: "store_write", error: error instanceof Error ? error.name : "unknown" },
        "kronos forecast store write failed",
      );
    });
    if (options.awaitPut) {
      await settle;
      return;
    }
    this.pendingWrites++;
    void settle.finally(() => {
      this.pendingWrites--;
    });
  }

  /** Probes ``GET /health`` (unauthenticated). Returns ``null`` if not configured. */
  async health(signal?: AbortSignal): Promise<KronosServiceHealth | null> {
    const config = await this.options.getConfig();
    const endpoint = this.resolveEndpoint(config);
    if (!endpoint) return null;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), HEALTH_TIMEOUT_MS);
    const onAbort = () => controller.abort();
    signal?.addEventListener("abort", onAbort, { once: true });
    try {
      const response = await this.fetchImpl(`${endpoint.baseUrl}/health`, { signal: controller.signal });
      if (!response.ok) return { reachable: false, available: [], loaded: [], device: null };
      const body = (await response.json()) as Record<string, unknown>;
      const strings = (value: unknown) =>
        Array.isArray(value) ? value.filter((item): item is string => typeof item === "string") : [];
      return {
        reachable: true,
        available: strings(body.available),
        loaded: strings(body.loaded),
        device: typeof body.device === "string" ? body.device : null,
      };
    } catch {
      return { reachable: false, available: [], loaded: [], device: null };
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener("abort", onAbort);
    }
  }

  private resolveEndpoint(config: KronosRuntimeConfig): Endpoint | null {
    const baseUrl = config.serviceUrl?.trim().replace(/\/+$/, "");
    const token = config.serviceToken?.trim();
    if (!baseUrl || !token || !/^https?:\/\//i.test(baseUrl)) return null;
    return { baseUrl, token };
  }

  private validateSamplingConfig(config: KronosRuntimeConfig): void {
    if (!Number.isInteger(config.paths) || config.paths < 1 || config.paths > 100) {
      throw this.fail("invalid_request", "paths must be an integer within 1..100");
    }
    if (!isFiniteNumber(config.temperature) || config.temperature < 0.1 || config.temperature > 2.0) {
      throw this.fail("invalid_request", "temperature must be within 0.1..2.0");
    }
    if (!isFiniteNumber(config.topP) || config.topP < 0.1 || config.topP > 1.0) {
      throw this.fail("invalid_request", "topP must be within 0.1..1.0");
    }
    if (!Number.isInteger(config.topK) || config.topK < 0 || config.topK > 1000) {
      throw this.fail("invalid_request", "topK must be an integer within 0..1000");
    }
  }

  private prepareBars(request: KronosForecastRequest, lookback: number): KronosBar[] {
    const { barMs, horizon } = request;
    if (!Number.isInteger(barMs) || barMs < KRONOS_BAR_MS_MIN || barMs > KRONOS_BAR_MS_MAX) {
      throw this.fail("invalid_request", `barMs must be an integer within ${KRONOS_BAR_MS_MIN}..${KRONOS_BAR_MS_MAX}`);
    }
    if (!Number.isInteger(horizon) || horizon < 1 || horizon > 120) {
      throw this.fail("invalid_request", "horizon must be within 1..120");
    }
    const bars = request.bars.slice(-lookback).map((bar) =>
      Object.freeze({
        openMs: bar.openMs,
        open: bar.open,
        high: bar.high,
        low: bar.low,
        close: bar.close,
        volume: bar.volume,
        quoteVolume: bar.quoteVolume,
      }),
    );
    if (bars.length < KRONOS_MIN_BARS) {
      throw this.fail("invalid_request", `at least ${KRONOS_MIN_BARS} bars are required`);
    }
    bars.forEach((bar, index) => {
      if (!Number.isInteger(bar.openMs) || bar.openMs < 0 || bar.openMs > KRONOS_MAX_OPEN_MS) {
        throw this.fail("invalid_request", "openMs must be an integer within supported timestamp bounds");
      }
      if (!isPositiveFinite(bar.open) || !isPositiveFinite(bar.high) || !isPositiveFinite(bar.low) || !isPositiveFinite(bar.close)) {
        throw this.fail("invalid_request", "bar prices must be positive finite numbers");
      }
      if (bar.high < bar.low) {
        throw this.fail("invalid_request", "bar high must be >= low");
      }
      if (!isFiniteNumber(bar.volume) || bar.volume < 0 || !isFiniteNumber(bar.quoteVolume) || bar.quoteVolume < 0) {
        throw this.fail("invalid_request", "bar volumes must be non-negative finite numbers");
      }
      if (index > 0 && bar.openMs - bars[index - 1]!.openMs !== barMs) {
        throw this.fail("invalid_request", "bars must be contiguous");
      }
    });
    const last = bars[bars.length - 1]!;
    if (last.openMs + barMs * horizon > KRONOS_MAX_OPEN_MS) {
      throw this.fail("invalid_request", "forecast horizon timestamps exceed supported timestamp bounds");
    }
    return bars;
  }

  private async call(
    endpoint: Endpoint,
    config: KronosRuntimeConfig,
    request: KronosForecastRequest,
    bars: KronosBar[],
  ): Promise<KronosForecast> {
    const body = {
      model: config.model,
      barMs: request.barMs,
      bars: bars.map((b) => [b.openMs, b.open, b.high, b.low, b.close, b.volume, b.quoteVolume]),
      horizon: request.horizon,
      paths: config.paths,
      temperature: config.temperature,
      topP: config.topP,
      topK: config.topK,
      priority: request.priority ?? "live",
      ...(request.seed !== undefined ? { seed: request.seed } : {}),
    };
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), config.timeoutMs);
    const timedOut = () => this.fail("timeout", `Kronos request timed out after ${config.timeoutMs} ms`);
    // Keep the timer active until the entire response body is read.
    const aborted = new Promise<never>((_resolve, reject) => {
      controller.signal.addEventListener("abort", () => reject(timedOut()), { once: true });
    });
    aborted.catch(() => undefined);
    try {
      let response: Response;
      try {
        response = await Promise.race([
          this.fetchImpl(`${endpoint.baseUrl}/forecast`, {
            method: "POST",
            headers: { "content-type": "application/json", authorization: `Bearer ${endpoint.token}` },
            body: JSON.stringify(body),
            signal: controller.signal,
          }),
          aborted,
        ]);
      } catch (error) {
        if (error instanceof KronosError) throw error;
        throw controller.signal.aborted ? timedOut() : this.fail("remote", "Kronos service is unreachable");
      }

      if (!response.ok) throw await Promise.race([this.httpError(response, endpoint.token), aborted]);

      let payload: unknown;
      try {
        payload = await Promise.race([response.json(), aborted]);
      } catch (error) {
        if (error instanceof KronosError) throw error;
        throw this.fail("invalid_response", "Kronos response is not valid JSON");
      }
      return this.validate(payload, config, request, bars);
    } finally {
      clearTimeout(timer);
    }
  }

  private async httpError(response: Response, token: string): Promise<KronosError> {
    const status = response.status;
    let code: string | null = null;
    try {
      const text = await response.text();
      const parsed = JSON.parse(text) as { code?: unknown; detail?: { code?: unknown } };
      const candidate =
        typeof parsed.code === "string"
          ? parsed.code
          : typeof parsed.detail?.code === "string"
            ? parsed.detail.code
            : null;
      if (candidate && /^[a-z0-9_]{1,64}$/i.test(candidate) && candidate !== token && !candidate.includes(token)) {
        code = KNOWN_SERVER_ERROR_LABELS[candidate] ?? candidate;
      }
    } catch {
      // Non-JSON or empty body: fall back to status code only.
    }
    const suffix = code ? ` (${code})` : "";
    if (status === 401) return this.fail("unauthorized", "Kronos service rejected the credentials", status);
    if (status === 413 || status === 422) {
      return this.fail("invalid_request", `Kronos service rejected the request${suffix}`, status);
    }
    if (status === 429) return this.fail("busy", "Kronos service is busy", status);
    return this.fail("remote", `Kronos service failed with HTTP ${status}${suffix}`, status);
  }

  private validate(
    payload: unknown,
    config: KronosRuntimeConfig,
    request: KronosForecastRequest,
    bars: KronosBar[],
  ): KronosForecast {
    const bad = (reason: string) => this.fail("invalid_response", `Kronos response invalid: ${reason}`);
    if (!payload || typeof payload !== "object") throw bad("not an object");
    const p = payload as Record<string, unknown>;
    if (p.model !== config.model) throw bad("model mismatch");
    if (p.horizon !== request.horizon) throw bad("horizon mismatch");
    if (p.paths !== config.paths) throw bad("paths mismatch");
    const last = bars[bars.length - 1]!;
    if (p.lastBarOpenMs !== last.openMs) throw bad("lastBarOpenMs mismatch");
    if (!isPositiveFinite(p.lastClose) || !sameNumber(p.lastClose, last.close)) throw bad("lastClose mismatch");
    const series = (name: "terminalClose" | "minLow" | "maxHigh"): number[] => {
      const value = p[name];
      if (!Array.isArray(value) || value.length !== config.paths) throw bad(`${name} length`);
      if (!value.every(isPositiveFinite)) throw bad(`${name} values`);
      return value;
    };
    const terminalClose = series("terminalClose");
    const minLow = series("minLow");
    const maxHigh = series("maxHigh");
    for (let i = 0; i < config.paths; i += 1) {
      if (!(minLow[i]! <= terminalClose[i]! && terminalClose[i]! <= maxHigh[i]!)) {
        throw bad("path extremes inconsistent");
      }
    }
    let quoteVolumeSum: number[] | undefined;
    if (p.quoteVolumeSum !== undefined) {
      if (!Array.isArray(p.quoteVolumeSum) || p.quoteVolumeSum.length !== config.paths) {
        throw bad("quoteVolumeSum length");
      }
      if (!p.quoteVolumeSum.every(isFiniteNumber)) throw bad("quoteVolumeSum values");
      quoteVolumeSum = p.quoteVolumeSum;
    }
    if (typeof p.elapsedMs !== "number" || !Number.isFinite(p.elapsedMs) || p.elapsedMs < 0) throw bad("elapsedMs");
    return {
      model: config.model,
      horizon: request.horizon,
      paths: config.paths,
      lastBarOpenMs: last.openMs,
      lastClose: p.lastClose as number,
      terminalClose,
      minLow,
      maxHigh,
      ...(quoteVolumeSum !== undefined ? { quoteVolumeSum } : {}),
      elapsedMs: p.elapsedMs,
    };
  }

  private awaitWithSignal<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
    if (!signal) return promise;
    if (signal.aborted) {
      promise.catch(() => undefined);
      return Promise.reject(signal.reason ?? new Error("aborted"));
    }
    return new Promise<T>((resolve, reject) => {
      const onAbort = () => reject(signal.reason ?? new Error("aborted"));
      signal.addEventListener("abort", onAbort, { once: true });
      promise.then(
        (value) => {
          signal.removeEventListener("abort", onAbort);
          resolve(value);
        },
        (error) => {
          signal.removeEventListener("abort", onAbort);
          reject(error);
        },
      );
    });
  }

  private store(key: string, value: KronosForecast, expiresAt: number): void {
    this.cache.set(key, { expiresAt, value });
    while (this.cache.size > CACHE_MAX_ENTRIES) {
      const oldest = this.cache.keys().next().value;
      if (oldest === undefined) break;
      this.cache.delete(oldest);
    }
  }

  private fail(kind: KronosErrorKind, message: string, status?: number): KronosError {
    const error = new KronosError(kind, message, status);
    if (kind !== "disabled" && kind !== "not_configured") {
      this.lastError = { kind, message, at: new Date(this.now()).toISOString() };
      this.options.logger?.warn({ kind, status }, "kronos request failed");
    }
    return error;
  }
}
