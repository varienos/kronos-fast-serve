/**
 * Pluggable forecast replay stores (In-Memory, Metered wrapper, and PostgreSQL).
 *
 * Compatible with any ``pg.Pool``-like query executor without requiring ``pg`` as
 * a hard runtime dependency.
 */
import type { KronosForecast } from "./forecast.js";
import type { KronosForecastStore } from "./client.js";

/** Minimal structural subset of ``pg.Pool`` required by ``createPostgresKronosForecastStore``. */
export interface PostgresQueryExecutor {
  query<TRow = Record<string, unknown>>(
    text: string,
    values?: readonly unknown[],
  ): Promise<{ rows: TRow[]; rowCount: number | null }>;
}

const PURGE_BATCH = 5_000;

export function createPostgresKronosForecastStore(
  db: PostgresQueryExecutor,
): KronosForecastStore & { purgeOlderThanDays(days: number): Promise<number> } {
  return {
    /**
     * Batch-delete cached forecasts older than ``days`` days (see ``sql/kronos_replay_forecasts.sql``).
     * Requires a positive integer (>= 1); rejects fractional/zero/negative values to prevent accidental full-table wipes.
     */
    async purgeOlderThanDays(days) {
      if (!Number.isInteger(days) || days < 1) {
        throw new RangeError("purgeOlderThanDays requires a positive integer >= 1");
      }
      let deleted = 0;
      for (;;) {
        const result = await db.query(
          `delete from kronos_replay_forecasts where cache_key in (
             select cache_key from kronos_replay_forecasts where created_at < now() - make_interval(days => $1::integer) order by created_at limit ${PURGE_BATCH})`,
          [days],
        );
        deleted += result.rowCount ?? 0;
        if ((result.rowCount ?? 0) < PURGE_BATCH) return deleted;
      }
    },
    async get(key) {
      const result = await db.query<{ forecast: KronosForecast }>(
        "select forecast from kronos_replay_forecasts where cache_key = $1",
        [key],
      );
      return result.rows[0]?.forecast ?? null;
    },
    async put(key, value, meta) {
      await db.query(
        `insert into kronos_replay_forecasts (cache_key, symbol, bar_ms, last_bar_open_ms, horizon, seed, model, paths, forecast)
         values ($1, $2, $3, $4, $5, $6, $7, $8, $9::jsonb) on conflict (cache_key) do nothing`,
        [key, meta.symbol, meta.barMs, value.lastBarOpenMs, value.horizon, meta.seed, value.model, value.paths, JSON.stringify(value)],
      );
    },
  };
}

export function createMemoryKronosForecastStore(): KronosForecastStore & {
  readonly size: number;
  readonly entries: Map<string, KronosForecast>;
} {
  const entries = new Map<string, KronosForecast>();
  return {
    entries,
    get size() {
      return entries.size;
    },
    async get(key) {
      return entries.get(key) ?? null;
    },
    async put(key, value) {
      if (!entries.has(key)) entries.set(key, value);
    },
  };
}

/** Hit/miss counter wrapper for auditing replay cache effectiveness. */
export function createMeteredKronosForecastStore(
  inner: KronosForecastStore,
): KronosForecastStore & { serviceCalls(): number; hits(): number } {
  let hits = 0;
  let misses = 0;
  return {
    async get(key) {
      const value = await inner.get(key);
      if (value) hits++;
      else misses++;
      return value;
    },
    put: (key, value, meta) => inner.put(key, value, meta),
    serviceCalls: () => misses,
    hits: () => hits,
  };
}
