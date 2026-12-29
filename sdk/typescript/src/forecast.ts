/**
 * Pure, zero-dependency forecast distribution summaries for Kronos path outputs.
 *
 * Quantile interpolation matches NumPy ``np.quantile(..., method="linear")`` and
 * dispersion matches population standard deviation ``np.std(..., ddof=0)``.
 */

export type KronosModel = "mini" | "small" | "base";
export type KronosDirection = "long" | "short";

/** Response payload returned by ``POST /forecast`` (one entry per sampled path). */
export interface KronosForecast {
  model: KronosModel;
  horizon: number;
  paths: number;
  lastBarOpenMs: number;
  lastClose: number;
  terminalClose: number[];
  minLow: number[];
  maxHigh: number[];
  /** Optional per-path horizon sum of raw predicted quote volume (``amount``). */
  quoteVolumeSum?: number[];
  elapsedMs: number;
}

export interface KronosForecastSummary {
  paths: number;
  /** Share of sampled paths ending strictly ABOVE ``lastClose`` (0..1). */
  upShare: number;
  /** Share of sampled paths ending strictly against ``direction`` (0..1). */
  adverseShare: number;
  /** Median terminal percentage return relative to ``lastClose``. */
  medianTerminalReturnPct: number;
  /** Population std dev (ddof=0) of ``log(terminalClose / lastClose)``, in percent. */
  spreadPct: number;
  /**
   * Adverse path-extreme price at quantile ``q`` (0..1):
   * - ``long``: q-quantile of ``minLow``
   * - ``short``: (1 - q)-quantile of ``maxHigh``
   */
  adverseExtremeQuantile(q: number): number;
  /** Relative offset ``adverseExtremeQuantile(q) / lastClose - 1``. */
  adverseExtremeOffset(q: number): number;
}

export class KronosForecastError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "KronosForecastError";
  }
}

const isPositiveFinite = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value) && value > 0;

/** Linear quantile matching ``numpy.quantile(..., method="linear")`` for ``q`` in ``[0, 1]``. */
export function linearQuantile(values: readonly number[], q: number): number {
  if (values.length === 0) throw new KronosForecastError("quantile of an empty series");
  if (!Number.isFinite(q) || q < 0 || q > 1) {
    throw new KronosForecastError(`quantile must be within 0..1, got ${q}`);
  }
  const sorted = [...values].sort((a, b) => a - b);
  const position = q * (sorted.length - 1);
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  if (lower === upper) return sorted[lower]!;
  const fraction = position - lower;
  return sorted[lower]! + (sorted[upper]! - sorted[lower]!) * fraction;
}

function assertForecastShape(forecast: KronosForecast): void {
  const { paths, lastClose, terminalClose, minLow, maxHigh } = forecast;
  if (!Number.isInteger(paths) || paths < 1) {
    throw new KronosForecastError("forecast paths must be a positive integer");
  }
  if (!isPositiveFinite(lastClose)) {
    throw new KronosForecastError("forecast lastClose must be a positive finite number");
  }
  for (const [name, series] of [
    ["terminalClose", terminalClose],
    ["minLow", minLow],
    ["maxHigh", maxHigh],
  ] as const) {
    if (!Array.isArray(series) || series.length !== paths) {
      throw new KronosForecastError(`forecast ${name} length must equal paths`);
    }
    if (!series.every(isPositiveFinite)) {
      throw new KronosForecastError(`forecast ${name} must be positive finite numbers`);
    }
  }
}

export function summarizeKronosForecast(
  forecast: KronosForecast,
  direction: KronosDirection,
): KronosForecastSummary {
  if (direction !== "long" && direction !== "short") {
    throw new KronosForecastError(`unsupported direction: ${String(direction)}`);
  }
  assertForecastShape(forecast);
  const { paths, lastClose, terminalClose, minLow, maxHigh } = forecast;

  const up = terminalClose.filter((value) => value > lastClose).length;
  const down = terminalClose.filter((value) => value < lastClose).length;
  const logs = terminalClose.map((value) => Math.log(value / lastClose));
  const meanLog = logs.reduce((sum, value) => sum + value, 0) / paths;
  const variance = logs.reduce((sum, value) => sum + (value - meanLog) ** 2, 0) / paths;

  const adverseExtremeQuantile = (q: number): number =>
    direction === "long" ? linearQuantile(minLow, q) : linearQuantile(maxHigh, 1 - q);

  return {
    paths,
    upShare: up / paths,
    adverseShare: (direction === "long" ? down : up) / paths,
    medianTerminalReturnPct: (linearQuantile(terminalClose, 0.5) / lastClose - 1) * 100,
    spreadPct: Math.sqrt(variance) * 100,
    adverseExtremeQuantile,
    adverseExtremeOffset: (q: number) => adverseExtremeQuantile(q) / lastClose - 1,
  };
}
