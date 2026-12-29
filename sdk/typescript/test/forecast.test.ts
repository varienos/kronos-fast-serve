import { describe, expect, it } from "vitest";
import {
  KronosForecastError,
  linearQuantile,
  summarizeKronosForecast,
  type KronosForecast,
} from "../src/forecast.js";

// Expected values verified against NumPy (np.quantile linear interpolation, np.std ddof=0).
const FORECAST: KronosForecast = {
  model: "small",
  horizon: 15,
  paths: 8,
  lastBarOpenMs: 1_000,
  lastClose: 100,
  terminalClose: [101, 99, 102, 98, 100, 103, 97, 100.5],
  minLow: [99, 97, 98, 96, 99.5, 100, 95, 99],
  maxHigh: [102, 100.5, 103, 100, 101, 104, 99, 101],
  elapsedMs: 10,
};

describe("summarizeKronosForecast", () => {
  it("matches NumPy definitions for long direction", () => {
    const summary = summarizeKronosForecast(FORECAST, "long");
    expect(summary.paths).toBe(8);
    expect(summary.upShare).toBe(0.5);
    expect(summary.adverseShare).toBe(0.375);
    expect(summary.medianTerminalReturnPct).toBeCloseTo(0.25, 10);
    expect(summary.spreadPct).toBeCloseTo(1.8791836922716199, 10);
    expect(summary.adverseExtremeQuantile(0.1)).toBeCloseTo(95.7, 10);
    expect(summary.adverseExtremeQuantile(0.25)).toBeCloseTo(96.75, 10);
    expect(summary.adverseExtremeOffset(0.1)).toBeCloseTo(-0.043, 10);
    expect(summary.adverseExtremeOffset(0.5)).toBeCloseTo(-0.015, 10);
  });

  it("mirrors correctly for short direction using (1 - q) of maxHigh", () => {
    const summary = summarizeKronosForecast(FORECAST, "short");
    expect(summary.upShare).toBe(0.5);
    expect(summary.adverseShare).toBe(0.5);
    expect(summary.adverseExtremeQuantile(0.1)).toBeCloseTo(103.3, 10);
    expect(summary.adverseExtremeQuantile(0.25)).toBeCloseTo(102.25, 10);
    expect(summary.adverseExtremeOffset(0.1)).toBeCloseTo(0.033, 10);
    expect(summary.adverseExtremeOffset(0.5)).toBeCloseTo(0.01, 10);
  });

  it("returns min and max at boundary quantiles 0 and 1", () => {
    const long = summarizeKronosForecast(FORECAST, "long");
    expect(long.adverseExtremeQuantile(0)).toBe(95);
    expect(long.adverseExtremeQuantile(1)).toBe(100);
    const short = summarizeKronosForecast(FORECAST, "short");
    expect(short.adverseExtremeQuantile(0)).toBe(104);
    expect(short.adverseExtremeQuantile(1)).toBe(99);
  });

  it("rejects malformed inputs", () => {
    const summary = summarizeKronosForecast(FORECAST, "long");
    expect(() => summary.adverseExtremeQuantile(-0.1)).toThrow(KronosForecastError);
    expect(() => summary.adverseExtremeQuantile(1.1)).toThrow(KronosForecastError);
    expect(() => summary.adverseExtremeQuantile(Number.NaN)).toThrow(KronosForecastError);
    expect(() => summarizeKronosForecast(FORECAST, "flat" as never)).toThrow(KronosForecastError);
    expect(() => summarizeKronosForecast({ ...FORECAST, terminalClose: [101] }, "long")).toThrow(/length/);
    expect(() =>
      summarizeKronosForecast({ ...FORECAST, minLow: [...FORECAST.minLow.slice(0, 7), Number.NaN] }, "long"),
    ).toThrow(/positive finite/);
    expect(() => summarizeKronosForecast({ ...FORECAST, lastClose: 0 }, "long")).toThrow(/lastClose/);
    expect(() =>
      summarizeKronosForecast({ ...FORECAST, paths: 0, terminalClose: [], minLow: [], maxHigh: [] }, "long"),
    ).toThrow(/paths/);
  });
});

describe("linearQuantile", () => {
  it("handles singleton arrays and rejects empty series", () => {
    expect(linearQuantile([5], 0.3)).toBe(5);
    expect(() => linearQuantile([], 0.5)).toThrow(KronosForecastError);
  });
});
