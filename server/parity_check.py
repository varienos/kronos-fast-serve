"""Parity check: service output vs direct KronosPredictor.predict_batch.

Run inside the service image (same torch build, same KRONOS_THREADS):

    docker run --rm --network none -e KRONOS_THREADS=4 --entrypoint python <image> parity_check.py --model mini

Modes:
  default      in-process: Forecaster.forecast vs direct unmodified predict_batch.
  --url URL    running HTTP service (token from KRONOS_SERVICE_TOKEN) vs direct call.

Both sides use the same deterministic synthetic 1-minute series, identical torch+numpy
seeds, identical batch chunking (``max_batch``), and ``sample_count=1``. All four
output series (``terminalClose``, ``minLow``, ``maxHigh``, ``quoteVolumeSum``) are
verified for parity and repeat determinism.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.request

from forecaster import DEFAULT_MAX_BATCH

TOLERANCE = 1e-6
SERIES_KEYS = ("terminalClose", "minLow", "maxHigh", "quoteVolumeSum")


def synthetic_bars(count: int, bar_ms: int = 60_000, start_ms: int = 1_764_000_000_000) -> list[list[float]]:
    """Deterministic pseudo-BTC series (no external data, no RNG state)."""
    bars: list[list[float]] = []
    price = 60_000.0
    for i in range(count):
        drift = math.sin(i / 17.0) * 18.0 + math.cos(i / 5.0) * 6.0
        open_ = price
        close = price + drift
        high = max(open_, close) + 4.0 + (i % 7)
        low = min(open_, close) - 4.0 - (i % 5)
        volume = 8.0 + (i % 11) * 0.7
        bars.append([float(start_ms + i * bar_ms), open_, high, low, close, volume, volume * close])
        price = close
    return bars


def build_request(args: argparse.Namespace) -> dict:
    return {
        "model": args.model,
        "barMs": 60_000,
        "bars": synthetic_bars(args.bars),
        "horizon": args.horizon,
        "paths": args.paths,
        "temperature": 1.0,
        "topP": 0.9,
        "topK": 0,
        "seed": args.seed,
        "priority": "live",
    }


def direct_series(payload: dict, *, max_batch: int = DEFAULT_MAX_BATCH) -> dict[str, list[float]]:
    """Direct unmodified KronosPredictor.predict_batch call with matching chunking."""
    import numpy as np
    import pandas as pd
    import torch

    from model import Kronos, KronosPredictor, KronosTokenizer
    from validation import MODELS

    torch.set_num_threads(int(os.environ.get("KRONOS_THREADS", "4")))
    model_id, tokenizer_id, context = MODELS[payload["model"]]
    tokenizer = KronosTokenizer.from_pretrained(tokenizer_id)
    model = Kronos.from_pretrained(model_id)
    tokenizer.eval()
    model.eval()
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=context)

    bars = payload["bars"]
    frame = pd.DataFrame([row[1:] for row in bars], columns=["open", "high", "low", "close", "volume", "amount"])
    x_ts = pd.Series(pd.to_datetime([int(r[0]) for r in bars], unit="ms"))
    last = int(bars[-1][0])
    y_ts = pd.Series(pd.to_datetime([last + payload["barMs"] * (i + 1) for i in range(payload["horizon"])], unit="ms"))

    torch.manual_seed(payload["seed"])
    np.random.seed(payload["seed"] % (2**32))
    terminal: list[float] = []
    min_low: list[float] = []
    max_high: list[float] = []
    quote_volume_sum: list[float] = []
    remaining = payload["paths"]
    while remaining > 0:
        chunk = min(remaining, max_batch)
        remaining -= chunk
        preds = predictor.predict_batch(
            [frame] * chunk,
            [x_ts] * chunk,
            [y_ts] * chunk,
            pred_len=payload["horizon"],
            T=payload["temperature"],
            top_k=payload["topK"],
            top_p=payload["topP"],
            sample_count=1,
            verbose=False,
        )
        for df in preds:
            close = df["close"].to_numpy(dtype=float)
            low = df["low"].to_numpy(dtype=float)
            high = df["high"].to_numpy(dtype=float)
            terminal.append(float(close[-1]))
            min_low.append(float(min(low.min(), close.min())))
            max_high.append(float(max(high.max(), close.max())))
            quote_volume_sum.append(float(df["amount"].to_numpy(dtype=float).sum()))
    return {
        "terminalClose": terminal,
        "minLow": min_low,
        "maxHigh": max_high,
        "quoteVolumeSum": quote_volume_sum,
    }


def http_forecast(url: str, token: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url.rstrip("/") + "/forecast",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read())


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return value


def max_relative_diff(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return math.inf
    return max(abs(x - y) / max(abs(y), 1e-12) for x, y in zip(a, b, strict=True))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["mini", "small", "base"], default="mini")
    parser.add_argument("--paths", type=_positive_int, default=10)
    parser.add_argument("--horizon", type=_positive_int, default=15)
    parser.add_argument("--bars", type=_positive_int, default=400)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--max-batch", type=_positive_int, default=int(os.environ.get("KRONOS_MAX_BATCH", str(DEFAULT_MAX_BATCH))))
    parser.add_argument("--url", help="compare a running service (HTTP) instead of the in-process path")
    args = parser.parse_args()

    payload = build_request(args)
    if args.url:
        token = os.environ.get("KRONOS_SERVICE_TOKEN", "")
        first = http_forecast(args.url, token, payload)
        second = http_forecast(args.url, token, payload)
        source = f"http {args.url}"
    else:
        from forecaster import Forecaster
        from validation import validate_forecast

        forecaster = Forecaster(
            threads=int(os.environ.get("KRONOS_THREADS", "4")),
            max_batch=args.max_batch,
        )
        req = validate_forecast(payload, available_models=forecaster.available)
        first = forecaster.forecast(req)
        second = forecaster.forecast(req)
        source = "in-process Forecaster.forecast"

    repeat_equal = all(first[k] == second[k] for k in SERIES_KEYS)
    direct = direct_series(payload, max_batch=args.max_batch)
    diffs = {k: max_relative_diff(first[k], direct[k]) for k in SERIES_KEYS}
    bit_equal = {k: first[k] == direct[k] for k in SERIES_KEYS}
    worst = max(diffs.values())

    print(
        f"model={args.model} paths={args.paths} horizon={args.horizon} "
        f"seed={args.seed} max_batch={args.max_batch} threads={os.environ.get('KRONOS_THREADS', '4')}"
    )
    print(f"service source: {source}")
    for key in SERIES_KEYS:
        print(f"  {key}: max_rel_diff={diffs[key]:.3e} (bit-equal: {bit_equal[key]})")
    print(f"same request twice identical (all 4 series): {repeat_equal}")
    ok = worst <= TOLERANCE and repeat_equal
    print("PARITY OK" if ok else "PARITY FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
