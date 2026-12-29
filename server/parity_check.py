"""Parity check: service output vs direct KronosPredictor.predict_batch.

Run inside the service image (same torch build, same KRONOS_THREADS):

    docker run --rm --network none -e KRONOS_THREADS=4 --entrypoint python <image> parity_check.py --model mini

Modes:
  default      in-process: the service code path (Forecaster.forecast) vs a direct predict_batch call.
  --url URL    the running service over HTTP (token from KRONOS_SERVICE_TOKEN) vs the direct call.

Both sides use the same deterministic synthetic 1-minute series, the same seed and
sample_count=1. Exit code 0 only when the maximum relative terminalClose difference <= 1e-6
and a repeated identical request is identical.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.request

TOLERANCE = 1e-6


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


def direct_terminals(payload: dict) -> list[float]:
    """Direct KronosPredictor.predict_batch call, independent of forecaster.py."""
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
    n = payload["paths"]
    torch.manual_seed(payload["seed"])
    preds = predictor.predict_batch(
        [frame] * n,
        [x_ts] * n,
        [y_ts] * n,
        pred_len=payload["horizon"],
        T=payload["temperature"],
        top_k=payload["topK"],
        top_p=payload["topP"],
        sample_count=1,
        verbose=False,
    )
    return [float(df["close"].iloc[-1]) for df in preds]


def http_forecast(url: str, token: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url.rstrip("/") + "/forecast",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read())


def max_relative_diff(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return math.inf
    return max((abs(x - y) / max(abs(y), 1e-12) for x, y in zip(a, b)), default=0.0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["mini", "small", "base"], default="mini")
    parser.add_argument("--paths", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--bars", type=int, default=400)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--url", help="compare a running service (HTTP) instead of the in-process path")
    args = parser.parse_args()

    payload = build_request(args)
    if args.url:
        token = os.environ.get("KRONOS_SERVICE_TOKEN", "")
        first = http_forecast(args.url, token, payload)
        second = http_forecast(args.url, token, payload)
        service_terminals = first["terminalClose"]
        repeat_equal = first["terminalClose"] == second["terminalClose"] and first["minLow"] == second["minLow"]
        source = f"http {args.url}"
    else:
        from forecaster import Forecaster
        from validation import validate_forecast

        forecaster = Forecaster(threads=int(os.environ.get("KRONOS_THREADS", "4")))
        req = validate_forecast(payload)
        first = forecaster.forecast(req)
        second = forecaster.forecast(req)
        service_terminals = first["terminalClose"]
        repeat_equal = first["terminalClose"] == second["terminalClose"] and first["minLow"] == second["minLow"]
        source = "in-process Forecaster.forecast"

    direct = direct_terminals(payload)
    diff = max_relative_diff(service_terminals, direct)
    bit_equal = service_terminals == direct
    print(f"model={args.model} paths={args.paths} horizon={args.horizon} seed={args.seed} threads={os.environ.get('KRONOS_THREADS', '4')}")
    print(f"service source: {source}")
    print(f"max relative terminalClose diff = {diff:.3e} (bit-equal: {bit_equal}); tolerance {TOLERANCE:.0e}")
    print(f"same request twice identical: {repeat_equal}")
    ok = diff <= TOLERANCE and repeat_equal
    print("PARITY OK" if ok else "PARITY FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
