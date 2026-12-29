"""Reproducible speedup & parity benchmark: upstream Kronos loop vs fast_inference KV-cache.

Run inside the service image (or any Python environment with Kronos weights cached):

    docker run --rm --network none -e KRONOS_THREADS=4 --entrypoint python <image> benchmark.py --model small --paths 30
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from forecaster import DEFAULT_MAX_BATCH
from parity_check import _positive_int, max_relative_diff, synthetic_bars


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark upstream Kronos sampling vs KV-cached fast_inference")
    parser.add_argument("--model", choices=["mini", "small", "base"], default="small")
    parser.add_argument("--bars", type=_positive_int, default=400)
    parser.add_argument("--horizon", type=_positive_int, default=15)
    parser.add_argument("--paths", type=_positive_int, default=30)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--threads", type=_positive_int, default=int(os.environ.get("KRONOS_THREADS", "4")))
    parser.add_argument("--max-batch", type=_positive_int, default=DEFAULT_MAX_BATCH)
    args = parser.parse_args()

    import numpy as np
    import pandas as pd
    import torch

    from fast_inference import attach
    from model import Kronos, KronosPredictor, KronosTokenizer
    from validation import MODELS

    torch.set_num_threads(args.threads)
    model_id, tokenizer_id, context = MODELS[args.model]
    tokenizer = KronosTokenizer.from_pretrained(tokenizer_id)
    model = Kronos.from_pretrained(model_id)
    tokenizer.eval()
    model.eval()

    bars = synthetic_bars(args.bars)
    bar_ms = 60_000
    frame = pd.DataFrame([row[1:] for row in bars], columns=["open", "high", "low", "close", "volume", "amount"])
    x_ts = pd.Series(pd.to_datetime([int(r[0]) for r in bars], unit="ms"))
    last = int(bars[-1][0])
    y_ts = pd.Series(pd.to_datetime([last + bar_ms * (i + 1) for i in range(args.horizon)], unit="ms"))

    upstream = KronosPredictor(model, tokenizer, device="cpu", max_context=context)
    cached = attach(KronosPredictor(model, tokenizer, device="cpu", max_context=context))

    def run(predictor: KronosPredictor) -> tuple[float, list[float]]:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed % (2**32))
        t0 = time.perf_counter()
        closes: list[float] = []
        remaining = args.paths
        while remaining > 0:
            chunk = min(remaining, args.max_batch)
            remaining -= chunk
            preds = predictor.predict_batch(
                [frame] * chunk,
                [x_ts] * chunk,
                [y_ts] * chunk,
                pred_len=args.horizon,
                T=1.0,
                top_k=0,
                top_p=0.9,
                sample_count=1,
                verbose=False,
            )
            closes.extend(float(df["close"].iloc[-1]) for df in preds)
        elapsed = time.perf_counter() - t0
        return elapsed, closes

    upstream_s, upstream_closes = run(upstream)
    cached_s, cached_closes = run(cached)
    diff = max_relative_diff(cached_closes, upstream_closes)
    bit_equal = cached_closes == upstream_closes
    speedup = upstream_s / cached_s if cached_s > 0 else float("inf")

    print(
        f"model={args.model} bars={args.bars} horizon={args.horizon} "
        f"paths={args.paths} max_batch={args.max_batch} threads={args.threads}"
    )
    print(f"upstream: {upstream_s:.3f}s")
    print(f"cached:   {cached_s:.3f}s  ({speedup:.2f}x speedup)")
    print(f"exact bit-equal: {bit_equal} | max relative terminalClose diff: {diff:.3e} (tolerance 1e-6)")
    return 0 if diff <= 1e-6 else 1


if __name__ == "__main__":
    sys.exit(main())
