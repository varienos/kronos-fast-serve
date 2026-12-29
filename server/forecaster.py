"""Kronos forecaster — lazy model loading + chunked path sampling.

torch / pandas / the vendored ``model`` package are imported lazily so the
contract tests and validation layer run without them.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Sequence
from typing import Any

from download_models import load_available_models, validate_model_list
from validation import MODELS, ForecastRequest

# Memory bound per ``predict_batch`` call; paths above it are sampled in chunks.
DEFAULT_MAX_BATCH = 32

COLUMNS = ["open", "high", "low", "close", "volume", "amount"]


class Forecaster:
    def __init__(
        self,
        threads: int = 4,
        max_batch: int = DEFAULT_MAX_BATCH,
        available_models: Sequence[str] | None = None,
    ) -> None:
        if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
            raise ValueError("threads must be an integer >= 1")
        if isinstance(max_batch, bool) or not isinstance(max_batch, int) or max_batch < 1:
            raise ValueError("max_batch must be an integer >= 1")
        if available_models is None:
            resolved = load_available_models()
        else:
            resolved = validate_model_list(available_models)
        self.threads = threads
        self.max_batch = max_batch
        self._available = list(resolved)
        self._predictors: dict[str, Any] = {}
        self._load_lock = threading.Lock()
        self._configured = False

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def available(self) -> list[str]:
        return list(self._available)

    @property
    def loaded(self) -> list[str]:
        return [name for name in self._available if name in self._predictors]

    def _configure_torch(self) -> None:
        if self._configured:
            return
        import torch

        torch.set_num_threads(self.threads)
        self._configured = True

    def predictor(self, name: str) -> Any:
        if name not in self._available:
            raise ValueError(f"model '{name}' is not available in this server instance")
        with self._load_lock:
            cached = self._predictors.get(name)
            if cached is not None:
                return cached
            self._configure_torch()
            from model import Kronos, KronosPredictor, KronosTokenizer

            model_id, tokenizer_id, context = MODELS[name]
            tokenizer = KronosTokenizer.from_pretrained(tokenizer_id)
            model = Kronos.from_pretrained(model_id)
            # Upstream loader leaves modules in training mode (dropout active); inference needs eval().
            tokenizer.eval()
            model.eval()
            predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=context)
            # Bit-equal forecasts vs upstream without re-encoding history on every step.
            from fast_inference import attach

            attach(predictor)
            self._predictors[name] = predictor
            return predictor

    def forecast(self, req: ForecastRequest) -> dict:
        import numpy as np
        import pandas as pd
        import torch

        predictor = self.predictor(req.model)
        frame = pd.DataFrame(
            [row[1:] for row in req.bars],
            columns=COLUMNS,
        )
        x_ts = pd.Series(pd.to_datetime([int(row[0]) for row in req.bars], unit="ms"))
        last_open_ms = int(req.bars[-1][0])
        y_ts = pd.Series(
            pd.to_datetime([last_open_ms + req.bar_ms * (i + 1) for i in range(req.horizon)], unit="ms")
        )

        started = time.perf_counter()
        if req.seed is not None:
            torch.manual_seed(req.seed)
            np.random.seed(req.seed % (2**32))
        terminal: list[float] = []
        min_low: list[float] = []
        max_high: list[float] = []
        quote_volume_sum: list[float] = []
        remaining = req.paths
        while remaining > 0:
            chunk = min(remaining, self.max_batch)
            remaining -= chunk
            preds = predictor.predict_batch(
                [frame] * chunk,
                [x_ts] * chunk,
                [y_ts] * chunk,
                pred_len=req.horizon,
                T=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
                sample_count=1,
                verbose=False,
            )
            for df in preds:
                close = df["close"].to_numpy(dtype=float)
                low = df["low"].to_numpy(dtype=float)
                high = df["high"].to_numpy(dtype=float)
                terminal.append(float(close[-1]))
                # Path extremes cover closes too so minLow <= terminalClose <= maxHigh always holds.
                min_low.append(float(min(low.min(), close.min())))
                max_high.append(float(max(high.max(), close.max())))
                # Predicted quote volume summed over the horizon; raw model output.
                quote_volume_sum.append(float(df["amount"].to_numpy(dtype=float).sum()))
        elapsed_ms = int(round((time.perf_counter() - started) * 1000))
        for series in (terminal, min_low, max_high):
            if not all(math.isfinite(v) and v > 0 for v in series):
                raise RuntimeError("model produced non-positive or non-finite price values")
        if not all(math.isfinite(v) for v in quote_volume_sum):
            raise RuntimeError("model produced non-finite volume values")
        return {
            "model": req.model,
            "horizon": req.horizon,
            "paths": req.paths,
            "lastBarOpenMs": last_open_ms,
            "lastClose": float(req.bars[-1][4]),
            "terminalClose": terminal,
            "minLow": min_low,
            "maxHigh": max_high,
            "quoteVolumeSum": quote_volume_sum,
            "elapsedMs": elapsed_ms,
        }
