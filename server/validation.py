"""Kronos service request validation — pure Python, no torch or FastAPI needed.

Every rule maps to HTTP 422 with a machine-readable ``code``; error messages
never echo request values or caller-supplied field names, and auth tokens never
reach this module.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

# Model -> (model repo, tokenizer repo, context window in bars).
MODELS: dict[str, tuple[str, str, int]] = {
    "mini": ("NeoQuasar/Kronos-mini", "NeoQuasar/Kronos-Tokenizer-2k", 2048),
    "small": ("NeoQuasar/Kronos-small", "NeoQuasar/Kronos-Tokenizer-base", 512),
    "base": ("NeoQuasar/Kronos-base", "NeoQuasar/Kronos-Tokenizer-base", 512),
}

MAX_BODY_BYTES = 2 * 1024 * 1024
MIN_BARS = 64
BAR_MS_MIN = 1_000
BAR_MS_MAX = 86_400_000
# Strictly below pandas nanosecond Timestamp.max (~9_223_372_036_854 ms, 2262-04-11).
MAX_OPEN_MS = 9_223_372_036_000
PRIORITIES = ("live", "background")
ALLOWED_FIELDS = frozenset(
    {"model", "barMs", "bars", "horizon", "paths", "temperature", "topP", "topK", "seed", "priority"}
)


class ValidationError(Exception):
    """Request rejected with HTTP 422."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ForecastRequest:
    model: str
    bar_ms: int
    bars: list[list[float]]  # [openMs, open, high, low, close, volume, amount]
    horizon: int
    paths: int
    temperature: float
    top_p: float
    top_k: int
    seed: int | None
    priority: str


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _as_finite_float(value: Any) -> float | None:
    """Convert int/float to finite binary64 without raising OverflowError on huge ints."""
    if not _is_number(value):
        return None
    try:
        as_float = float(value)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(as_float):
        return None
    return as_float


def _as_exact_int(value: Any) -> int | None:
    """Accept exact JSON integer values (int or integral finite float) without OverflowError."""
    if _is_int(value):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def _bounded_int(payload: dict, key: str, lo: int, hi: int, default: int | None = None) -> int:
    if key not in payload:
        if default is None:
            raise ValidationError("missing_field", f"{key} is required")
        return default
    value = payload[key]
    if not _is_int(value):
        raise ValidationError("invalid_field", f"{key} must be an integer")
    if value < lo or value > hi:
        raise ValidationError("out_of_range", f"{key} must be within {lo}..{hi}")
    return value


def _bounded_float(payload: dict, key: str, lo: float, hi: float, default: float) -> float:
    if key not in payload:
        return default
    value = _as_finite_float(payload[key])
    if value is None:
        raise ValidationError("invalid_field", f"{key} must be a finite number")
    if value < lo or value > hi:
        raise ValidationError("out_of_range", f"{key} must be within {lo}..{hi}")
    return value


def validate_forecast(
    payload: Any,
    *,
    available_models: Collection[str] | None = None,
) -> ForecastRequest:
    if not isinstance(payload, dict):
        raise ValidationError("invalid_body", "body must be a JSON object")
    unknown = set(payload) - ALLOWED_FIELDS
    if unknown:
        raise ValidationError("unknown_field", f"request contains {len(unknown)} unknown field(s)")

    model = payload.get("model")
    if not isinstance(model, str) or model not in MODELS:
        raise ValidationError("invalid_model", "model must be one of mini, small, base")
    if available_models is not None and model not in available_models:
        raise ValidationError("model_not_available", "requested model is not enabled in this server image")
    context = MODELS[model][2]

    bar_ms = _bounded_int(payload, "barMs", BAR_MS_MIN, BAR_MS_MAX)
    horizon = _bounded_int(payload, "horizon", 1, 120)
    paths = _bounded_int(payload, "paths", 1, 100)
    temperature = _bounded_float(payload, "temperature", 0.1, 2.0, 1.0)
    top_p = _bounded_float(payload, "topP", 0.1, 1.0, 0.9)
    top_k = _bounded_int(payload, "topK", 0, 1000, default=0)
    seed: int | None = None
    if "seed" in payload and payload["seed"] is not None:
        seed = _bounded_int(payload, "seed", 0, 2**63 - 1)
    priority = payload.get("priority", "live")
    if priority not in PRIORITIES:
        raise ValidationError("invalid_priority", "priority must be live or background")

    bars = payload.get("bars")
    if not isinstance(bars, list):
        raise ValidationError("invalid_bars", "bars must be an array")
    if len(bars) < MIN_BARS or len(bars) > context:
        raise ValidationError("invalid_bars_length", f"bars length must be within {MIN_BARS}..{context} for {model}")

    prev_open: int | None = None
    parsed: list[list[float]] = []
    for row in bars:
        if not isinstance(row, list) or len(row) != 7:
            raise ValidationError("invalid_bar_row", "each bar must be [openMs, open, high, low, close, volume, amount]")
        open_ms = _as_exact_int(row[0])
        if open_ms is None or open_ms < 0 or open_ms > MAX_OPEN_MS:
            raise ValidationError("invalid_bar_value", "openMs must be an integer within supported timestamp bounds")
        values: list[float] = []
        for cell in row[1:]:
            num = _as_finite_float(cell)
            if num is None:
                raise ValidationError("invalid_bar_value", "bar values must be finite numbers")
            values.append(num)
        open_, high, low, close, vol, amt = values
        if min(open_, high, low, close) <= 0 or vol < 0 or amt < 0 or high < low:
            raise ValidationError("invalid_bar_value", "prices must be positive, volume non-negative and high >= low")
        if prev_open is not None and open_ms - prev_open != bar_ms:
            raise ValidationError("bars_not_contiguous", "bars must be ascending with openMs spacing exactly barMs")
        prev_open = open_ms
        parsed.append([float(open_ms), open_, high, low, close, vol, amt])

    if prev_open is not None and prev_open + bar_ms * horizon > MAX_OPEN_MS:
        raise ValidationError("invalid_bar_value", "forecast horizon timestamps exceed supported timestamp bounds")

    return ForecastRequest(
        model=model,
        bar_ms=bar_ms,
        bars=parsed,
        horizon=horizon,
        paths=paths,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        seed=seed,
        priority=priority,
    )
