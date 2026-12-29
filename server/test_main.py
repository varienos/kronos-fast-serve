"""Contract tests for kronos-fast-serve — pure stdlib core + optional HTTP & Forecaster layers.

    python3 server/test_main.py
    python3 server/test_main.py --require-http
    python3 server/test_main.py --require-http --require-forecaster

The validation + gate + manifest layers need only the stdlib. The HTTP layer
runs when ``fastapi`` and ``httpx`` are importable (or fails with ``--require-http``).
The Forecaster layer runs when ``numpy``, ``pandas``, and ``torch`` are importable
(or fails with ``--require-forecaster``).

Exit code 0 = all pass, 1 = a failure.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from collections.abc import Iterator

if sys.version_info < (3, 12):  # noqa: UP036 — friendly guard for macOS system Python 3.9
    raise SystemExit(
        f"kronos-fast-serve requires Python >= 3.12 (running {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro})"
    )

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SENTINEL_TOKEN = "sentinel-token-DO-NOT-LEAK-0123456789"

from download_models import load_available_models, resolve_models, write_manifest  # noqa: E402
from gate import Busy, InferenceGate  # noqa: E402
from validation import MAX_BODY_BYTES, MAX_OPEN_MS, ValidationError, validate_forecast  # noqa: E402

failures = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail and not ok else ""))
    if not ok:
        failures += 1


def make_bars(count: int = 80, bar_ms: int = 60_000, start: int = 1_764_000_000_000) -> list[list[float]]:
    rows = []
    price = 100.0
    for i in range(count):
        close = price + (1 if i % 2 else -1) * 0.2
        rows.append([start + i * bar_ms, price, max(price, close) + 0.1, min(price, close) - 0.1, close, 5.0, 5.0 * close])
        price = close
    return rows


def make_payload(**overrides) -> dict:
    payload = {
        "model": "mini",
        "barMs": 60_000,
        "bars": make_bars(),
        "horizon": 15,
        "paths": 10,
        "temperature": 1.0,
        "topP": 0.9,
        "topK": 0,
        "seed": 7,
        "priority": "live",
    }
    payload.update(overrides)
    return payload


def rejects(payload, code: str, *, available_models=None) -> tuple[bool, str]:
    try:
        validate_forecast(payload, available_models=available_models)
    except ValidationError as exc:
        return exc.code == code, f"got {exc.code}"
    return False, "accepted"


def download_models_tests() -> None:
    check(
        "download_models: empty/None defaults to all models",
        resolve_models(None) == ["mini", "small", "base"] and resolve_models("  ") == ["mini", "small", "base"],
    )
    check("download_models: subset & deduplication", resolve_models("mini, small, mini") == ["mini", "small"])
    bad_rejected = False
    try:
        resolve_models("mini,large")
    except ValueError:
        bad_rejected = True
    check("download_models: unknown model raises ValueError", bad_rejected)

    with tempfile.TemporaryDirectory() as tmp:
        check(
            "download_models: load_available_models defaults when manifest absent",
            load_available_models(env_spec="", hf_home=tmp) == ["mini", "small", "base"],
        )
        write_manifest(["mini", "small"], hf_home=tmp)
        check(
            "download_models: reads manifest written to HF_HOME",
            load_available_models(env_spec="", hf_home=tmp) == ["mini", "small"],
        )
        check(
            "download_models: explicit env may narrow baked manifest",
            load_available_models(env_spec="mini", hf_home=tmp) == ["mini"],
        )
        widened_rejected = False
        try:
            load_available_models(env_spec="base", hf_home=tmp)
        except ValueError:
            widened_rejected = True
        check("download_models: explicit env cannot widen baked manifest", widened_rejected)

        for label, bad_models in (("empty list", []), ("empty string element", [""]), ("csv inside list", ["mini,base"])):
            rejected = False
            try:
                write_manifest(bad_models, hf_home=tmp)
            except ValueError:
                rejected = True
            check(f"download_models: write_manifest rejects {label}", rejected)

        manifest_file = os.path.join(tmp, "available_models.json")
        for label, content in (("empty string entry", '{"models":[""]}'), ("csv entry", '{"models":["mini,base"]}')):
            with open(manifest_file, "w", encoding="utf-8") as handle:
                handle.write(content)
            rejected = False
            try:
                load_available_models(env_spec="", hf_home=tmp)
            except ValueError:
                rejected = True
            check(f"download_models: read_manifest rejects {label}", rejected)


def validation_tests() -> None:
    req = validate_forecast(make_payload())
    check("validation: valid request parses", req.model == "mini" and req.paths == 10 and len(req.bars) == 80)
    check("validation: defaults (temperature/topP/topK/priority)", validate_forecast({**make_payload()}).priority == "live")
    minimal = make_payload()
    for key in ("temperature", "topP", "topK", "seed", "priority"):
        minimal.pop(key)
    parsed = validate_forecast(minimal)
    check(
        "validation: optional fields default",
        (parsed.temperature, parsed.top_p, parsed.top_k, parsed.seed, parsed.priority) == (1.0, 0.9, 0, None, "live"),
    )

    gap = make_bars()
    gap[40][0] += 60_000  # skip a bar
    check("validation: gap in bars -> bars_not_contiguous", *rejects(make_payload(bars=gap), "bars_not_contiguous"))
    dup = make_bars()
    dup[10][0] = dup[9][0]
    check("validation: duplicate/non-ascending openMs rejected", *rejects(make_payload(bars=dup), "bars_not_contiguous"))
    nan_bars = make_bars()
    nan_bars[5][4] = float("nan")
    check("validation: NaN rejected", *rejects(make_payload(bars=nan_bars), "invalid_bar_value"))
    inf_bars = make_bars()
    inf_bars[5][2] = float("inf")
    check("validation: infinity rejected", *rejects(make_payload(bars=inf_bars), "invalid_bar_value"))

    # Regression B1: huge integers (10**400) must raise ValidationError (422), never OverflowError (500).
    huge_temp = make_payload(temperature=10**400)
    check("validation: huge integer temperature -> 422 invalid_field", *rejects(huge_temp, "invalid_field"))
    huge_bar = make_bars()
    huge_bar[2][4] = 10**400
    check("validation: huge integer bar price -> 422 invalid_bar_value", *rejects(make_payload(bars=huge_bar), "invalid_bar_value"))
    huge_open = make_bars()
    huge_open[0][0] = 10**400
    check("validation: huge integer openMs -> 422 invalid_bar_value", *rejects(make_payload(bars=huge_open), "invalid_bar_value"))

    # Regression B2: timestamps exceeding pandas 2262 upper bound rejected with 422.
    year_3000 = make_bars(start=32_503_680_000_000)
    check("validation: openMs above pandas 2262 cap -> 422 invalid_bar_value", *rejects(make_payload(bars=year_3000), "invalid_bar_value"))
    near_cap_start = MAX_OPEN_MS - 80 * 60_000
    horizon_overflow = make_bars(count=80, bar_ms=60_000, start=near_cap_start)
    check(
        "validation: horizon crossing MAX_OPEN_MS -> 422 invalid_bar_value",
        *rejects(make_payload(bars=horizon_overflow, horizon=15), "invalid_bar_value"),
    )

    neg = make_bars()
    neg[3][3] = -1.0
    check("validation: non-positive price rejected", *rejects(make_payload(bars=neg), "invalid_bar_value"))
    check("validation: bool cell rejected", *rejects(make_payload(bars=[[True] * 7] * 70), "invalid_bar_value"))
    check("validation: short row rejected", *rejects(make_payload(bars=[[1, 2, 3]] * 70), "invalid_bar_row"))
    check("validation: too few bars", *rejects(make_payload(bars=make_bars(63)), "invalid_bars_length"))
    check("validation: small context cap 512", *rejects(make_payload(model="small", bars=make_bars(513)), "invalid_bars_length"))
    check("validation: mini accepts up to 2048", validate_forecast(make_payload(bars=make_bars(2048))) is not None)
    check("validation: mini rejects 2049", *rejects(make_payload(bars=make_bars(2049)), "invalid_bars_length"))
    check("validation: unknown model", *rejects(make_payload(model="large"), "invalid_model"))
    check(
        "validation: unbaked subset model -> model_not_available",
        *rejects(make_payload(model="base"), "model_not_available", available_models=["mini", "small"]),
    )
    check("validation: horizon 0", *rejects(make_payload(horizon=0), "out_of_range"))
    check("validation: horizon 121", *rejects(make_payload(horizon=121), "out_of_range"))
    check("validation: paths 0", *rejects(make_payload(paths=0), "out_of_range"))
    check("validation: paths 101", *rejects(make_payload(paths=101), "out_of_range"))
    check("validation: topK -1", *rejects(make_payload(topK=-1), "out_of_range"))
    check("validation: topK 1001", *rejects(make_payload(topK=1001), "out_of_range"))
    check("validation: topK float", *rejects(make_payload(topK=1.5), "invalid_field"))
    check("validation: temperature 0.05", *rejects(make_payload(temperature=0.05), "out_of_range"))
    check("validation: temperature 2.5", *rejects(make_payload(temperature=2.5), "out_of_range"))
    check("validation: topP 0", *rejects(make_payload(topP=0), "out_of_range"))
    check("validation: topP NaN", *rejects(make_payload(topP=float("nan")), "invalid_field"))
    check("validation: barMs too small", *rejects(make_payload(barMs=10), "out_of_range"))
    check("validation: priority enum", *rejects(make_payload(priority="urgent"), "invalid_priority"))

    # Unknown fields must never echo attacker-supplied key names.
    echoed = False
    try:
        validate_forecast(make_payload(secret_key_should_not_echo=9))
    except ValidationError as exc:
        echoed = exc.code == "unknown_field" and "secret_key_should_not_echo" not in exc.message
    check("validation: unknown field does not echo field name", echoed)

    check("validation: body not an object", *rejects([1, 2], "invalid_body"))
    check("validation: negative seed", *rejects(make_payload(seed=-1), "out_of_range"))


def gate_tests() -> None:
    gate = InferenceGate(max_queue=2)
    release = threading.Event()
    started = threading.Event()
    results: list[str] = []

    def hold() -> None:
        with gate.slot("live"):
            started.set()
            release.wait(5)
            results.append("holder")

    def waiter(tag: str) -> None:
        try:
            with gate.slot("live"):
                results.append(tag)
        except Busy:
            results.append(tag + ":busy")

    holder = threading.Thread(target=hold)
    holder.start()
    started.wait(2)
    waiters = []
    for tag in ("w1", "w2"):
        t = threading.Thread(target=waiter, args=(tag,))
        t.start()
        waiters.append(t)
        for _ in range(100):
            if gate.waiting == len(waiters):
                break
            time.sleep(0.01)
    check("gate: two waiters queued", gate.waiting == 2 and gate.running)
    busy = False
    try:
        with gate.slot("live"):
            pass
    except Busy:
        busy = True
    check("gate: queue full -> Busy for live", busy)
    busy_bg = False
    try:
        with gate.slot("background"):
            pass
    except Busy:
        busy_bg = True
    check("gate: background rejected while busy+queued", busy_bg)
    release.set()
    holder.join(5)
    for t in waiters:
        t.join(5)
    check("gate: FIFO order", results == ["holder", "w1", "w2"], str(results))

    idle = InferenceGate(max_queue=0)
    with idle.slot("background"):
        pass
    check("gate: background runs on idle gate", not idle.running)
    held = threading.Event()
    free = threading.Event()

    def occupy() -> None:
        with idle.slot("live"):
            held.set()
            free.wait(5)

    t = threading.Thread(target=occupy)
    t.start()
    held.wait(2)
    bg_busy = False
    try:
        with idle.slot("background"):
            pass
    except Busy:
        bg_busy = True
    live_busy = False
    try:
        with idle.slot("live"):
            pass
    except Busy:
        live_busy = True
    check("gate: background rejected immediately when occupied", bg_busy)
    check("gate: max_queue=0 rejects live while occupied", live_busy)
    free.set()
    t.join(5)


class FakeForecaster:
    device = "cpu"
    loaded: list[str] = []

    def __init__(self, available: list[str] | None = None) -> None:
        self.available = list(available) if available is not None else ["mini", "small", "base"]
        self.block = threading.Event()
        self.block.set()
        self.entered = threading.Semaphore(0)
        self.calls = 0

    def forecast(self, req) -> dict:
        self.calls += 1
        self.entered.release()
        self.block.wait(10)
        return {
            "model": req.model,
            "horizon": req.horizon,
            "paths": req.paths,
            "lastBarOpenMs": int(req.bars[-1][0]),
            "lastClose": req.bars[-1][4],
            "terminalClose": [100.0] * req.paths,
            "minLow": [99.0] * req.paths,
            "maxHigh": [101.0] * req.paths,
            "quoteVolumeSum": [1_000.0] * req.paths,
            "elapsedMs": 1,
        }


def http_tests(*, required: bool) -> None:
    try:
        from fastapi.testclient import TestClient
    except Exception as exc:  # fastapi / httpx not installed
        if required:
            check("http: required fastapi/httpx installed", False, f"{type(exc).__name__}: {exc}")
        else:
            print(f"[SKIP] http tests — {type(exc).__name__}: fastapi/httpx not installed")
        return

    # Importing main must NOT crash when KRONOS_SERVICE_TOKEN is unset.
    saved_token = os.environ.pop("KRONOS_SERVICE_TOKEN", None)
    try:
        import main as service
        check("startup: importing main without token succeeds", callable(service.create_app))
    finally:
        if saved_token is not None:
            os.environ["KRONOS_SERVICE_TOKEN"] = saved_token

    os.environ["KRONOS_SERVICE_TOKEN"] = SENTINEL_TOKEN

    fake = FakeForecaster()
    app = service.create_app(token=SENTINEL_TOKEN, forecaster=fake, max_queue=1)
    client = TestClient(app)
    auth = {"Authorization": f"Bearer {SENTINEL_TOKEN}"}

    health = client.get("/health")
    body = health.json()
    check(
        "http: /health 200 without auth",
        health.status_code == 200 and body["status"] == "ok" and body["available"] == ["mini", "small", "base"],
    )

    no_auth = client.post("/forecast", json=make_payload())
    check("http: missing token -> 401", no_auth.status_code == 401)
    wrong = client.post("/forecast", json=make_payload(), headers={"Authorization": "Bearer nope"})
    check("http: wrong token -> 401", wrong.status_code == 401)
    check("http: 401 body does not leak token", SENTINEL_TOKEN not in no_auth.text and SENTINEL_TOKEN not in wrong.text)

    ok = client.post("/forecast", json=make_payload(), headers=auth)
    shape = ok.json()
    check(
        "http: valid request -> 200 with documented shape",
        ok.status_code == 200
        and set(shape)
        == {
            "model",
            "horizon",
            "paths",
            "lastBarOpenMs",
            "lastClose",
            "terminalClose",
            "minLow",
            "maxHigh",
            "quoteVolumeSum",
            "elapsedMs",
        }
        and len(shape["terminalClose"]) == shape["paths"] == 10,
        str(shape),
    )

    cases = {
        "gap": make_payload(bars=[*make_bars()[:40], *[[r[0] + 60_000, *r[1:]] for r in make_bars()[40:]]]),
        "horizon": make_payload(horizon=500),
        "paths": make_payload(paths=0),
        "topK": make_payload(topK=5000),
        "huge_int": make_payload(temperature=10**400),
        "year_3000": make_payload(bars=make_bars(start=32_503_680_000_000)),
    }
    for name, payload in cases.items():
        r = client.post("/forecast", json=payload, headers=auth)
        check(
            f"http: 422 for {name}",
            r.status_code == 422 and "code" in r.json() and SENTINEL_TOKEN not in r.text,
            f"{r.status_code} {r.text[:120]}",
        )

    # Subset image: only 'mini' available; /health reports ['mini'], 'small' rejected with 422 model_not_available.
    subset_client = TestClient(service.create_app(token=SENTINEL_TOKEN, forecaster=FakeForecaster(["mini"]), max_queue=1))
    check("http: subset /health reports only baked models", subset_client.get("/health").json()["available"] == ["mini"])
    unbaked = subset_client.post("/forecast", json=make_payload(model="small"), headers=auth)
    check(
        "http: unbaked model -> 422 model_not_available",
        unbaked.status_code == 422 and unbaked.json().get("code") == "model_not_available",
        f"{unbaked.status_code} {unbaked.text[:120]}",
    )

    raw_nan = json.dumps(make_payload()).replace('"temperature": 1.0', '"temperature": NaN')
    r = client.post("/forecast", content=raw_nan, headers={**auth, "Content-Type": "application/json"})
    check("http: raw NaN literal -> 422", r.status_code == 422, f"{r.status_code} {r.text[:120]}")
    r = client.post("/forecast", content=b"{not json", headers={**auth, "Content-Type": "application/json"})
    check("http: malformed JSON -> 422", r.status_code == 422)

    # HTTP 413 on oversized body (Content-Length header present).
    big = b'{"x":"' + b"a" * (MAX_BODY_BYTES + 10) + b'"}'
    r = client.post("/forecast", content=big, headers={**auth, "Content-Type": "application/json"})
    check("http: body over 2 MB -> 413 body_too_large", r.status_code == 413 and r.json().get("code") == "body_too_large", f"{r.status_code}")

    # HTTP 413 on streaming body WITHOUT Content-Length header.
    def chunked_big() -> Iterator[bytes]:
        yield b'{"x":"'
        block = b"a" * 65_536
        for _ in range((MAX_BODY_BYTES // 65_536) + 2):
            yield block
        yield b'"}'

    r_stream = client.post("/forecast", content=chunked_big(), headers={**auth, "Content-Type": "application/json"})
    check(
        "http: streamed body over 2 MB without Content-Length -> 413 body_too_large",
        r_stream.status_code == 413 and r_stream.json().get("code") == "body_too_large",
        f"{r_stream.status_code}",
    )

    # Queue full + background priority (max_queue=1).
    fake.block.clear()
    out: list[tuple[str, int]] = []

    def call(tag: str, priority: str) -> None:
        c = TestClient(app)
        resp = c.post("/forecast", json=make_payload(priority=priority), headers=auth)
        out.append((tag, resp.status_code))

    threads = []
    t_run = threading.Thread(target=call, args=("running", "live"))
    t_run.start()
    threads.append(t_run)
    fake.entered.acquire(timeout=5)
    for _ in range(200):
        if app.state.gate.running:
            break
        time.sleep(0.01)
    t_wait = threading.Thread(target=call, args=("queued", "live"))
    t_wait.start()
    threads.append(t_wait)
    for _ in range(300):
        if app.state.gate.waiting == 1:
            break
        time.sleep(0.01)
    started = time.time()
    call("overflow", "live")
    call("background", "background")
    check("http: queue full -> 429", ("overflow", 429) in out, str(out))
    check("http: background while busy -> immediate 429", ("background", 429) in out and time.time() - started < 2, str(out))
    r = TestClient(app).post("/forecast", json=make_payload(), headers=auth)
    check("http: 429 body has code busy and no token", r.status_code == 429 and r.json().get("code") == "busy" and SENTINEL_TOKEN not in r.text)
    fake.block.set()
    for t in threads:
        t.join(10)
    check("http: running and queued requests complete", ("running", 200) in out and ("queued", 200) in out, str(out))

    class Boom(FakeForecaster):
        def forecast(self, req):
            raise RuntimeError("secret " + SENTINEL_TOKEN)

    boom = TestClient(service.create_app(token=SENTINEL_TOKEN, forecaster=Boom(), max_queue=1))
    r = boom.post("/forecast", json=make_payload(), headers=auth)
    check("http: inference error -> 500 inference_failed, no leak", r.status_code == 500 and r.json().get("code") == "inference_failed" and SENTINEL_TOKEN not in r.text)

    # Startup validation guards.
    for label, kwargs in (
        ("empty token", {"token": "  ", "forecaster": FakeForecaster()}),
        ("max_batch=0", {"token": SENTINEL_TOKEN, "forecaster": FakeForecaster(), "max_batch": 0}),
        ("max_batch=-1", {"token": SENTINEL_TOKEN, "forecaster": FakeForecaster(), "max_batch": -1}),
        ("threads=0", {"token": SENTINEL_TOKEN, "forecaster": FakeForecaster(), "threads": 0}),
        ("max_queue=-1", {"token": SENTINEL_TOKEN, "forecaster": FakeForecaster(), "max_queue": -1}),
    ):
        rejected = False
        try:
            service.create_app(**kwargs)
        except RuntimeError as exc:
            rejected = SENTINEL_TOKEN not in str(exc)
        check(f"startup: {label} refuses to start", rejected)

    os.environ["KRONOS_PRELOAD"] = "base"
    preload_rejected = False
    try:
        service.create_app(token=SENTINEL_TOKEN, forecaster=FakeForecaster(["mini"]))
    except RuntimeError:
        preload_rejected = True
    finally:
        os.environ.pop("KRONOS_PRELOAD", None)
    check("startup: preloading unbaked model refuses to start", preload_rejected)

    os.environ["KRONOS_SERVICE_TOKEN"] = SENTINEL_TOKEN + " \n"
    padded = TestClient(service.create_app(forecaster=FakeForecaster(), max_queue=1))
    r = padded.post("/forecast", json=make_payload(), headers=auth)
    check("http: env token with trailing whitespace/newline is stripped", r.status_code == 200, str(r.status_code))
    os.environ["KRONOS_SERVICE_TOKEN"] = " \n"
    blank = False
    try:
        service.create_app(forecaster=FakeForecaster())
    except RuntimeError:
        blank = True
    check("startup: whitespace-only env token refuses to start", blank)
    os.environ["KRONOS_SERVICE_TOKEN"] = SENTINEL_TOKEN


def forecaster_tests(*, required: bool) -> None:
    """Real Forecaster constructor guards + Forecaster.forecast with a stub predictor."""
    from forecaster import Forecaster

    for label, kwargs in (
        ("threads=0", {"threads": 0}),
        ("max_batch=0", {"max_batch": 0}),
        ("max_batch=-2", {"max_batch": -2}),
        ("empty available_models", {"available_models": []}),
    ):
        rejected = False
        try:
            Forecaster(**kwargs)
        except ValueError:
            rejected = True
        check(f"forecaster: invalid {label} raises ValueError", rejected)

    try:
        import numpy  # noqa: F401
        import pandas as pd
        import torch  # noqa: F401
    except Exception as exc:
        if required:
            check("forecaster: required numpy/pandas/torch installed", False, f"{type(exc).__name__}: {exc}")
        else:
            print(f"[SKIP] forecaster tests — {type(exc).__name__}: numpy/pandas/torch not installed")
        return

    class StubPredictor:
        def __init__(self) -> None:
            self.calls = 0

        def predict_batch(self, df_list, x_list, y_list, pred_len, **_kwargs):
            out = []
            for _ in df_list:
                k = self.calls
                self.calls += 1
                rows = [
                    {
                        "open": 100.0,
                        "high": 102.0 + k,
                        "low": 98.0 - k,
                        "close": 100.0 + k,
                        "volume": 1.0,
                        "amount": 10.0 * (k + 1) + i,
                    }
                    for i in range(pred_len)
                ]
                out.append(pd.DataFrame(rows, index=y_list[0]))
            return out

    forecaster = Forecaster(max_batch=2, available_models=["mini"])
    stub = StubPredictor()
    forecaster._predictors["mini"] = stub
    req = validate_forecast(make_payload(paths=3, horizon=4), available_models=forecaster.available)
    result = forecaster.forecast(req)
    check(
        "forecaster: quoteVolumeSum = per-path horizon sum of predicted amount",
        result["quoteVolumeSum"] == [46.0, 86.0, 126.0],
        str(result["quoteVolumeSum"]),
    )
    check(
        "forecaster: one quoteVolumeSum per path, chunked batches",
        len(result["quoteVolumeSum"]) == result["paths"] == 3 and stub.calls == 3,
    )
    check(
        "forecaster: price summaries unchanged",
        result["terminalClose"] == [100.0, 101.0, 102.0]
        and result["minLow"] == [98.0, 97.0, 96.0]
        and result["maxHigh"] == [102.0, 103.0, 104.0],
        str(result),
    )

    # Non-positive sampled price must fail closed with RuntimeError (aligned with SDK positive price contract).
    class BadPricePredictor:
        def predict_batch(self, df_list, _x_list, y_list, pred_len, **_kwargs):
            return [
                pd.DataFrame(
                    [{"open": 100.0, "high": 101.0, "low": 0.0, "close": 100.0, "volume": 1.0, "amount": 10.0} for _ in range(pred_len)],
                    index=y_list[0],
                )
                for _ in df_list
            ]

    forecaster._predictors["mini"] = BadPricePredictor()
    non_pos_rejected = False
    try:
        forecaster.forecast(req)
    except RuntimeError:
        non_pos_rejected = True
    check("forecaster: non-positive sampled price raises RuntimeError", non_pos_rejected)


def cli_helper_tests() -> None:
    import math

    from parity_check import _positive_int, max_relative_diff

    check("parity_check: empty series returns inf (never vacuous 0.0)", math.isinf(max_relative_diff([], [])))
    zero_rejected = False
    try:
        _positive_int("0")
    except Exception:
        zero_rejected = True
    check("parity_check: _positive_int rejects 0", zero_rejected)


def main() -> int:
    require_http = "--require-http" in sys.argv
    require_forecaster = "--require-forecaster" in sys.argv
    download_models_tests()
    validation_tests()
    gate_tests()
    cli_helper_tests()
    http_tests(required=require_http)
    forecaster_tests(required=require_forecaster)
    if failures:
        print(f"\n{failures} check(s) FAILED")
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
