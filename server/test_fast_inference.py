"""Cached sampling loop vs the upstream loop on small random models.

No weights and no network: models are randomly initialised with a fixed seed, so
this only needs torch. Run with ``python test_fast_inference.py``; without torch it
prints [SKIP] (``--require-torch`` turns that into a failure, used in the image build).

For each case both loops run from the same RNG seed and must return the same
forecasts. They consume random numbers in the same order, so equal outputs mean the
cached loop computed the same logits at every step.
"""

from __future__ import annotations

import sys

TOLERANCE = 1e-4


def build(torch, *, n_layers: int, d_model: int, n_heads: int, bits: int):
    from model import Kronos, KronosTokenizer

    torch.manual_seed(1234)
    tokenizer = KronosTokenizer(
        d_in=6,
        d_model=32,
        n_heads=4,
        ff_dim=64,
        n_enc_layers=2,
        n_dec_layers=2,
        ffn_dropout_p=0.0,
        attn_dropout_p=0.0,
        resid_dropout_p=0.0,
        s1_bits=bits,
        s2_bits=bits,
        beta=0.05,
        gamma0=1.0,
        gamma=1.1,
        zeta=0.05,
        group_size=4,
    )
    model = Kronos(
        s1_bits=bits,
        s2_bits=bits,
        n_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        ff_dim=2 * d_model,
        ffn_dropout_p=0.2,
        attn_dropout_p=0.1,
        resid_dropout_p=0.2,
        token_dropout_p=0.1,
        learn_te=True,
    )
    tokenizer.eval()
    model.eval()
    return tokenizer, model


def inputs(torch, *, batch: int, history: int, horizon: int, identical: bool):
    generator = torch.Generator().manual_seed(99)
    rows = 1 if identical else batch
    x = torch.randn(rows, history, 6, generator=generator)
    total = history + horizon
    stamp = torch.stack(
        [
            torch.arange(total) % 60,
            (torch.arange(total) // 60) % 24,
            torch.full((total,), 3),
            torch.full((total,), 17),
            torch.full((total,), 11),
        ],
        dim=-1,
    ).float()
    stamp = stamp.unsqueeze(0).repeat(rows, 1, 1)
    if not identical:
        stamp[:, :, 0] = (stamp[:, :, 0] + torch.arange(rows).unsqueeze(1)) % 60
    if identical:
        x = x.repeat(batch, 1, 1)
        stamp = stamp.repeat(batch, 1, 1)
    return x, stamp[:, :history], stamp[:, history:]


def main() -> int:
    try:
        import numpy as np
        import torch
    except ImportError:
        if "--require-torch" in sys.argv:
            print("[FAIL] torch is required for this run")
            return 1
        print("[SKIP] torch not installed")
        return 0

    from fast_inference import attach, cached_auto_regressive_inference, can_use_cache
    from model.kronos import auto_regressive_inference

    torch.set_num_threads(2)
    cases = [
        # name, batch, sample_count, history, horizon, max_context, identical rows, T, top_k, top_p
        ("service shape: identical rows", 6, 1, 48, 8, 64, True, 1.0, 0, 0.9),
        ("distinct rows with sample_count", 3, 2, 40, 6, 64, False, 1.0, 0, 0.9),
        ("single row, many samples", 1, 5, 32, 10, 64, True, 0.8, 5, 1.0),
        ("window exactly full", 4, 1, 56, 8, 64, True, 1.0, 0, 0.99),
        ("one-step horizon", 2, 2, 20, 1, 64, False, 1.0, 0, 0.9),
        ("window slides: upstream loop is used", 2, 1, 60, 8, 64, True, 1.0, 0, 0.9),
    ]
    failures = 0
    for layers, d_model, heads in ((2, 32, 4), (3, 64, 8)):
        tokenizer, model = build(torch, n_layers=layers, d_model=d_model, n_heads=heads, bits=4)
        for name, batch, samples, history, horizon, context, identical, temp, top_k, top_p in cases:
            x, x_stamp, y_stamp = inputs(torch, batch=batch, history=history, horizon=horizon, identical=identical)
            torch.manual_seed(7)
            expected = auto_regressive_inference(
                tokenizer, model, x, x_stamp, y_stamp, context, horizon, 5, temp, top_k, top_p, samples, False
            )
            torch.manual_seed(7)
            actual = cached_auto_regressive_inference(
                tokenizer, model, x, x_stamp, y_stamp, context, horizon, 5, temp, top_k, top_p, samples, False
            )
            cached = can_use_cache(model, history, horizon, context)
            if cached != (history + horizon <= context):
                print(f"[FAIL] layers={layers} {name}: cache decision {cached}")
                failures += 1
                continue
            if expected.shape != actual.shape:
                print(f"[FAIL] layers={layers} {name}: shape {actual.shape} != {expected.shape}")
                failures += 1
                continue
            diff = float(np.max(np.abs(expected - actual) / np.maximum(np.abs(expected), 1e-6)))
            if not np.isfinite(diff) or diff > TOLERANCE:
                print(f"[FAIL] layers={layers} {name}: max relative difference {diff:.3e}")
                failures += 1
            else:
                print(f"[ OK ] layers={layers} {name}: max relative difference {diff:.1e}")

    # Different seeds must give different paths (guards against a loop that ignores sampling).
    tokenizer, model = build(torch, n_layers=2, d_model=32, n_heads=4, bits=4)
    x, x_stamp, y_stamp = inputs(torch, batch=4, history=48, horizon=8, identical=True)
    torch.manual_seed(1)
    first = cached_auto_regressive_inference(tokenizer, model, x, x_stamp, y_stamp, 64, 8, 5, 1.0, 0, 0.9, 1, False)
    torch.manual_seed(2)
    second = cached_auto_regressive_inference(tokenizer, model, x, x_stamp, y_stamp, 64, 8, 5, 1.0, 0, 0.9, 1, False)
    if np.array_equal(first, second):
        print("[FAIL] different seeds produced identical paths")
        failures += 1
    elif np.array_equal(first[0], first[1]) and np.array_equal(first[1], first[2]):
        print("[FAIL] all paths of one request are identical")
        failures += 1
    else:
        print("[ OK ] seeds and paths differ")

    # Training mode keeps the upstream loop (dropout would not be reproducible with a cache).
    model.train()
    if can_use_cache(model, 48, 8, 64):
        print("[FAIL] cache used in training mode")
        failures += 1
    else:
        print("[ OK ] training mode falls back to upstream")
    model.eval()

    # attach() only changes the predictor it is given.
    from model import KronosPredictor

    plain = KronosPredictor(model, tokenizer, device="cpu", max_context=64)
    patched = attach(KronosPredictor(model, tokenizer, device="cpu", max_context=64))
    if "generate" in vars(plain) or "generate" not in vars(patched):
        print("[FAIL] attach leaked to another predictor or did not attach")
        failures += 1
    else:
        print("[ OK ] attach is per predictor")

    print("all checks passed" if failures == 0 else f"{failures} check(s) failed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
