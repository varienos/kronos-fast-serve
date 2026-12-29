"""Cached sampling loop for Kronos (key/value cache + shared history).

The upstream loop (``model/kronos.py`` ``auto_regressive_inference``) re-encodes
the whole window on every generated step and encodes the history once per sampled
path, although all paths of one request share the same history. This loop:

  1. encodes the history once — with a single row when every row is identical —
     and keeps each layer's key/value tensors;
  2. on later steps runs only the newly generated token through the layers,
     attending over the cached keys.

Attention is causal and positions are absolute inside the window, so the result is
the same computation as upstream as long as the window does not slide
(history + horizon <= max_context). When it would slide, or the model is in
training mode, the upstream loop is used unchanged.

``model/`` stays a verbatim vendored copy: the loop is attached per predictor
instance (``attach``), never patched into the upstream module, so
``parity_check.py`` keeps comparing the service against upstream.
"""

from __future__ import annotations

import types
from typing import Any


def _rotate(t: Any, cos: Any, sin: Any) -> Any:
    import torch

    first, second = t.chunk(2, dim=-1)
    return (t * cos) + (torch.cat((-second, first), dim=-1) * sin)


def _cos_sin(rotary: Any, positions: Any) -> tuple[Any, Any]:
    import torch

    freqs = torch.einsum("i,j->ij", positions.type_as(rotary.inv_freq), rotary.inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]


def _heads(attn: Any, t: Any) -> Any:
    batch, length, _ = t.shape
    return t.view(batch, length, attn.n_heads, attn.head_dim).transpose(1, 2)


def _layer_history(layer: Any, x: Any) -> tuple[Any, Any, Any]:
    """Full causal pass over the history; returns (output, rotated keys, values)."""
    import torch
    import torch.nn.functional as F

    attn = layer.self_attn
    batch, length, _ = x.shape
    normed = layer.norm1(x)
    q = _heads(attn, attn.q_proj(normed))
    k = _heads(attn, attn.k_proj(normed))
    v = _heads(attn, attn.v_proj(normed))
    cos, sin = _cos_sin(attn.rotary, torch.arange(length, device=x.device))
    q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    out = out.transpose(1, 2).contiguous().view(batch, length, attn.d_model)
    x = x + attn.out_proj(out)
    x = x + layer.ffn(layer.norm2(x))
    return x, k, v


def _layer_step(layer: Any, x: Any, keys: Any, values: Any, position: int) -> Any:
    """One new token at ``position``; fills that column of the key/value buffers."""
    import torch
    import torch.nn.functional as F

    attn = layer.self_attn
    batch = x.size(0)
    normed = layer.norm1(x)
    q = _heads(attn, attn.q_proj(normed))
    k = _heads(attn, attn.k_proj(normed))
    v = _heads(attn, attn.v_proj(normed))
    cos, sin = _cos_sin(attn.rotary, torch.tensor([position], device=x.device))
    q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
    keys[:, :, position : position + 1] = k
    values[:, :, position : position + 1] = v
    out = F.scaled_dot_product_attention(q, keys[:, :, : position + 1], values[:, :, : position + 1])
    out = out.transpose(1, 2).contiguous().view(batch, 1, attn.d_model)
    x = x + attn.out_proj(out)
    x = x + layer.ffn(layer.norm2(x))
    return x


def can_use_cache(model: Any, history_len: int, pred_len: int, max_context: int) -> bool:
    return (not model.training) and pred_len >= 1 and history_len >= 1 and history_len + pred_len <= max_context


def cached_auto_regressive_inference(
    tokenizer: Any,
    model: Any,
    x: Any,
    x_stamp: Any,
    y_stamp: Any,
    max_context: int,
    pred_len: int,
    clip: float = 5,
    T: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.99,
    sample_count: int = 5,
    verbose: bool = False,
) -> Any:
    """Drop-in for upstream ``auto_regressive_inference`` (same arguments and return value)."""
    import numpy as np
    import torch

    from model.kronos import auto_regressive_inference, sample_from_logits

    history_len = x.size(1)
    if not can_use_cache(model, history_len, pred_len, max_context):
        return auto_regressive_inference(
            tokenizer, model, x, x_stamp, y_stamp, max_context, pred_len, clip, T, top_k, top_p, sample_count, verbose
        )

    with torch.no_grad():
        x = torch.clip(x, -clip, clip)
        full_stamp = torch.cat([x_stamp, y_stamp], dim=1)
        batch = x.size(0)
        # Identical rows (one request = one series repeated per path) share the history pass.
        shared = (
            batch > 1
            and bool(torch.equal(x, x[:1].expand_as(x)))
            and bool(torch.equal(full_stamp, full_stamp[:1].expand_as(full_stamp)))
        )
        rows = 1 if shared else batch
        expand = (batch if shared else 1) * sample_count
        total = batch * sample_count
        capacity = history_len + pred_len

        tokens_pre, tokens_post = tokenizer.encode(x[:rows], half=True)
        hidden = model.embedding([tokens_pre, tokens_post]) + model.time_emb(full_stamp[:rows, :history_len])
        hidden = model.token_drop(hidden)
        key_buffers = []
        value_buffers = []
        for layer in model.transformer:
            hidden, keys, values = _layer_history(layer, hidden)
            key_buffer = keys.new_empty(total, keys.size(1), capacity, keys.size(3))
            value_buffer = values.new_empty(total, values.size(1), capacity, values.size(3))
            key_buffer[:, :, :history_len] = keys.repeat_interleave(expand, dim=0)
            value_buffer[:, :, :history_len] = values.repeat_interleave(expand, dim=0)
            key_buffers.append(key_buffer)
            value_buffers.append(value_buffer)
        history_context = model.norm(hidden)
        context = history_context.new_empty(total, capacity, history_context.size(2))
        context[:, :history_len] = history_context.repeat_interleave(expand, dim=0)
        s1_logits = model.head(context[:, history_len - 1 : history_len])[:, -1, :]

        stamps = full_stamp[:rows].repeat_interleave(expand, dim=0)
        all_pre = tokens_pre.repeat_interleave(expand, dim=0)
        all_post = tokens_post.repeat_interleave(expand, dim=0)
        generated_pre = all_pre.new_empty(total, pred_len)
        generated_post = all_post.new_empty(total, pred_len)

        for step in range(pred_len):
            position = history_len + step
            sample_pre = sample_from_logits(s1_logits, temperature=T, top_k=top_k, top_p=top_p, sample_logits=True)
            sibling = model.embedding.emb_s1(sample_pre)
            window = context[:, :position]
            attended = model.dep_layer.cross_attn(query=sibling, key=window, value=window, key_padding_mask=None)
            conditioned = model.dep_layer.norm(context[:, position - 1 : position] + attended)
            s2_logits = model.head.cond_forward(conditioned)[:, -1, :]
            sample_post = sample_from_logits(s2_logits, temperature=T, top_k=top_k, top_p=top_p, sample_logits=True)
            generated_pre[:, step] = sample_pre.squeeze(-1)
            generated_post[:, step] = sample_post.squeeze(-1)
            if step == pred_len - 1:
                break
            token = model.embedding([sample_pre, sample_post]) + model.time_emb(stamps[:, position : position + 1])
            token = model.token_drop(token)
            for layer, key_buffer, value_buffer in zip(model.transformer, key_buffers, value_buffers, strict=True):
                token = _layer_step(layer, token, key_buffer, value_buffer, position)
            context[:, position : position + 1] = model.norm(token)
            s1_logits = model.head(context[:, position : position + 1])[:, -1, :]

        full_pre = torch.cat([all_pre, generated_pre], dim=1).contiguous()
        full_post = torch.cat([all_post, generated_post], dim=1).contiguous()
        decoded = tokenizer.decode([full_pre, full_post], half=True)
        decoded = decoded.reshape(-1, sample_count, decoded.size(1), decoded.size(2))
        return np.mean(decoded.cpu().numpy(), axis=1)


def attach(predictor: Any) -> Any:
    """Make this predictor instance sample with the cached loop (upstream stays untouched)."""

    def generate(
        self: Any,
        x: Any,
        x_stamp: Any,
        y_stamp: Any,
        pred_len: int,
        T: float,
        top_k: int,
        top_p: float,
        sample_count: int,
        verbose: bool,
    ) -> Any:
        import numpy as np
        import torch

        x_tensor = torch.from_numpy(np.array(x).astype(np.float32)).to(self.device)
        x_stamp_tensor = torch.from_numpy(np.array(x_stamp).astype(np.float32)).to(self.device)
        y_stamp_tensor = torch.from_numpy(np.array(y_stamp).astype(np.float32)).to(self.device)
        preds = cached_auto_regressive_inference(
            self.tokenizer,
            self.model,
            x_tensor,
            x_stamp_tensor,
            y_stamp_tensor,
            self.max_context,
            pred_len,
            self.clip,
            T,
            top_k,
            top_p,
            sample_count,
            verbose,
        )
        return preds[:, -pred_len:, :]

    predictor.generate = types.MethodType(generate, predictor)
    return predictor
