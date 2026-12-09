from __future__ import annotations
import contextlib
import inspect
import torch
import triton
from sglang.kernels.ops.attention import inkling2_attn
from sglang.kernels.ops.attention.inkling2_decode_attention_sm90 import MAX_SPLITS, _decode_partials
from bv_core import ws1 as _ws1
from bv_core import lcf as _lcf
from bv_core import wv as _wv

_STOCK_PARTIALS = inkling2_attn.rel_bias_partials
_STOCK_PARAMS = ("q", "k_cache", "v_cache", "page_table", "seqused_k", "rel_bias", "softmax_scale", "out",
                 "window_size_left", "verify")
BLOCK_N, WARPS, STAGES = 128, 4, 3
STOCK_BLOCK = 32


def _require(ok: bool, why: str) -> None:
    if not ok:
        raise RuntimeError(f"bundle window attention: {why}")


def stock_splits(batch: int, heads_k: int, span: int, sms: int) -> int:
    return min(triton.cdiv(span, STOCK_BLOCK), max(1, min(2 * sms // max(1, batch * heads_k), MAX_SPLITS)))


def prepare(module) -> None:
    _require(torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0),
             f"measured on SM90 (H200) only, this device is {torch.cuda.get_device_capability() if torch.cuda.is_available() else 'absent'}")
    _require(module.is_local, f"a global-attention block (layer {module.layer_id}) is not a sliding-window block")
    _require(module.head_dim == 128 and module.fused_decode_prologue,
             f"head_dim {module.head_dim}, fused decode prologue {module.fused_decode_prologue}: not stock's compact path")
    _require(tuple(inspect.signature(_STOCK_PARTIALS).parameters) == _STOCK_PARAMS,
             f"rel_bias_partials takes {tuple(inspect.signature(_STOCK_PARTIALS).parameters)}")


def _capturing():
    return torch.cuda.is_current_stream_capturing()


def _serving(batch, qlen, combine):
    def of(x, scale, window, gate, sinks):
        q, k = x[0], x[1]
        ws = _ws1.pick(batch, k.shape[2], q.shape[1], qlen, window) or (BLOCK_N, stock_splits(batch, k.shape[2], window + qlen, torch.cuda.get_device_properties(q.device).multi_processor_count), STAGES)
        return combine(*_ws1.launch(*x, scale, window, *ws), gate=gate, sinks=sinks)
    return of


def window_partials(q, k_cache, v_cache, page_table, seqused_k, rel_bias, softmax_scale, window: int):
    tokens, heads_q, head_dim = q.shape
    batch = seqused_k.shape[0]
    qlen = tokens // max(batch, 1)
    _require(qlen * batch == tokens, f"{tokens} query rows for {batch} sequences")
    with _lcf.active(None):
        _ws1.prepare_from_call(q, k_cache, rel_bias, page_table, window, qlen, softmax_scale)
    ws = _ws1.pick(batch, k_cache.shape[2], heads_q, qlen, window)
    ctx = _lcf.current()
    if ctx is not None:
        fused = _wv.fused(ctx, q, k_cache, v_cache, page_table, seqused_k, rel_bias, softmax_scale, window,
                          stock_splits(batch, k_cache.shape[2], window + qlen, torch.cuda.get_device_properties(q.device).multi_processor_count),
                          _serving(batch, qlen, ctx.stock_combine), lambda x, s, w: _STOCK_PARTIALS(*x, s, None, window_size_left=w, verify=True), _capturing)
        if fused is not None:
            return fused
    if ctx is not None:
        fused = _lcf.fused(ctx, q, k_cache, v_cache, page_table, seqused_k, rel_bias, softmax_scale, window,
                           ws if ws is not None else (BLOCK_N, stock_splits(
                               batch, k_cache.shape[2], window + qlen,
                               torch.cuda.get_device_properties(q.device).multi_processor_count), STAGES))
        if fused is not None:
            return fused
    if ws is not None:
        return _ws1.launch(q, k_cache, v_cache, page_table, seqused_k, rel_bias, softmax_scale, window, *ws)
    _, page_size, heads_k, _ = k_cache.shape
    group = heads_q // heads_k
    splits = stock_splits(batch, heads_k, window + qlen, torch.cuda.get_device_properties(q.device).multi_processor_count)
    o = torch.empty((splits, tokens, 1, heads_q, head_dim), dtype=torch.float32, device=q.device)
    m = torch.empty((splits, tokens, 1, heads_q), dtype=torch.float32, device=q.device)
    l = torch.empty_like(m)
    _decode_partials[(batch * heads_k, splits)](
        q, k_cache, v_cache, page_table, seqused_k, rel_bias, o, m, l, softmax_scale, batch,
        q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), page_table.stride(0),
        rel_bias.stride(0), rel_bias.stride(1), heads_k, qlen, group, max(16, triton.next_power_of_2(qlen * group)),
        head_dim, page_size, rel_bias.shape[-1], window, BLOCK_N, num_warps=WARPS, num_stages=STAGES, launch_pdl=True)
    return o, m, l


def _partials(q, k_cache, v_cache, page_table, seqused_k, rel_bias, softmax_scale, out, *, window_size_left, verify):
    _require(window_size_left is not None, "a call without a window reached a sliding-window block's route")
    if not verify:
        return _STOCK_PARTIALS(q, k_cache, v_cache, page_table, seqused_k, rel_bias, softmax_scale, out,
                               window_size_left=window_size_left, verify=verify)
    return window_partials(q, k_cache, v_cache, page_table, seqused_k, rel_bias, softmax_scale, window_size_left)


@contextlib.contextmanager
def routed():
    _require(inkling2_attn.rel_bias_partials is _STOCK_PARTIALS, "rel_bias_partials is not stock's at entry")
    inkling2_attn.rel_bias_partials = _partials
    try:
        yield
    finally:
        inkling2_attn.rel_bias_partials = _STOCK_PARTIALS
