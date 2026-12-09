from __future__ import annotations
import contextlib
import inspect
import torch
import triton
from sglang.kernels.ops.attention import inkling2_attn
from sglang.kernels.ops.attention.inkling2_decode_attention_sm90 import _decode_partials

_STOCK_PARTIALS = inkling2_attn.rel_bias_partials
_STOCK_PARAMS = ("q", "k_cache", "v_cache", "page_table", "seqused_k", "rel_bias", "softmax_scale", "out",
                 "window_size_left", "verify")
BLOCK_N, WARPS, STAGES = 128, 4, 3
TARGET_CTAS, MAX_SPLITS = 1536, 64


def _require(ok: bool, why: str) -> None:
    if not ok:
        raise RuntimeError(f"bundle verify attention: {why}")


def splits_for(batch: int, heads_k: int) -> int:
    return min(MAX_SPLITS, triton.next_power_of_2(triton.cdiv(TARGET_CTAS, max(1, batch * heads_k))))


def prepare(module) -> None:
    _require(torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0),
             f"measured on SM90 (H200) only, this device is {torch.cuda.get_device_capability() if torch.cuda.is_available() else 'absent'}")
    _require(not module.is_local, f"a sliding-window block (layer {module.layer_id}) is not a global-attention block")
    _require(module.head_dim == 128 and module.fused_decode_prologue,
             f"head_dim {module.head_dim}, fused decode prologue {module.fused_decode_prologue}: not stock's compact path")
    _require(tuple(inspect.signature(_STOCK_PARTIALS).parameters) == _STOCK_PARAMS,
             f"rel_bias_partials takes {tuple(inspect.signature(_STOCK_PARTIALS).parameters)}")


def verify_partials(q, k_cache, v_cache, page_table, seqused_k, rel_bias, softmax_scale):
    tokens, heads_q, head_dim = q.shape
    batch = seqused_k.shape[0]
    qlen = tokens // max(batch, 1)
    _require(qlen * batch == tokens, f"{tokens} query rows for {batch} sequences")
    _, page_size, heads_k, _ = k_cache.shape
    group = heads_q // heads_k
    splits = splits_for(batch, heads_k)
    o = torch.empty((splits, tokens, 1, heads_q, head_dim), dtype=torch.float32, device=q.device)
    m = torch.empty((splits, tokens, 1, heads_q), dtype=torch.float32, device=q.device)
    l = torch.empty_like(m)
    _decode_partials[(batch * heads_k, splits)](
        q, k_cache, v_cache, page_table, seqused_k, rel_bias, o, m, l, softmax_scale, batch,
        q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), page_table.stride(0),
        rel_bias.stride(0), rel_bias.stride(1), heads_k, qlen, group, max(16, triton.next_power_of_2(qlen * group)),
        head_dim, page_size, rel_bias.shape[-1], -1, BLOCK_N, num_warps=WARPS, num_stages=STAGES, launch_pdl=True)
    return o, m, l


def _partials(q, k_cache, v_cache, page_table, seqused_k, rel_bias, softmax_scale, out, *, window_size_left, verify):
    _require(window_size_left is None, f"a windowed call (window {window_size_left}) reached a global block's route")
    if not verify:
        return _STOCK_PARTIALS(q, k_cache, v_cache, page_table, seqused_k, rel_bias, softmax_scale, out,
                               window_size_left=window_size_left, verify=verify)
    return verify_partials(q, k_cache, v_cache, page_table, seqused_k, rel_bias, softmax_scale)


@contextlib.contextmanager
def routed():
    _require(inkling2_attn.rel_bias_partials is _STOCK_PARTIALS, "rel_bias_partials is not stock's at entry")
    inkling2_attn.rel_bias_partials = _partials
    try:
        yield
    finally:
        inkling2_attn.rel_bias_partials = _STOCK_PARTIALS
