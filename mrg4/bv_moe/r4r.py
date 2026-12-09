"""R4R-1: the NVFP4 expert GEMMs of small prefill / extend calls through the record's own MDG2 GEMV.

A returning turn of 16 .. 88 new tokens (block-8 routing: tokens / 64 local experts <= 1.375, bv_base/block_route.py)
runs plain EXTEND, which never takes the decode / verify MoE path (k2nodes.forward_moe); bv_base/moe_route._gemm then
hands both expert GEMMs to stock Marlin, because MDG3 starts at 96 tokens and MSN at 192 / 320. The same GEMMs of a
verify step (same shapes, same block-8 Marlin routing tuple) already run the record's MDG2 GEMV (bv_moe/mdg2.py),
checked at boot against Marlin (mdg2.check: <= 2e-3 of the values differ, row rel err <= 3e-3, repeats bit-identical)
and timed against Marlin at 16 / 40 / 64 / 88 tokens (mdg2.prepare: served near a token count only where it wins).

R4R-1 serves a moe_route._gemm call with MDG2 only when every condition of that verdict holds: MDG2's boot verdict is
ON (both ranks agreed), the nearest timed token count won, NVFP4 words / scales / global scales laid out exactly as
mdg2.layout reads them, block-8 routing, 16 .. 95 tokens, BF16 contiguous input. Nothing is built or checked here:
the kernels are MDG2's (built and checked in layer 0's prepare); before that verdict exists every call stays stock.
Decisions depend only on shapes, so a graph and an eager call of the same rows take the same path.
"""
from __future__ import annotations

import torch

from bv_core import levlog
from bv_moe import mdg2

R4R1_ON = True
TOP_K = 8
_NAMES = {2304: "w13", 1152: "w2"}


class _S:
    served = 0
    w2 = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_r4r] {msg}", flush=True)


class _Experts:
    """The one attribute mdg2.launch reads from an experts module."""
    __slots__ = ("_marlin",)

    def __init__(self, name, weights):
        self._marlin = {name: weights}


def _layout(name, weights):
    words, scales, gscale = weights
    n, k = mdg2._SHAPE[name]
    if gscale is None or words.dim() != 3:
        return False
    e = words.shape[0]
    return bool(tuple(words.shape) == (e, k // 16, 2 * n) and words.dtype == torch.int32 and words.is_contiguous()
                and words.data_ptr() % 16 == 0 and tuple(scales.shape) == (e, k // 16, n)
                and scales.dtype == torch.float8_e4m3fn and scales.is_contiguous() and scales.data_ptr() % 16 == 0
                and gscale.dtype == torch.bfloat16 and gscale.numel() == e and gscale.is_contiguous())


def tokens_of(xq, top_k):
    """(name, tokens) of a Marlin GEMM call, or None: w13 = (tokens, 2304) x top-8, w2 = (8 tokens, 1152) x 1."""
    if xq is None or xq.dim() != 2:
        return None
    name = _NAMES.get(int(xq.shape[1]))
    if name == "w13" and top_k == TOP_K:
        return name, int(xq.shape[0])
    if name == "w2" and top_k == 1 and xq.shape[0] % TOP_K == 0:
        return name, int(xq.shape[0]) // TOP_K
    return None


def serves(xq, weights, out_size, routing, top_k):
    if not R4R1_ON or mdg2._S.ok is not True or not isinstance(mdg2._S.mod, dict):
        return None
    if not isinstance(weights, (tuple, list)) or len(weights) != 3 or weights[2] is None:
        return None
    if not isinstance(routing, (tuple, list)) or len(routing) != 4 or routing[3] != mdg2.BLOCK:
        return None
    got = tokens_of(xq, top_k)
    if got is None:
        return None
    name, tokens = got
    if name not in mdg2._S.mod or out_size != mdg2._SHAPE[name][0]:
        return None
    if not (mdg2.MIN_TOKENS <= tokens <= mdg2.MAX_TOKENS and mdg2.takes(tokens)):
        return None
    if xq.dtype != torch.bfloat16 or not xq.is_contiguous() or xq.data_ptr() % 16 or not _layout(name, weights):
        return None
    if levlog.arm("MDG2") is False:
        return None
    return name


def gemm(xq, weights, out_size, routing, top_k):
    """MDG2's output for the call, or None (the caller keeps its own path)."""
    name = serves(xq, weights, out_size, routing, top_k)
    if name is None:
        return None
    out = mdg2.launch(_Experts(name, weights), name, xq, routing, top_k)
    if name == "w13":
        _S.served += 1
        if _S.served == 1:
            say(f"R4R1 ON: extend expert GEMMs of {xq.shape[0]} tokens through MDG2 (serves near {mdg2._S.wins})")
    else:
        _S.w2 += 1
    return out
