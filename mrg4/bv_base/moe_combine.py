from __future__ import annotations
import torch
import triton
import triton.language as tl
from sglang.kernels.ops.gemm.inkling2_marlin_sm90 import _row_scale


@triton.jit
def _inverse(Dst2src, Src2dst, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = i < n
    tl.store(Src2dst + tl.load(Dst2src + i, mask=live, other=0), i, mask=live)


@triton.jit
def _sorted_partial(Res, Src2dst, Offsets, Ids, XAmax, WAmax, WDenominator, Y, start, num_local,
                    TOP_K: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    first = tl.load(Offsets).to(tl.int64)
    last = tl.load(Offsets + num_local).to(tl.int64)
    total = tl.zeros((BLOCK,), tl.float32)
    for k in tl.static_range(TOP_K):
        row = token * TOP_K + k
        expert = tl.load(Ids + row) - start
        if (expert >= 0) & (expert < num_local):
            pos = tl.load(Src2dst + row).to(tl.int64)
            if (pos >= first) & (pos < last):  # r4w4h: a -1 / foreign entry never reads Res
                x = tl.load(Res + (pos - first) * N + cols, mask, other=0)
                if XAmax is not None:
                    scale = _row_scale(XAmax, WAmax, WDenominator, expert, row)
                    x = (x * scale).to(tl.bfloat16)
                total += x.to(tl.float32)
    tl.store(Y + token * N + cols, total, mask)


def inverse(dst2src: torch.Tensor) -> torch.Tensor:
    n = dst2src.numel()
    src2dst = torch.empty_like(dst2src)
    if n:
        _inverse[(triton.cdiv(n, 1024),)](dst2src, src2dst, n, 1024)
    return src2dst


def sorted_partial(res, plan, ids, scales, start, num_local, top_k, out, src2dst=None):
    tokens = ids.numel() // top_k
    if out.numel():
        if src2dst is None:
            src2dst = inverse(plan.dst2src)
        _sorted_partial[(tokens, triton.cdiv(out.shape[1], 1024))](
            res, src2dst, plan.offsets, ids, *scales, out, start, num_local, top_k, out.shape[1], 1024,
            enable_fp_fusion=False)
    return out
