from __future__ import annotations
import torch
import triton
import triton.language as tl
from sglang.kernels.ops.moe.inkling2_experts_sm90 import _nvfp4_values
from bv_base.swiglu_fq2 import tiles
from bv_moe import fnv as _fnv


@triton.jit
def _fake_quantize_sorted(X, XS, Amax, Src2dst, Offsets, NUM_LOCAL, XSTRIDE, K: tl.constexpr, TOP_K: tl.constexpr,
                          BLOCK_A: tl.constexpr, BLOCK_B: tl.constexpr, Zero=None, ZERO: tl.constexpr = False):
    token = tl.program_id(0).to(tl.int64)
    if ZERO:  # r4s4: this token's TOP_K entries of the w13 GEMM's row-amax buffer
        tl.store(Zero + token * TOP_K + tl.arange(0, TOP_K), tl.zeros((TOP_K,), tl.float32))
    cols_a = tl.arange(0, BLOCK_A)
    cols_b = BLOCK_A + tl.arange(0, BLOCK_B)
    mask_a = cols_a < K
    mask_b = cols_b < K
    x_a = tl.load(X + token * XSTRIDE + cols_a, mask_a, other=0).to(tl.float32)
    x_b = tl.load(X + token * XSTRIDE + cols_b, mask_b, other=0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x_a), 0), tl.max(tl.abs(x_b), 0))
    tl.store(Amax + token, amax)
    y_a = tl.reshape(_nvfp4_values(tl.reshape(x_a, (BLOCK_A // 16, 16)), amax), (BLOCK_A,)).to(tl.bfloat16)
    y_b = tl.reshape(_nvfp4_values(tl.reshape(x_b, (BLOCK_B // 16, 16)), amax), (BLOCK_B,)).to(tl.bfloat16)
    first = tl.load(Offsets).to(tl.int64)
    last = tl.load(Offsets + NUM_LOCAL).to(tl.int64)
    for k in tl.static_range(TOP_K):
        pos = tl.load(Src2dst + token * TOP_K + k).to(tl.int64)
        if (pos >= first) & (pos < last):
            out = XS + (pos - first) * K
            tl.store(out + cols_a, y_a, mask_a)
            tl.store(out + cols_b, y_b, mask_b)


def fake_quantize_sorted(x: torch.Tensor, plan, src2dst: torch.Tensor, num_warps: int = 4):
    tokens, width = x.shape
    assert x.stride(1) == 1 and src2dst.numel() % max(tokens, 1) == 0
    fw = _fnv.warps("fq_sorted", x, top_k=src2dst.numel() // max(tokens, 1), index=(src2dst, plan.offsets))
    if fw is not None:
        return _fnv.fake_quantize_sorted(x, plan, src2dst, num_warps=fw)
    top_k = src2dst.numel() // tokens if tokens else 1
    xs = torch.empty((src2dst.numel(), width), dtype=torch.bfloat16, device=x.device)
    amax = torch.empty(tokens, dtype=torch.float32, device=x.device)
    if tokens:
        _fake_quantize_sorted[(tokens,)](x, xs, amax, src2dst, plan.offsets, plan.offsets.numel() - 1, x.stride(0),
                                         width, top_k, *tiles(width), num_warps=num_warps, enable_fp_fusion=False)
    return xs, amax


def fake_quantize_sorted_z(x: torch.Tensor, plan, src2dst: torch.Tensor, num_warps: int = 4):
    """r4s4: fake_quantize_sorted, and when the Triton launch serves it also a zeroed float buffer of src2dst's size
    (the w13 GEMM's row amax); None when the FNV kernel serves (that buffer is then made by msn as before)."""
    tokens, width = x.shape
    assert x.stride(1) == 1 and src2dst.numel() % max(tokens, 1) == 0
    fw = _fnv.warps("fq_sorted", x, top_k=src2dst.numel() // max(tokens, 1), index=(src2dst, plan.offsets))
    if fw is not None or not tokens:
        xs, amax = fake_quantize_sorted(x, plan, src2dst, num_warps)
        return xs, amax, None
    top_k = src2dst.numel() // tokens
    xs = torch.empty((src2dst.numel(), width), dtype=torch.bfloat16, device=x.device)
    amax = torch.empty(tokens, dtype=torch.float32, device=x.device)
    zero = torch.empty(src2dst.numel(), dtype=torch.float32, device=x.device)
    _fake_quantize_sorted[(tokens,)](x, xs, amax, src2dst, plan.offsets, plan.offsets.numel() - 1, x.stride(0),
                                     width, top_k, *tiles(width), zero, True, num_warps=num_warps, enable_fp_fusion=False)
    return xs, amax, zero
