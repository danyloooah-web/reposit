from __future__ import annotations
import torch
import triton
import triton.language as tl
from sglang.kernels.ops.gemm.inkling2_marlin_sm90 import _row_scale, _scaled_swiglu
from sglang.kernels.ops.moe.inkling2_experts_sm90 import _nvfp4_values
from bv_moe import fnv as _fnv
from bv_core import levlog as _levlog


@triton.jit
def _two_tile_row(X, Y, YAmax, x_row, y_row, amax_row, scale, gamma, N: tl.constexpr, BLOCK_A: tl.constexpr,
                  BLOCK_B: tl.constexpr, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr):
    cols_a = tl.arange(0, BLOCK_A)
    cols_b = BLOCK_A + tl.arange(0, BLOCK_B)
    mask_a = cols_a < N
    mask_b = cols_b < N
    y_a = _scaled_swiglu(X, x_row, cols_a, mask_a, scale, gamma, N, GATE_CAP, UP_CAP)
    y_b = _scaled_swiglu(X, x_row, cols_b, mask_b, scale, gamma, N, GATE_CAP, UP_CAP)
    amax = tl.maximum(tl.max(tl.abs(y_a), 0), tl.max(tl.abs(y_b), 0))
    tl.store(YAmax + amax_row, amax)
    q_a = tl.reshape(_nvfp4_values(tl.reshape(y_a, (BLOCK_A // 16, 16)), amax), (BLOCK_A,))
    q_b = tl.reshape(_nvfp4_values(tl.reshape(y_b, (BLOCK_B // 16, 16)), amax), (BLOCK_B,))
    tl.store(Y + y_row * N + cols_a, q_a.to(tl.bfloat16), mask_a)
    tl.store(Y + y_row * N + cols_b, q_b.to(tl.bfloat16), mask_b)


@triton.jit
def _swiglu_fq_source(X, Ids, Gammas, XAmax, WAmax, WDenominator, Y, YAmax, start, num_local, TOP_K: tl.constexpr,
                      N: tl.constexpr, BLOCK_A: tl.constexpr, BLOCK_B: tl.constexpr, GATE_CAP: tl.constexpr,
                      UP_CAP: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    expert = tl.load(Ids + row) - start
    if (expert < 0) | (expert >= num_local):
        return
    scale = _row_scale(XAmax, WAmax, WDenominator, expert, row // TOP_K)
    gamma = tl.load(Gammas + row)
    _two_tile_row(X, Y, YAmax, row, row, row, scale, gamma, N, BLOCK_A, BLOCK_B, GATE_CAP, UP_CAP)


@triton.jit
def _swiglu_fq_sorted(X, Dst2src, Offsets, Ids, Gammas, XAmax, WAmax, WDenominator, Y, YAmax, start, num_local,
                      TOP_K: tl.constexpr, N: tl.constexpr, BLOCK_A: tl.constexpr, BLOCK_B: tl.constexpr,
                      GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)
    lo = tl.load(Offsets)
    hi = tl.load(Offsets + num_local)
    if lo + i >= hi:
        return
    src = tl.load(Dst2src + lo + i).to(tl.int64)
    expert = tl.load(Ids + src) - start
    scale = _row_scale(XAmax, WAmax, WDenominator, expert, src // TOP_K)
    gamma = tl.load(Gammas + src)
    _two_tile_row(X, Y, YAmax, i, i, src, scale, gamma, N, BLOCK_A, BLOCK_B, GATE_CAP, UP_CAP)


def tiles(width: int) -> tuple[int, int]:
    block_a = 1 << (width.bit_length() - 1)
    rest = width - block_a
    block_b = triton.next_power_of_2(rest) if rest else 16
    if block_a % 16 or (rest and (rest != block_b or block_b % 16)):
        raise ValueError(f"one-pass SwiGLU needs a width of two exact power-of-two tiles, got {width}")
    return block_a, block_b


def swiglu_fake_quantize(acc, ids, gammas, scales, start, num_local, top_k, caps, num_warps=4):
    fw = _fnv.warps("swq_k", acc, top_k=top_k, gammas=gammas, ids=ids, caps=caps)
    if fw is not None:
        return _fnv.swiglu_fake_quantize(acc, ids, gammas, scales, start, num_local, top_k, caps, num_warps=fw)
    rows, width = acc.shape[0], acc.shape[1] // 2
    y = torch.empty((rows, width), dtype=torch.bfloat16, device=acc.device)
    amax = torch.empty(rows, dtype=torch.float32, device=acc.device)
    if rows:
        x_amax, w_amax, w_denominator = scales
        _swiglu_fq_source[(rows,)](acc, ids, gammas, x_amax, w_amax, w_denominator, y, amax, start, num_local, top_k,
                                   width, *tiles(width), *caps, num_warps=num_warps, enable_fp_fusion=False)
    return y, amax


def swiglu_sorted(acc, plan, ids, gammas, scales, start, num_local, top_k, caps, num_warps=4):
    fw = _fnv.warps("swq_sorted", acc, top_k=top_k, gammas=gammas, ids=ids, caps=caps,
                    index=(plan.dst2src, plan.offsets))
    if fw == 0:
        on = _levlog.arm("SWQ3") is not False
        _levlog.count("SWQ3", on)
        fw = 0 if on else _fnv._S.column.get(("swq_sorted", 0), 1)
    if fw is not None:
        return _fnv.swiglu_sorted(acc, plan, ids, gammas, scales, start, num_local, top_k, caps, num_warps=fw)
    total, width = acc.shape[0], acc.shape[1] // 2
    y = torch.empty((total, width), dtype=torch.bfloat16, device=acc.device)
    amax = torch.empty(total, dtype=torch.float32, device=acc.device)
    x_amax, w_amax, w_denominator = scales
    _swiglu_fq_sorted[(total,)](acc, plan.dst2src, plan.offsets, ids, gammas, x_amax, w_amax, w_denominator, y, amax,
                                start, num_local, top_k, width, *tiles(width), *caps, num_warps=num_warps,
                                enable_fp_fusion=False)
    return y, amax
