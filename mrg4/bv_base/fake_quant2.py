from __future__ import annotations
import torch
import triton
import triton.language as tl
from sglang.kernels.ops.moe.inkling2_experts_sm90 import _nvfp4_values
from bv_base.swiglu_fq2 import tiles
from bv_moe import fnv as _fnv


@triton.jit
def _fake_quantize_rows2(X, Y, Amax, XS, K: tl.constexpr, BLOCK_A: tl.constexpr, BLOCK_B: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols_a = tl.arange(0, BLOCK_A)
    cols_b = BLOCK_A + tl.arange(0, BLOCK_B)
    mask_a = cols_a < K
    mask_b = cols_b < K
    x_a = tl.load(X + row * XS + cols_a, mask_a, other=0).to(tl.float32)
    x_b = tl.load(X + row * XS + cols_b, mask_b, other=0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x_a), 0), tl.max(tl.abs(x_b), 0))
    tl.store(Amax + row, amax)
    y_a = tl.reshape(_nvfp4_values(tl.reshape(x_a, (BLOCK_A // 16, 16)), amax), (BLOCK_A,))
    y_b = tl.reshape(_nvfp4_values(tl.reshape(x_b, (BLOCK_B // 16, 16)), amax), (BLOCK_B,))
    tl.store(Y + row * K + cols_a, y_a.to(Y.dtype.element_ty), mask_a)
    tl.store(Y + row * K + cols_b, y_b.to(Y.dtype.element_ty), mask_b)


def fake_quantize(x: torch.Tensor, num_warps: int = 8):
    rows, width = x.shape
    assert x.stride(1) == 1
    fw = _fnv.warps("fq_k", x)
    if fw is not None:
        return _fnv.fake_quantize(x, num_warps=fw)
    y = torch.empty((rows, width), dtype=torch.bfloat16, device=x.device)
    amax = torch.empty(rows, dtype=torch.float32, device=x.device)
    if rows:
        _fake_quantize_rows2[(rows,)](x, y, amax, x.stride(0), width, *tiles(width), num_warps=num_warps,
                                      enable_fp_fusion=False)
    return y, amax
