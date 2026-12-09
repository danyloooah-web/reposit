from __future__ import annotations
import torch
import triton
import triton.language as tl
from bv_core import ovl
from bv_base import grouped


@triton.jit
def _unpack8(Words, Scales, Out, N: tl.constexpr, K: tl.constexpr, R: tl.constexpr):
    e = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    r0 = tl.program_id(2) * R
    rows = r0 + tl.arange(0, R)
    cols = tile * 256 + tl.arange(0, 256)
    words = tl.load(Words + e * (K // 16) * (4 * N) + rows[:, None] * (4 * N) + cols[None, :])
    j = tl.arange(0, 4)
    b = (words[:, :, None] >> (8 * j)[None, None, :]) & 0xFF
    bits = ((b & 0x80) << 8) | ((b & 0x7F) << 4)
    val = bits.to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    val = tl.reshape(val, (R, 8, 4, 8, 2, 2))
    val = tl.permute(val, (3, 1, 0, 5, 2, 4))
    val = tl.reshape(val, (64, R * 16))
    nl = tl.arange(0, 64)
    col = tile * 64 + 8 * (nl % 8) + nl // 8
    k = r0 * 16 + tl.arange(0, R * 16)
    groups = k // 32
    scale = tl.load(Scales + e * (K // 32) * N + groups[None, :] * N + col[:, None]).to(tl.float32)
    n = tile * 64 + nl
    tl.store(Out + e * N * K + n[:, None].to(tl.int64) * K + k[None, :], (val * scale).to(tl.bfloat16))


ROWS = 4


def unpack8(words: torch.Tensor, scales: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    experts, n, k = out.shape
    if n % 64 or k % (16 * ROWS):
        raise ValueError(f"unpack8 needs N % 64 == 0 and K % {16 * ROWS} == 0, got N={n}, K={k}")
    _unpack8[(experts, n // 64, k // (16 * ROWS))](words, scales, out, n, k, ROWS, num_warps=4)
    return out


def weights8(words, scales, experts, out_size, width, scratch):
    weights = ovl.unpacked(words, None, experts, out_size, width, scratch)
    if weights is None:
        weights = unpack8(words, scales, scratch[: experts * out_size * width].view(experts, out_size, width))
    return weights


def gemm(xq, marlin, out_size, plan, top_k, scratch, out=None):
    words, scales, _ = marlin
    experts = words.shape[0]
    rows, width = xq.shape
    total = rows * top_k
    weights = weights8(words, scales, experts, out_size, width, scratch)
    xs = torch.empty((total, width), dtype=torch.bfloat16, device=xq.device)
    grouped._gather[(total,)](xq, plan.dst2src, plan.offsets, xs, top_k, experts, width, 512, num_warps=4)
    offs = (plan.offsets[1:] - plan.offsets[:1]).to(torch.int32)
    res = torch._grouped_mm(xs, weights.transpose(-2, -1), offs=offs, out_dtype=torch.bfloat16)
    if out is None:
        out = torch.empty((total, out_size), dtype=torch.bfloat16, device=xq.device)
    grouped._scatter[(total,)](res, plan.dst2src, plan.offsets, out, experts, out_size, 512, num_warps=4)
    return out
