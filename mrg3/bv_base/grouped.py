from __future__ import annotations
import torch
import triton
import triton.language as tl


@triton.jit
def _scaled(h, s2):
    return tl.inline_asm_elementwise(
        "{ .reg .b32 p; .reg .b16 lo, hi; .reg .f32 f0, f1; "
        "mul.rn.f16x2 p, $1, $2; mov.b32 {lo, hi}, p; cvt.f32.f16 f0, lo; cvt.f32.f16 f1, hi; "
        "mul.rn.f32 f0, f0, 0f43000000; mul.rn.f32 f1, f1, 0f43000000; cvt.rn.bf16x2.f32 $0, f1, f0; }",
        "=r,r,r", [h, s2], dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def _pairs(x):
    return ((x & 0x00080008) << 12) | ((x & 0x00070007) << 9)


@triton.jit
def _unpack(Words, Scales, Out, N: tl.constexpr, K: tl.constexpr, R: tl.constexpr):
    e = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    r0 = tl.program_id(2) * R
    rows = r0 + tl.arange(0, R)
    cols = tile * 128 + tl.arange(0, 128)
    words = tl.load(Words + e * (K // 16) * (2 * N) + rows[:, None] * (2 * N) + cols[None, :])
    h = tl.join(tl.join(_pairs(words), _pairs(words >> 4)), tl.join(_pairs(words >> 8), _pairs(words >> 12)))
    h = tl.permute(tl.reshape(h, (R, 8, 4, 4, 2, 2)), (3, 5, 1, 0, 4, 2))
    h = tl.reshape(h, (64, R * 8))
    nl = tl.arange(0, 64)
    q = 8 * (nl % 8) + nl // 8
    r4 = q % 4
    p = tile * 64 + 4 * (q // 4) + tl.where(r4 == 1, 2, tl.where(r4 == 2, 1, r4))
    s = (tl.load(Scales + e * (K // 16) * N + rows[None, :] * N + p[:, None]).to(tl.int32) << 7) & 0xFFFF
    s2 = tl.reshape(tl.broadcast_to((s | (s << 16))[:, :, None], (64, R, 8)), (64, R * 8))
    n = (tile * 64 + nl).to(tl.int64)
    kp = r0 * 8 + tl.arange(0, R * 8)
    tl.store(Out + e * N * (K // 2) + n[:, None] * (K // 2) + kp[None, :], _scaled(h, s2))


@triton.jit
def _unpack_live(Words, Scales, Offsets, Out, N: tl.constexpr, K: tl.constexpr, R: tl.constexpr):
    e = tl.program_id(0).to(tl.int64)
    if tl.load(Offsets + e) == tl.load(Offsets + e + 1):
        return
    tile = tl.program_id(1)
    r0 = tl.program_id(2) * R
    rows = r0 + tl.arange(0, R)
    cols = tile * 128 + tl.arange(0, 128)
    words = tl.load(Words + e * (K // 16) * (2 * N) + rows[:, None] * (2 * N) + cols[None, :])
    h = tl.join(tl.join(_pairs(words), _pairs(words >> 4)), tl.join(_pairs(words >> 8), _pairs(words >> 12)))
    h = tl.permute(tl.reshape(h, (R, 8, 4, 4, 2, 2)), (3, 5, 1, 0, 4, 2))
    h = tl.reshape(h, (64, R * 8))
    nl = tl.arange(0, 64)
    q = 8 * (nl % 8) + nl // 8
    r4 = q % 4
    p = tile * 64 + 4 * (q // 4) + tl.where(r4 == 1, 2, tl.where(r4 == 2, 1, r4))
    s = (tl.load(Scales + e * (K // 16) * N + rows[None, :] * N + p[:, None]).to(tl.int32) << 7) & 0xFFFF
    s2 = tl.reshape(tl.broadcast_to((s | (s << 16))[:, :, None], (64, R, 8)), (64, R * 8))
    n = (tile * 64 + nl).to(tl.int64)
    kp = r0 * 8 + tl.arange(0, R * 8)
    tl.store(Out + e * N * (K // 2) + n[:, None] * (K // 2) + kp[None, :], _scaled(h, s2))


@triton.jit
def _gather(X, Dst2src, Offsets, Out, top_k, num_local, K: tl.constexpr, BLOCK_K: tl.constexpr):
    i = tl.program_id(0)
    lo = tl.load(Offsets)
    hi = tl.load(Offsets + num_local)
    live = lo + i < hi
    src = tl.load(Dst2src + lo + i, mask=live, other=0).to(tl.int64) // top_k
    for kb in range(0, K, BLOCK_K):
        offs = kb + tl.arange(0, BLOCK_K)
        v = tl.load(X + src * K + offs, mask=live & (offs < K))
        tl.store(Out + i.to(tl.int64) * K + offs, v, mask=live & (offs < K))


@triton.jit
def _scatter(Res, Dst2src, Offsets, Out, num_local, N: tl.constexpr, BLOCK_N: tl.constexpr):
    i = tl.program_id(0)
    lo = tl.load(Offsets)
    hi = tl.load(Offsets + num_local)
    live = lo + i < hi
    dst = tl.load(Dst2src + lo + i, mask=live, other=0).to(tl.int64)
    for nb in range(0, N, BLOCK_N):
        offs = nb + tl.arange(0, BLOCK_N)
        v = tl.load(Res + i.to(tl.int64) * N + offs, mask=live & (offs < N))
        tl.store(Out + dst * N + offs, v, mask=live & (offs < N))


UNPACK_ROWS = 8


def unpack(words: torch.Tensor, scales: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    experts, n, k = out.shape
    if n % 64 or k % (16 * UNPACK_ROWS):
        raise ValueError(f"unpack needs N % 64 == 0 and K % {16 * UNPACK_ROWS} == 0, got N={n}, K={k}")
    _unpack[(experts, n // 64, k // (16 * UNPACK_ROWS))](words, scales.view(torch.uint8), out.view(torch.int32), n, k,
                                                          UNPACK_ROWS,
                                                          num_warps=4)
    return out


class Plan:
    def __init__(self, counts, offsets, dst2src):
        self.counts, self.offsets, self.dst2src = counts, offsets, dst2src


def gemm(xq: torch.Tensor, marlin, out_size: int, plan: Plan, top_k: int, scratch: torch.Tensor,
         out: torch.Tensor | None = None) -> torch.Tensor:
    words, scales, _ = marlin
    experts = words.shape[0]
    rows, width = xq.shape
    total = rows * top_k
    from bv_core import ovl
    ovl.guard(scratch)
    if getattr(plan, "ext", None) is not None:
        from bv_moe import cut as _cut
        experts = plan.ext.n
        weights = _cut.weights(marlin, out_size, width, plan, scratch, _cut._unpack_into)
    else:
        weights = unpack(words, scales, scratch[: experts * out_size * width].view(experts, out_size, width))
    xs = torch.empty((total, width), dtype=torch.bfloat16, device=xq.device)
    _gather[(total,)](xq, plan.dst2src, plan.offsets, xs, top_k, experts, width, 512, num_warps=4)
    offs = (plan.offsets[1:] - plan.offsets[:1]).to(torch.int32)
    res = torch._grouped_mm(xs, weights.transpose(-2, -1), offs=offs, out_dtype=torch.bfloat16)
    if out is None:
        out = torch.empty((total, out_size), dtype=torch.bfloat16, device=xq.device)
    _scatter[(total,)](res, plan.dst2src, plan.offsets, out, experts, out_size, 512, num_warps=4)
    return out
