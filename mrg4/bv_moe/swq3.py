import math
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

WARP = tl.constexpr(32)
TILE = tl.constexpr(512)


@triton.jit
def _tanh(x):
    return tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _rcp(x):
    return libdevice.rcp_rn(x)


@triton.jit
def _sigmoid(x):
    return tl.inline_asm_elementwise(
        "{ .reg .f32 t; mul.rn.f32 t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; add.rn.f32 t, t, 0f3F800000; "
        "rcp.approx.ftz.f32 $0, t; }", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _over_pow2(x, CAP: tl.constexpr):
    return x * (1.0 / CAP)


@triton.jit
def _over(x, CAP: tl.constexpr):
    q = x * (1.0 / CAP)
    return tl.fma(-tl.fma(q, CAP, -x), 1.0 / CAP, q)


@triton.jit
def _swiglu(gate, up, gamma, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr):
    sigmoid = _sigmoid(gate)
    gate = GATE_CAP * _tanh(_over_pow2(gate, GATE_CAP))
    up = UP_CAP * _tanh(_over(up, UP_CAP))
    return ((gate * sigmoid) * up) * gamma


@triton.jit
def _e2m1(t):
    a = tl.minimum(tl.abs(t), 6.0)
    c = tl.maximum((a.to(tl.int32, bitcast=True) & 0x7F800000) + 0x0B000000, 0x4A800000)
    c = c.to(tl.float32, bitcast=True)
    r = (a + c) - c
    return tl.where(t < 0, -r, r)


@triton.jit
def _quarter_error(y, rec):
    groups: tl.constexpr = y.shape[0]
    low, high = tl.split(tl.reshape(tl.abs(rec - y), (groups, 2, 2)))
    low, high = tl.split(tl.reshape(low + high, (groups, 1, 2)))
    return tl.reshape(low + high, (groups,))


@triton.jit
def _candidate(y0, y1, y2, y3, block_max, factor, decoder, outer):
    scale = tl.minimum(block_max * factor, 448.0).to(tl.float8e4nv).to(tl.float32)
    inverse = tl.minimum(tl.div_rn(1.0, scale * decoder), 3.4028234663852886e38)[:, None]
    scale = scale[:, None]
    r0 = _e2m1(y0 * inverse) * scale
    r1 = _e2m1(y1 * inverse) * scale
    r2 = _e2m1(y2 * inverse) * scale
    r3 = _e2m1(y3 * inverse) * scale
    error = ((_quarter_error(y0, r0 * outer) + _quarter_error(y1, r1 * outer)) +
             (_quarter_error(y2, r2 * outer) + _quarter_error(y3, r3 * outer)))
    return r0, r1, r2, r3, error


@triton.jit
def _quarter(X, offset, QUARTER: tl.constexpr, live, scale, gamma, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr):
    ptr = X + offset[:, None] + (8 * QUARTER + tl.arange(0, 8))[None, :]
    if live is None:
        pairs = tl.load(ptr)
    else:
        pairs = tl.load(ptr, mask=live[:, None], other=0)
    gate, up = tl.split(tl.reshape(pairs, (WARP, 4, 2)))
    gate = (gate * scale).to(tl.bfloat16).to(tl.float32)
    up = (up * scale).to(tl.bfloat16).to(tl.float32)
    return _swiglu(gate, up, gamma, GATE_CAP, UP_CAP).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _block_max(y0, y1, y2, y3):
    return tl.maximum(tl.maximum(tl.max(tl.abs(y0), 1), tl.max(tl.abs(y1), 1)),
                      tl.maximum(tl.max(tl.abs(y2), 1), tl.max(tl.abs(y3), 1)))


@triton.jit
def _store_block(Y, offset, live, y0, y1, y2, y3, block_max, amax, outer):
    encoder = tl.minimum(tl.div_rn(1536.0, amax), 3.4028234663852886e38)
    decoder = tl.div_rn(1.0, encoder)
    a0, a1, a2, a3, error6 = _candidate(y0, y1, y2, y3, block_max, encoder * (1.0 / 6.0), decoder, outer)
    b0, b1, b2, b3, error4 = _candidate(y0, y1, y2, y3, block_max, encoder * 0.25, decoder, outer)
    choose4 = (error4 < error6)[:, None]
    ptr = Y + offset[:, None] + tl.arange(0, 4)[None, :]
    if live is None:
        tl.store(ptr, tl.where(choose4, b0, a0).to(tl.bfloat16))
        tl.store(ptr + 4, tl.where(choose4, b1, a1).to(tl.bfloat16))
        tl.store(ptr + 8, tl.where(choose4, b2, a2).to(tl.bfloat16))
        tl.store(ptr + 12, tl.where(choose4, b3, a3).to(tl.bfloat16))
    else:
        tl.store(ptr, tl.where(choose4, b0, a0).to(tl.bfloat16), mask=live[:, None])
        tl.store(ptr + 4, tl.where(choose4, b1, a1).to(tl.bfloat16), mask=live[:, None])
        tl.store(ptr + 8, tl.where(choose4, b2, a2).to(tl.bfloat16), mask=live[:, None])
        tl.store(ptr + 12, tl.where(choose4, b3, a3).to(tl.bfloat16), mask=live[:, None])


@triton.jit
def _swiglu_fq3_sorted(X, Dst2src, Offsets, Ids, Gammas, XAmax, WAmax, WDenominator, Y, YAmax, start, num_local,
                       TOP_K: tl.constexpr, N: tl.constexpr, ROWS: tl.constexpr, GATE_CAP: tl.constexpr,
                       UP_CAP: tl.constexpr):
    TAIL: tl.constexpr = WARP // ROWS
    first = tl.program_id(0).to(tl.int64) * ROWS
    lo = tl.load(Offsets).to(tl.int64)
    live = tl.load(Offsets + num_local).to(tl.int64) - lo - first
    if live <= 0:
        return
    rcp = _rcp(1536.0 * tl.load(WDenominator))
    lane = tl.arange(0, WARP)
    tail_row = lane // TAIL
    tail_live = tail_row < live
    tail_src = tl.load(Dst2src + lo + first + tail_row, mask=tail_live, other=0).to(tl.int64)
    tail_expert = tl.load(Ids + tail_src, mask=tail_live, other=0) - start
    tail_scale = (tl.load(XAmax + tail_src // TOP_K, mask=tail_live, other=0) *
                  tl.load(WAmax + tail_expert, mask=tail_live, other=0)) * rcp
    tail_gamma = tl.load(Gammas + tail_src, mask=tail_live, other=0)
    tail_x = (first + tail_row) * (2 * N) + 2 * (N - 16 * TAIL) + 32 * (lane % TAIL)
    t0 = _quarter(X, tail_x, 0, tail_live, tail_scale[:, None], tail_gamma[:, None], GATE_CAP, UP_CAP)
    t1 = _quarter(X, tail_x, 1, tail_live, tail_scale[:, None], tail_gamma[:, None], GATE_CAP, UP_CAP)
    t2 = _quarter(X, tail_x, 2, tail_live, tail_scale[:, None], tail_gamma[:, None], GATE_CAP, UP_CAP)
    t3 = _quarter(X, tail_x, 3, tail_live, tail_scale[:, None], tail_gamma[:, None], GATE_CAP, UP_CAP)
    tail_max = _block_max(t0, t1, t2, t3)
    tail_amax = tl.zeros((WARP,), tl.float32)
    for r in range(ROWS):
        if r < live:
            row = first + r
            src = tl.load(Dst2src + lo + row).to(tl.int64)
            expert = tl.load(Ids + src) - start
            scale = (tl.load(XAmax + src // TOP_K) * tl.load(WAmax + expert)) * rcp
            gamma = tl.load(Gammas + src)
            x = row * (2 * N) + 32 * lane
            a0 = _quarter(X, x, 0, None, scale, gamma, GATE_CAP, UP_CAP)
            a1 = _quarter(X, x, 1, None, scale, gamma, GATE_CAP, UP_CAP)
            a2 = _quarter(X, x, 2, None, scale, gamma, GATE_CAP, UP_CAP)
            a3 = _quarter(X, x, 3, None, scale, gamma, GATE_CAP, UP_CAP)
            b0 = _quarter(X, x + 2 * TILE, 0, None, scale, gamma, GATE_CAP, UP_CAP)
            b1 = _quarter(X, x + 2 * TILE, 1, None, scale, gamma, GATE_CAP, UP_CAP)
            b2 = _quarter(X, x + 2 * TILE, 2, None, scale, gamma, GATE_CAP, UP_CAP)
            b3 = _quarter(X, x + 2 * TILE, 3, None, scale, gamma, GATE_CAP, UP_CAP)
            a_max = _block_max(a0, a1, a2, a3)
            b_max = _block_max(b0, b1, b2, b3)
            amax = tl.maximum(tl.max(tl.maximum(a_max, b_max), 0), tl.max(tl.where(tail_row == r, tail_max, 0.0), 0))
            tl.store(YAmax + src, amax)
            tail_amax = tl.where(tail_row == r, amax, tail_amax)
            outer = amax * (1.0 / 1536.0)
            y = row * N + 16 * lane
            _store_block(Y, y, None, a0, a1, a2, a3, a_max, amax, outer)
            _store_block(Y, y + TILE, None, b0, b1, b2, b3, b_max, amax, outer)
    tail_y = (first + tail_row) * N + (N - 16 * TAIL) + 16 * (lane % TAIL)
    _store_block(Y, tail_y, tail_live, t0, t1, t2, t3, tail_max, tail_amax, (tail_amax * (1.0 / 1536.0))[:, None])


def rows_a_program(width: int, caps) -> int:
    tail = width - 2 * TILE.value
    if tail <= 0 or tail % 16 or WARP.value % (tail // 16) or tail // 16 < 8:
        raise ValueError(f"swiglu_fq3 needs a width of 1,024 + 128, 256 or 512 columns, got {width}")
    gate_cap, up_cap = caps
    if math.frexp(gate_cap)[0] != 0.5 or up_cap != 25.0:
        raise ValueError(f"swiglu_fq3's exact cap divisions are shown for a power-of-two gate cap and an up cap of "
                         f"25, got {caps}")
    return WARP.value // (tail // 16)


def launch(acc, plan, ids, gammas, scales, start, num_local, top_k, caps, y, amax) -> None:
    total, width = acc.shape[0], acc.shape[1] // 2
    rows = rows_a_program(width, caps)
    x_amax, w_amax, w_denominator = scales
    _swiglu_fq3_sorted[(triton.cdiv(total, rows),)](acc, plan.dst2src, plan.offsets, ids, gammas, x_amax, w_amax,
                                                    w_denominator, y, amax, start, num_local, top_k, width, rows,
                                                    *caps, num_warps=1, enable_fp_fusion=False)


def swiglu_sorted(acc, plan, ids, gammas, scales, start, num_local, top_k, caps):
    total, width = acc.shape[0], acc.shape[1] // 2
    y = torch.empty((total, width), dtype=torch.bfloat16, device=acc.device)
    amax = torch.empty(total, dtype=torch.float32, device=acc.device)
    if total:
        launch(acc, plan, ids, gammas, scales, start, num_local, top_k, caps, y, amax)
    return y, amax
