import time
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from bv_core import levlog
from bv_moe import swq3

INTERPRET = False


@triton.jit
def _sigmoid(x, INTERP: tl.constexpr):
    if INTERP:
        return 1.0 / (tl.exp2(x * -1.4426950216293335) + 1.0)
    else:
        return tl.inline_asm_elementwise(
            "{ .reg .f32 t; mul.rn.f32 t, $1, 0fBFB8AA3B; "
            "ex2.approx.ftz.f32 t, t; add.rn.f32 t, t, 0f3F800000; "
            "rcp.approx.ftz.f32 $0, t; }",
            "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _tanh(x, INTERP: tl.constexpr):
    if INTERP:
        return 1.0 - 2.0 / (tl.exp2(x * 2.8853900817779268) + 1.0)
    else:
        return tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True,
                                         pack=1)


@triton.jit
def _rcp_rn(x, INTERP: tl.constexpr):
    if INTERP:
        return tl.div_rn(1.0, x)
    else:
        return libdevice.rcp_rn(x)


@triton.jit
def _div_cap(x, CAP: tl.constexpr, INTERP: tl.constexpr):
    if INTERP:
        return tl.div_rn(x, CAP)
    elif CAP == 4.0:
        return x * 0.25
    elif CAP == 25.0:
        q0 = x * 0.03999999910593033
        q1 = tl.fma(tl.fma(-q0, 25.0, x), 0.03999999910593033, q0)
        return tl.where((q1 != q1) | (x == 0), q0, q1)
    else:
        return tl.div_rn(x, CAP)


@triton.jit
def _capped_swiglu(gate, up, gamma, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr, INTERP: tl.constexpr):
    sigmoid = _sigmoid(gate, INTERP)
    if GATE_CAP > 0:
        gate = GATE_CAP * _tanh(_div_cap(gate, GATE_CAP, INTERP), INTERP)
    if UP_CAP > 0:
        up = UP_CAP * _tanh(_div_cap(up, UP_CAP, INTERP), INTERP)
    return ((gate * sigmoid) * up) * gamma


@triton.jit
def _e2m1(x):
    a = tl.abs(x)
    e = a.to(tl.uint32, bitcast=True) & 0x7F800000
    e = tl.minimum(tl.maximum(e, 0x3F800000), 0x41000000)
    c = (e + 0x0B400000).to(tl.float32, bitcast=True)
    r = tl.minimum((a + c) - c, 6.0)
    return tl.where(x < 0, -r, r)


@triton.jit
def _row_scales(amax):
    encoder_scale = tl.minimum(tl.div_rn(1536.0, amax), 3.4028234663852886e38)
    decoder_scale = tl.div_rn(1.0, encoder_scale)
    outer_scale = amax * (1.0 / 1536.0)
    return encoder_scale, decoder_scale, outer_scale


@triton.jit
def _pick(x, inverse, scale, outer_scale):
    rec = _e2m1(x * inverse) * scale
    return rec, tl.abs(rec * outer_scale - x)


@triton.jit
def _row_scale(XAmax, WAmax, WDenominator, expert, amax_row, INTERP: tl.constexpr):
    denominator = 1536.0 * tl.load(WDenominator)
    return (tl.load(XAmax + amax_row) * tl.load(WAmax + expert)) * _rcp_rn(denominator, INTERP)


@triton.jit
def _swiglu_val(gate, up, scale, gamma, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr, INTERP: tl.constexpr):
    gate = (gate * scale).to(tl.bfloat16).to(tl.float32)
    up = (up * scale).to(tl.bfloat16).to(tl.float32)
    return _capped_swiglu(gate, up, gamma, GATE_CAP, UP_CAP, INTERP).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _ld4(ptr, mask):
    return tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.b32 p, $5, 0; mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; mov.b32 $3, 0; "
        "@p ld.global.v4.b32 {$0, $1, $2, $3}, [$4]; }",
        "=r,=r,=r,=r,l,r", [ptr, mask.to(tl.int32)], dtype=(tl.int32, tl.int32, tl.int32, tl.int32),
        is_pure=False, pack=1)


@triton.jit
def _st4(ptr, mask, a, b, c, d):
    return tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p st.global.v4.b32 [$1], {$3, $4, $5, $6}; mov.b32 $0, 0; }",
        "=r,l,r,r,r,r,r", [ptr, mask.to(tl.int32), a, b, c, d], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _lo(w):
    return (w << 16).to(tl.float32, bitcast=True)


@triton.jit
def _hi(w):
    return (w & -65536).to(tl.float32, bitcast=True)


@triton.jit
def _pk(a, b):
    lo = a.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    hi = b.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) << 16
    return lo | hi


@triton.jit
def _block_max(x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15):
    return tl.maximum(tl.maximum(tl.maximum(tl.maximum(tl.maximum(tl.maximum(tl.maximum(tl.maximum(tl.maximum(tl.maximum(tl.maximum(tl.maximum(tl.maximum(tl.maximum(tl.maximum(tl.abs(x0), tl.abs(x1)), tl.abs(x2)), tl.abs(x3)), tl.abs(x4)), tl.abs(x5)), tl.abs(x6)), tl.abs(x7)), tl.abs(x8)), tl.abs(x9)), tl.abs(x10)), tl.abs(x11)), tl.abs(x12)), tl.abs(x13)), tl.abs(x14)), tl.abs(x15))


@triton.jit
def _nvfp4_cols(x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, block_max, encoder_scale, decoder_scale, outer_scale):
    scale6 = tl.minimum(block_max * (encoder_scale * (1.0 / 6.0)), 448.0)
    scale4 = tl.minimum(block_max * (encoder_scale * 0.25), 448.0)
    scale6 = scale6.to(tl.float8e4nv).to(tl.float32)
    scale4 = scale4.to(tl.float8e4nv).to(tl.float32)
    inverse6 = tl.minimum(tl.div_rn(1.0, scale6 * decoder_scale), 3.4028234663852886e38)
    inverse4 = tl.minimum(tl.div_rn(1.0, scale4 * decoder_scale), 3.4028234663852886e38)
    r6_0, a0 = _pick(x0, inverse6, scale6, outer_scale)
    r6_1, a1 = _pick(x1, inverse6, scale6, outer_scale)
    r6_2, a2 = _pick(x2, inverse6, scale6, outer_scale)
    r6_3, a3 = _pick(x3, inverse6, scale6, outer_scale)
    r6_4, a4 = _pick(x4, inverse6, scale6, outer_scale)
    r6_5, a5 = _pick(x5, inverse6, scale6, outer_scale)
    r6_6, a6 = _pick(x6, inverse6, scale6, outer_scale)
    r6_7, a7 = _pick(x7, inverse6, scale6, outer_scale)
    r6_8, a8 = _pick(x8, inverse6, scale6, outer_scale)
    r6_9, a9 = _pick(x9, inverse6, scale6, outer_scale)
    r6_10, a10 = _pick(x10, inverse6, scale6, outer_scale)
    r6_11, a11 = _pick(x11, inverse6, scale6, outer_scale)
    r6_12, a12 = _pick(x12, inverse6, scale6, outer_scale)
    r6_13, a13 = _pick(x13, inverse6, scale6, outer_scale)
    r6_14, a14 = _pick(x14, inverse6, scale6, outer_scale)
    r6_15, a15 = _pick(x15, inverse6, scale6, outer_scale)
    a1_0 = a0 + a1
    a1_1 = a2 + a3
    a1_2 = a4 + a5
    a1_3 = a6 + a7
    a1_4 = a8 + a9
    a1_5 = a10 + a11
    a1_6 = a12 + a13
    a1_7 = a14 + a15
    a2_0 = a1_0 + a1_1
    a2_1 = a1_2 + a1_3
    a2_2 = a1_4 + a1_5
    a2_3 = a1_6 + a1_7
    a3_0 = a2_0 + a2_1
    a3_1 = a2_2 + a2_3
    a4 = a3_0 + a3_1
    r4_0, b0 = _pick(x0, inverse4, scale4, outer_scale)
    r4_1, b1 = _pick(x1, inverse4, scale4, outer_scale)
    r4_2, b2 = _pick(x2, inverse4, scale4, outer_scale)
    r4_3, b3 = _pick(x3, inverse4, scale4, outer_scale)
    r4_4, b4 = _pick(x4, inverse4, scale4, outer_scale)
    r4_5, b5 = _pick(x5, inverse4, scale4, outer_scale)
    r4_6, b6 = _pick(x6, inverse4, scale4, outer_scale)
    r4_7, b7 = _pick(x7, inverse4, scale4, outer_scale)
    r4_8, b8 = _pick(x8, inverse4, scale4, outer_scale)
    r4_9, b9 = _pick(x9, inverse4, scale4, outer_scale)
    r4_10, b10 = _pick(x10, inverse4, scale4, outer_scale)
    r4_11, b11 = _pick(x11, inverse4, scale4, outer_scale)
    r4_12, b12 = _pick(x12, inverse4, scale4, outer_scale)
    r4_13, b13 = _pick(x13, inverse4, scale4, outer_scale)
    r4_14, b14 = _pick(x14, inverse4, scale4, outer_scale)
    r4_15, b15 = _pick(x15, inverse4, scale4, outer_scale)
    b1_0 = b0 + b1
    b1_1 = b2 + b3
    b1_2 = b4 + b5
    b1_3 = b6 + b7
    b1_4 = b8 + b9
    b1_5 = b10 + b11
    b1_6 = b12 + b13
    b1_7 = b14 + b15
    b2_0 = b1_0 + b1_1
    b2_1 = b1_2 + b1_3
    b2_2 = b1_4 + b1_5
    b2_3 = b1_6 + b1_7
    b3_0 = b2_0 + b2_1
    b3_1 = b2_2 + b2_3
    b4 = b3_0 + b3_1
    choose4 = b4 < a4
    return tl.where(choose4, r4_0, r6_0), tl.where(choose4, r4_1, r6_1), tl.where(choose4, r4_2, r6_2), tl.where(choose4, r4_3, r6_3), tl.where(choose4, r4_4, r6_4), tl.where(choose4, r4_5, r6_5), tl.where(choose4, r4_6, r6_6), tl.where(choose4, r4_7, r6_7), tl.where(choose4, r4_8, r6_8), tl.where(choose4, r4_9, r6_9), tl.where(choose4, r4_10, r6_10), tl.where(choose4, r4_11, r6_11), tl.where(choose4, r4_12, r6_12), tl.where(choose4, r4_13, r6_13), tl.where(choose4, r4_14, r6_14), tl.where(choose4, r4_15, r6_15)


@triton.jit
def _store_cols(obase, mask, q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15, INTERP: tl.constexpr):
    if INTERP:
        tl.store(obase + 0, q0.to(tl.bfloat16), mask)
        tl.store(obase + 1, q1.to(tl.bfloat16), mask)
        tl.store(obase + 2, q2.to(tl.bfloat16), mask)
        tl.store(obase + 3, q3.to(tl.bfloat16), mask)
        tl.store(obase + 4, q4.to(tl.bfloat16), mask)
        tl.store(obase + 5, q5.to(tl.bfloat16), mask)
        tl.store(obase + 6, q6.to(tl.bfloat16), mask)
        tl.store(obase + 7, q7.to(tl.bfloat16), mask)
        tl.store(obase + 8, q8.to(tl.bfloat16), mask)
        tl.store(obase + 9, q9.to(tl.bfloat16), mask)
        tl.store(obase + 10, q10.to(tl.bfloat16), mask)
        tl.store(obase + 11, q11.to(tl.bfloat16), mask)
        tl.store(obase + 12, q12.to(tl.bfloat16), mask)
        tl.store(obase + 13, q13.to(tl.bfloat16), mask)
        tl.store(obase + 14, q14.to(tl.bfloat16), mask)
        tl.store(obase + 15, q15.to(tl.bfloat16), mask)
    else:
        p = obase.to(tl.pointer_type(tl.int32), bitcast=True)
        _st4(p, mask, _pk(q0, q1), _pk(q2, q3), _pk(q4, q5), _pk(q6, q7))
        _st4(p + 4, mask, _pk(q8, q9), _pk(q10, q11), _pk(q12, q13), _pk(q14, q15))


@triton.jit
def _load_cols(base, mask, INTERP: tl.constexpr):
    if INTERP:
        x0 = tl.load(base + 0, mask, other=0).to(tl.float32)
        x1 = tl.load(base + 1, mask, other=0).to(tl.float32)
        x2 = tl.load(base + 2, mask, other=0).to(tl.float32)
        x3 = tl.load(base + 3, mask, other=0).to(tl.float32)
        x4 = tl.load(base + 4, mask, other=0).to(tl.float32)
        x5 = tl.load(base + 5, mask, other=0).to(tl.float32)
        x6 = tl.load(base + 6, mask, other=0).to(tl.float32)
        x7 = tl.load(base + 7, mask, other=0).to(tl.float32)
        x8 = tl.load(base + 8, mask, other=0).to(tl.float32)
        x9 = tl.load(base + 9, mask, other=0).to(tl.float32)
        x10 = tl.load(base + 10, mask, other=0).to(tl.float32)
        x11 = tl.load(base + 11, mask, other=0).to(tl.float32)
        x12 = tl.load(base + 12, mask, other=0).to(tl.float32)
        x13 = tl.load(base + 13, mask, other=0).to(tl.float32)
        x14 = tl.load(base + 14, mask, other=0).to(tl.float32)
        x15 = tl.load(base + 15, mask, other=0).to(tl.float32)
    else:
        p = base.to(tl.pointer_type(tl.int32), bitcast=True)
        w0, w1, w2, w3 = _ld4(p, mask)
        w4, w5, w6, w7 = _ld4(p + 4, mask)
        x0 = _lo(w0)
        x1 = _hi(w0)
        x2 = _lo(w1)
        x3 = _hi(w1)
        x4 = _lo(w2)
        x5 = _hi(w2)
        x6 = _lo(w3)
        x7 = _hi(w3)
        x8 = _lo(w4)
        x9 = _hi(w4)
        x10 = _lo(w5)
        x11 = _hi(w5)
        x12 = _lo(w6)
        x13 = _hi(w6)
        x14 = _lo(w7)
        x15 = _hi(w7)
    return x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15


@triton.jit
def _y_cols(X, row, blk, mask, N: tl.constexpr, scale, gamma, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr,
            INTERP: tl.constexpr):
    base = X + row * 2 * N + 2 * blk
    if INTERP:
        g0 = tl.load(base + 0, mask, other=0).to(tl.float32)
        u0 = tl.load(base + 1, mask, other=0).to(tl.float32)
        g1 = tl.load(base + 2, mask, other=0).to(tl.float32)
        u1 = tl.load(base + 3, mask, other=0).to(tl.float32)
        g2 = tl.load(base + 4, mask, other=0).to(tl.float32)
        u2 = tl.load(base + 5, mask, other=0).to(tl.float32)
        g3 = tl.load(base + 6, mask, other=0).to(tl.float32)
        u3 = tl.load(base + 7, mask, other=0).to(tl.float32)
        g4 = tl.load(base + 8, mask, other=0).to(tl.float32)
        u4 = tl.load(base + 9, mask, other=0).to(tl.float32)
        g5 = tl.load(base + 10, mask, other=0).to(tl.float32)
        u5 = tl.load(base + 11, mask, other=0).to(tl.float32)
        g6 = tl.load(base + 12, mask, other=0).to(tl.float32)
        u6 = tl.load(base + 13, mask, other=0).to(tl.float32)
        g7 = tl.load(base + 14, mask, other=0).to(tl.float32)
        u7 = tl.load(base + 15, mask, other=0).to(tl.float32)
        g8 = tl.load(base + 16, mask, other=0).to(tl.float32)
        u8 = tl.load(base + 17, mask, other=0).to(tl.float32)
        g9 = tl.load(base + 18, mask, other=0).to(tl.float32)
        u9 = tl.load(base + 19, mask, other=0).to(tl.float32)
        g10 = tl.load(base + 20, mask, other=0).to(tl.float32)
        u10 = tl.load(base + 21, mask, other=0).to(tl.float32)
        g11 = tl.load(base + 22, mask, other=0).to(tl.float32)
        u11 = tl.load(base + 23, mask, other=0).to(tl.float32)
        g12 = tl.load(base + 24, mask, other=0).to(tl.float32)
        u12 = tl.load(base + 25, mask, other=0).to(tl.float32)
        g13 = tl.load(base + 26, mask, other=0).to(tl.float32)
        u13 = tl.load(base + 27, mask, other=0).to(tl.float32)
        g14 = tl.load(base + 28, mask, other=0).to(tl.float32)
        u14 = tl.load(base + 29, mask, other=0).to(tl.float32)
        g15 = tl.load(base + 30, mask, other=0).to(tl.float32)
        u15 = tl.load(base + 31, mask, other=0).to(tl.float32)
    else:
        p = base.to(tl.pointer_type(tl.int32), bitcast=True)
        w0, w1, w2, w3 = _ld4(p + 0, mask)
        w4, w5, w6, w7 = _ld4(p + 4, mask)
        w8, w9, w10, w11 = _ld4(p + 8, mask)
        w12, w13, w14, w15 = _ld4(p + 12, mask)
        g0 = _lo(w0)
        u0 = _hi(w0)
        g1 = _lo(w1)
        u1 = _hi(w1)
        g2 = _lo(w2)
        u2 = _hi(w2)
        g3 = _lo(w3)
        u3 = _hi(w3)
        g4 = _lo(w4)
        u4 = _hi(w4)
        g5 = _lo(w5)
        u5 = _hi(w5)
        g6 = _lo(w6)
        u6 = _hi(w6)
        g7 = _lo(w7)
        u7 = _hi(w7)
        g8 = _lo(w8)
        u8 = _hi(w8)
        g9 = _lo(w9)
        u9 = _hi(w9)
        g10 = _lo(w10)
        u10 = _hi(w10)
        g11 = _lo(w11)
        u11 = _hi(w11)
        g12 = _lo(w12)
        u12 = _hi(w12)
        g13 = _lo(w13)
        u13 = _hi(w13)
        g14 = _lo(w14)
        u14 = _hi(w14)
        g15 = _lo(w15)
        u15 = _hi(w15)
    y0 = _swiglu_val(g0, u0, scale, gamma, GATE_CAP, UP_CAP, INTERP)
    y1 = _swiglu_val(g1, u1, scale, gamma, GATE_CAP, UP_CAP, INTERP)
    y2 = _swiglu_val(g2, u2, scale, gamma, GATE_CAP, UP_CAP, INTERP)
    y3 = _swiglu_val(g3, u3, scale, gamma, GATE_CAP, UP_CAP, INTERP)
    y4 = _swiglu_val(g4, u4, scale, gamma, GATE_CAP, UP_CAP, INTERP)
    y5 = _swiglu_val(g5, u5, scale, gamma, GATE_CAP, UP_CAP, INTERP)
    y6 = _swiglu_val(g6, u6, scale, gamma, GATE_CAP, UP_CAP, INTERP)
    y7 = _swiglu_val(g7, u7, scale, gamma, GATE_CAP, UP_CAP, INTERP)
    y8 = _swiglu_val(g8, u8, scale, gamma, GATE_CAP, UP_CAP, INTERP)
    y9 = _swiglu_val(g9, u9, scale, gamma, GATE_CAP, UP_CAP, INTERP)
    y10 = _swiglu_val(g10, u10, scale, gamma, GATE_CAP, UP_CAP, INTERP)
    y11 = _swiglu_val(g11, u11, scale, gamma, GATE_CAP, UP_CAP, INTERP)
    y12 = _swiglu_val(g12, u12, scale, gamma, GATE_CAP, UP_CAP, INTERP)
    y13 = _swiglu_val(g13, u13, scale, gamma, GATE_CAP, UP_CAP, INTERP)
    y14 = _swiglu_val(g14, u14, scale, gamma, GATE_CAP, UP_CAP, INTERP)
    y15 = _swiglu_val(g15, u15, scale, gamma, GATE_CAP, UP_CAP, INTERP)
    return y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10, y11, y12, y13, y14, y15


@triton.jit
def _swq_row(X, Y, YAmax, x_row, y_row, amax_at, scale, gamma, N: tl.constexpr, NB: tl.constexpr,
             GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr, INTERP: tl.constexpr):
    amax = tl.zeros((), tl.float32)
    for c in range(0, N // 16, NB):
        blk = (c + tl.arange(0, NB)) * 16
        mask = blk < N
        y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10, y11, y12, y13, y14, y15 = _y_cols(X, x_row, blk, mask, N, scale, gamma, GATE_CAP, UP_CAP, INTERP)
        amax = tl.maximum(amax, tl.max(_block_max(y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10, y11, y12, y13, y14, y15), 0))
        _store_cols(Y + y_row * N + blk, mask, y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10, y11, y12, y13, y14, y15, INTERP)
    tl.debug_barrier()
    tl.store(YAmax + amax_at, amax)
    enc, dec, outer = _row_scales(amax)
    for c in range(0, N // 16, NB):
        blk = (c + tl.arange(0, NB)) * 16
        mask = blk < N
        y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10, y11, y12, y13, y14, y15 = _load_cols(Y + y_row * N + blk, mask, INTERP)
        q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15 = _nvfp4_cols(y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10, y11, y12, y13, y14, y15, _block_max(y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10, y11, y12, y13, y14, y15), enc, dec, outer)
        _store_cols(Y + y_row * N + blk, mask, q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15, INTERP)


@triton.jit
def _swq_c(X, Ids, Gammas, XAmax, WAmax, WDenominator, Y, YAmax, start, num_local, TOP_K: tl.constexpr,
           N: tl.constexpr, NB: tl.constexpr, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr, INTERP: tl.constexpr,
           USE_PDL: tl.constexpr = False):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0).to(tl.int64)
    expert = tl.load(Ids + row) - start
    if (expert < 0) | (expert >= num_local):
        return
    scale = _row_scale(XAmax, WAmax, WDenominator, expert, row // TOP_K, INTERP)
    gamma = tl.load(Gammas + row)
    _swq_row(X, Y, YAmax, row, row, row, scale, gamma, N, NB, GATE_CAP, UP_CAP, INTERP)


@triton.jit
def _swq_sorted_c(X, Dst2src, Offsets, Ids, Gammas, XAmax, WAmax, WDenominator, Y, YAmax, start, num_local,
                  TOP_K: tl.constexpr, N: tl.constexpr, NB: tl.constexpr, GATE_CAP: tl.constexpr,
                  UP_CAP: tl.constexpr, INTERP: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)
    lo = tl.load(Offsets)
    hi = tl.load(Offsets + num_local)
    if lo + i >= hi:
        return
    src = tl.load(Dst2src + lo + i).to(tl.int64)
    expert = tl.load(Ids + src) - start
    scale = _row_scale(XAmax, WAmax, WDenominator, expert, src // TOP_K, INTERP)
    gamma = tl.load(Gammas + src)
    _swq_row(X, Y, YAmax, i, i, src, scale, gamma, N, NB, GATE_CAP, UP_CAP, INTERP)


@triton.jit
def _x_amax(X, x_row, XS, K: tl.constexpr, NB: tl.constexpr, INTERP: tl.constexpr):
    amax = tl.zeros((), tl.float32)
    for c in range(0, K // 16, NB):
        blk = (c + tl.arange(0, NB)) * 16
        x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15 = _load_cols(X + x_row * XS + blk, blk < K, INTERP)
        amax = tl.maximum(amax, tl.max(_block_max(x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15), 0))
    return amax


@triton.jit
def _fq_c(X, Y, Amax, XS, K: tl.constexpr, NB: tl.constexpr, INTERP: tl.constexpr, USE_PDL: tl.constexpr = False):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0).to(tl.int64)
    amax = _x_amax(X, row, XS, K, NB, INTERP)
    tl.store(Amax + row, amax)
    enc, dec, outer = _row_scales(amax)
    for c in range(0, K // 16, NB):
        blk = (c + tl.arange(0, NB)) * 16
        mask = blk < K
        x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15 = _load_cols(X + row * XS + blk, mask, INTERP)
        q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15 = _nvfp4_cols(x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, _block_max(x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15), enc, dec, outer)
        _store_cols(Y + row * K + blk, mask, q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15, INTERP)


@triton.jit
def _fq_sorted_c(X, XS, Amax, Src2dst, Offsets, NUM_LOCAL, XSTRIDE, K: tl.constexpr, TOP_K: tl.constexpr,
                 NB: tl.constexpr, INTERP: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    amax = _x_amax(X, token, XSTRIDE, K, NB, INTERP)
    tl.store(Amax + token, amax)
    enc, dec, outer = _row_scales(amax)
    first = tl.load(Offsets).to(tl.int64)
    last = tl.load(Offsets + NUM_LOCAL).to(tl.int64)
    for c in range(0, K // 16, NB):
        blk = (c + tl.arange(0, NB)) * 16
        x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15 = _load_cols(X + token * XSTRIDE + blk, blk < K, INTERP)
        q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15 = _nvfp4_cols(x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, _block_max(x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15), enc, dec, outer)
        for k in tl.static_range(TOP_K):
            pos = tl.load(Src2dst + token * TOP_K + k).to(tl.int64)
            local = (pos >= first) & (pos < last)
            _store_cols(XS + tl.where(local, pos - first, 0) * K + blk, blk < tl.where(local, K, 0), q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15, INTERP)


FNV_ON = True
MIN_GAIN = 1.03
BANDS = {
    "swq": ((1, 256, 64, (2, 4)), (257, 1024, 512, (1, 2, 4)), (1025, 4096, 2048, (1, 2))),
    "swq_k": ((1, 4096, 1024, (1, 2, 4)), (4097, 1 << 62, 8192, (1, 2))),
    "swq_sorted": ((1, 1 << 62, 32768, (1, 2, 0)),),
    "fq": ((1, 32, 16, (2, 4)), (33, 255, 128, (2, 4)), (256, 512, 512, (2, 4))),
    "fq_k": ((1, 512, 256, (2, 4)), (513, 1 << 62, 2048, (2, 4))),
    "fq_sorted": ((1, 1 << 62, 1024, (2, 4)),),
}
OWN_KINDS = ("swq", "fq")
GATE_TOP_K = 8
SEED = 20261127


class _S:
    choice = {}
    gated = {}
    said = []
    column = {}


def supported(width):
    return width % 16 == 0 and 16 <= width <= 8192


def warps(kind, t, *, top_k=None, pdl=False, gammas=None, ids=None, caps=None, index=()):
    if not _S.choice or t.dim() != 2:
        return None
    rows = t.shape[0]
    band = next((i for i, b in enumerate(BANDS[kind]) if b[0] <= rows <= b[1]), None)
    g = _S.gated.get((kind, band))
    if (g is None or t.dtype != torch.bfloat16 or pdl not in g[2]
            or t.shape[1] != (2 * g[0] if kind.startswith("swq") else g[0]) or top_k != g[1]
            or (gammas is not None and gammas.dtype != torch.float32)
            or (ids is not None and ids.dtype != torch.int32) or (caps is not None and tuple(caps) != g[3])
            or not (t.is_contiguous() if kind.startswith("swq") else t.stride(1) == 1 and t.stride(0) % 16 == 0)
            or t.data_ptr() % 16 or (t.stride(0) * t.element_size()) % 16
            or any(i.dtype != torch.int32 or i.data_ptr() % 16 for i in index)):
        return None
    return _S.choice.get((kind, band))


def _opts(num_warps, pdl):
    o = {"num_warps": num_warps, "enable_fp_fusion": False}
    if pdl:
        o["launch_pdl"] = True
    return o


def swiglu_fake_quantize(acc, ids, gammas, scales, start, num_local, top_k, caps, num_warps=1, pdl=False):
    from bv_moe import swb
    got = swb.serve(acc, ids, gammas, scales, start, num_local, top_k, caps, pdl)
    if got is not None:
        return got
    rows, width = acc.shape[0], acc.shape[1] // 2
    y = torch.empty((rows, width), dtype=torch.bfloat16, device=acc.device)
    amax = torch.empty(rows, dtype=torch.float32, device=acc.device)
    if rows:
        x_amax, w_amax, w_denominator = scales
        _swq_c[(rows,)](acc, ids, gammas, x_amax, w_amax, w_denominator, y, amax, start, num_local, top_k, width,
                        32 * num_warps, *caps, INTERPRET, bool(pdl), **_opts(num_warps, pdl))
    return y, amax


def swiglu_sorted(acc, plan, ids, gammas, scales, start, num_local, top_k, caps, num_warps=1):
    if num_warps == 0:
        return swq3.swiglu_sorted(acc, plan, ids, gammas, scales, start, num_local, top_k, caps)
    total, width = acc.shape[0], acc.shape[1] // 2
    y = torch.empty((total, width), dtype=torch.bfloat16, device=acc.device)
    amax = torch.empty(total, dtype=torch.float32, device=acc.device)
    if total:
        x_amax, w_amax, w_denominator = scales
        _swq_sorted_c[(total,)](acc, plan.dst2src, plan.offsets, ids, gammas, x_amax, w_amax, w_denominator, y, amax,
                                start, num_local, top_k, width, 32 * num_warps, *caps, INTERPRET,
                                **_opts(num_warps, False))
    return y, amax


def fake_quantize(x, num_warps=2, pdl=False):
    rows, width = x.shape
    if x.stride(1) != 1:
        raise ValueError("rows must be unit-stride")
    y = torch.empty((rows, width), dtype=torch.bfloat16, device=x.device)
    amax = torch.empty(rows, dtype=torch.float32, device=x.device)
    if rows:
        _fq_c[(rows,)](x, y, amax, x.stride(0), width, 32 * num_warps, INTERPRET, bool(pdl), **_opts(num_warps, pdl))
    return y, amax


def fake_quantize_sorted(x, plan, src2dst, num_warps=2):
    tokens, width = x.shape
    if x.stride(1) != 1 or src2dst.numel() % max(tokens, 1):
        raise ValueError("rows must be unit-stride and src2dst a whole number of routes a token")
    top_k = src2dst.numel() // tokens if tokens else 1
    xs = torch.empty((src2dst.numel(), width), dtype=torch.bfloat16, device=x.device)
    amax = torch.empty(tokens, dtype=torch.float32, device=x.device)
    if tokens:
        _fq_sorted_c[(tokens,)](x, xs, amax, src2dst, plan.offsets, plan.offsets.numel() - 1, x.stride(0), width, top_k,
                                32 * num_warps, INTERPRET, **_opts(num_warps, False))
    return xs, amax


class _Plan:
    def __init__(self, counts, offsets, dst2src):
        self.counts, self.offsets, self.dst2src = counts, offsets, dst2src


def _say(msg):
    _S.said.append(msg)
    print(f"[bv_fnv] {msg}", flush=True)


def _bits(t):
    return t.view(torch.int16) if t.dtype in (torch.bfloat16, torch.float16) else t.view(torch.int32)


def _routing(tokens, num_global, start, num_local, gen, device):
    ids = torch.rand(tokens, num_global, generator=gen, device=device).topk(GATE_TOP_K, dim=1).indices.to(torch.int32)
    flat = ids.flatten()
    perm = torch.sort(flat.to(torch.int64), stable=True).indices
    counts = torch.bincount(flat.to(torch.int64), minlength=num_global).to(torch.int32)
    offsets = torch.zeros(num_global + 1, dtype=torch.int32, device=device)
    offsets[1:] = torch.cumsum(counts, 0)
    dst2src = perm.to(torch.int32)
    src2dst = torch.empty_like(dst2src)
    src2dst[perm] = torch.arange(perm.numel(), dtype=torch.int32, device=device)
    plan = _Plan(counts[start:start + num_local], offsets[start:start + num_local + 1].contiguous(), dst2src)
    return flat, plan, src2dst


def _specials(x):
    n = x.shape[1]
    x[0] = 0
    if x.shape[0] > 5:
        x[1, : n // 2] = 1e3
        x[1, n // 2:] = 1e-3
        x[2] = x[2].abs()
        x[3] = x[3] * 1e-30
        grid = torch.tensor([0, .25, .5, .75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 6, 7], device=x.device)
        x[4] = grid.repeat(n // 16).to(x.dtype) * torch.where(torch.arange(n, device=x.device) % 3 == 0, -1, 1)
        x[5, ::2] = -0.0
    return x


def _inputs(module, kind, rows, gen, impl):
    from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin
    from sglang.kernels.ops.moe import inkling2_experts_sm90 as x90
    from bv_base import fake_quant2, fake_quant_sorted, swiglu_fq2
    device = module.w13_amax.device
    num_global = module.num_global_experts
    num_local = module.w13_weight.shape[0]
    start = module.ep_rank * num_local
    caps = (module.gate_cap, module.up_cap)
    hidden = module.output_sizes["w2"]
    width = module.output_sizes["w13"] // 2
    if kind in ("swq", "swq_k", "swq_sorted"):
        tokens = -(-rows // GATE_TOP_K)
        flat, plan, _ = _routing(tokens, num_global, start, num_local, gen, device)
        n = flat.numel()
        gam = torch.rand(n, generator=gen, device=device)
        x_amax = torch.rand(tokens, generator=gen, device=device) * 5 + 0.5
        scales = (x_amax, module.w13_amax, module.w13_outer_scale_denominator)
        if kind != "swq_sorted":
            acc = _specials((torch.randn((n, 2 * width), generator=gen, device=device) * 3).to(torch.bfloat16))
            want = marlin.swiglu_fake_quantize(acc, flat, gam, scales, start, num_local, GATE_TOP_K, caps)
            local = ((flat - start) >= 0) & ((flat - start) < num_local)
            def fnv_call(w, pdl):
                return swiglu_fake_quantize(acc, flat, gam, scales, start, num_local, GATE_TOP_K, caps, num_warps=w,
                                            pdl=pdl)
            def current():
                if kind == "swq":
                    return impl[0](acc, flat, gam, scales, start, num_local, GATE_TOP_K, caps)
                return swiglu_fq2.swiglu_fake_quantize(acc, flat, gam, scales, start, num_local, GATE_TOP_K, caps)
            return fnv_call, current, want, (local, local)
        lo, hi = int(plan.offsets[0]), int(plan.offsets[-1])
        src = plan.dst2src[lo:hi].long()
        acc_src = _specials((torch.randn((n, 2 * width), generator=gen, device=device) * 3).to(torch.bfloat16))
        want_y, want_a = marlin.swiglu_fake_quantize(acc_src, flat, gam, scales, start, num_local, GATE_TOP_K, caps)
        acc = torch.zeros((n, 2 * width), dtype=torch.bfloat16, device=device)
        acc[: hi - lo] = acc_src[src]
        want_sorted = torch.zeros((n, width), dtype=torch.bfloat16, device=device)
        want_sorted[: hi - lo] = want_y[src]
        rows_ok = torch.zeros(n, dtype=torch.bool, device=device)
        rows_ok[: hi - lo] = True
        amax_ok = torch.zeros(n, dtype=torch.bool, device=device)
        amax_ok[src] = True
        def fnv_call(w, pdl):
            return swiglu_sorted(acc, plan, flat, gam, scales, start, num_local, GATE_TOP_K, caps, num_warps=w)
        def current():
            return swiglu_fq2.swiglu_sorted(acc, plan, flat, gam, scales, start, num_local, GATE_TOP_K, caps)
        return fnv_call, current, (want_sorted, want_a), (rows_ok, amax_ok)
    x = _specials((torch.randn((rows, hidden), generator=gen, device=device) * 4).to(torch.bfloat16))
    want_y, want_a = x90.fake_quantize(x)
    if kind in ("fq", "fq_k"):
        def fnv_call(w, pdl):
            return fake_quantize(x, num_warps=w, pdl=pdl)
        def current():
            return impl[1](x) if kind == "fq" else fake_quant2.fake_quantize(x, num_warps=4)
        return fnv_call, current, (want_y, want_a), (None, None)
    flat, plan, src2dst = _routing(rows, num_global, start, num_local, gen, device)
    lo, hi = int(plan.offsets[0]), int(plan.offsets[-1])
    src = plan.dst2src[lo:hi].long()
    want_xs = torch.zeros((flat.numel(), hidden), dtype=torch.bfloat16, device=device)
    want_xs[: hi - lo] = want_y[src // GATE_TOP_K]
    rows_ok = torch.zeros(flat.numel(), dtype=torch.bool, device=device)
    rows_ok[: hi - lo] = True
    def fnv_call(w, pdl):
        return fake_quantize_sorted(x, plan, src2dst, num_warps=w)
    def current():
        return fake_quant_sorted.fake_quantize_sorted(x, plan, src2dst)
    return fnv_call, current, (want_xs, want_a), (rows_ok, None)


def _swq3_ok(module, gen, rows):
    from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin
    device, num_global, num_local = module.w13_amax.device, module.num_global_experts, module.w13_weight.shape[0]
    caps, width, tokens = (module.gate_cap, module.up_cap), module.output_sizes["w13"] // 2, -(-rows // GATE_TOP_K)
    flat, _, _ = _routing(tokens, num_global, module.ep_rank * num_local, num_local, gen, device)
    n = flat.numel()
    perm = torch.sort(flat.to(torch.int64), stable=True).indices
    off = torch.zeros(num_global + 1, dtype=torch.int32, device=device)
    off[1:] = torch.cumsum(torch.bincount(flat.to(torch.int64), minlength=num_global), 0).to(torch.int32)
    gam, x_amax = torch.rand(n, generator=gen, device=device), torch.rand(tokens, generator=gen, device=device) * 5 + 0.5
    acc_src = _specials((torch.randn((n, 2 * width), generator=gen, device=device) * 3).to(torch.bfloat16))
    cut = torch.minimum(torch.maximum(torch.tensor(n // 2, device=device, dtype=torch.int32), off[num_local - 8]), off[num_local + 8])
    forms = [(module.ep_rank * num_local, num_local, off[module.ep_rank * num_local: (module.ep_rank + 1) * num_local + 1].contiguous()),
             (0, num_local + 8, torch.minimum(off[: num_local + 9], cut).contiguous()), (num_local - 8, num_local + 8, torch.maximum(off[num_local - 8:], cut).contiguous())]
    for start, count, offsets in forms:
        w_amax = torch.rand(count, generator=gen, device=device) + 0.5
        scales = (x_amax, w_amax, module.w13_outer_scale_denominator)
        want_y, want_a = marlin.swiglu_fake_quantize(acc_src, flat, gam, scales, start, count, GATE_TOP_K, caps)
        lo, hi = int(offsets[0]), int(offsets[-1])
        src = perm[lo:hi]
        acc = torch.zeros((n, 2 * width), dtype=torch.bfloat16, device=device)
        acc[: hi - lo] = acc_src[src]
        plan = _Plan(None, offsets, perm.to(torch.int32))
        for _ in range(3):
            y, amax = torch.empty((n, width), dtype=torch.bfloat16, device=device).normal_(), torch.empty(n, dtype=torch.float32, device=device).normal_()
            swq3.launch(acc + 0, plan, flat, gam, scales, start, count, GATE_TOP_K, caps, y, amax)
            if not (torch.equal(_bits(y[: hi - lo]), _bits(want_y[src])) and torch.equal(_bits(amax[src]), _bits(want_a[src]))):
                return False
    return True


def _equal(got, want, masks):
    (gy, ga), (wy, wa) = got, want
    my, ma = masks
    if my is not None:
        if not bool(my.any()):
            raise ValueError("gate compared no rows")
        gy, wy = gy[my], wy[my]
    if ma is not None:
        if not bool(ma.any()):
            raise ValueError("gate compared no amax")
        ga, wa = ga[ma], wa[ma]
    return torch.equal(_bits(gy), _bits(wy)) and torch.equal(_bits(ga), _bits(wa))


def _graph_us(fn, reps, device):
    with torch.cuda.device(device):
        from bv_core import gbench as _gb  # r4st: the device's one check stream
        stream = _gb.stream(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            fn()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                for _ in range(reps):
                    fn()
            finally:
                graph.capture_end()
            graph.replay()
            times = []
            for _ in range(5):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(stream)
                graph.replay()
                b.record(stream)
                b.synchronize()
                times.append(a.elapsed_time(b) * 1000.0 / reps)
        torch.cuda.current_stream(device).wait_stream(stream)
        del graph
    return sorted(times)[2]


def prepare(module, *, pdl=False, impl=None):
    _S.choice, _S.gated = {}, {}
    if not FNV_ON:
        _say("FNV-C OFF: switch FNV_ON off")
        return
    if torch.cuda.is_current_stream_capturing():
        _say("FNV-C OFF: first call under CUDA-graph capture")
        return
    try:
        width, hidden = module.output_sizes["w13"] // 2, module.output_sizes["w2"]
        if not (supported(width) and supported(hidden)):
            raise ValueError("width not supported")
        if impl is None:
            raise ValueError("no current decode dispatch given")
        if (module.gate_cap, module.up_cap) != (4.0, 25.0):
            _say(f"FNV-C note: caps {module.gate_cap} / {module.up_cap} take div_rn (the proof covers 4 / 25 only)")
        device = module.w13_amax.device
        caps = (module.gate_cap, module.up_cap)
        gen = torch.Generator(device=device).manual_seed(SEED)
        flavours = (False, True) if pdl else (False,)
        choice, gated, column, lines, t0 = {}, {}, {}, [], time.monotonic()
        for kind, bands in BANDS.items():
            top_k = None if kind in ("fq", "fq_k") else GATE_TOP_K
            own_band = kind in OWN_KINDS
            for i, (lo, hi, bench, cands) in enumerate(bands):
                serve_pdl = bool(own_band and pdl)
                band_flavours = flavours if own_band else (False,)
                for rows in sorted({min(max(lo, 40), hi), bench}):
                    fnv_call, current, want, masks = _inputs(module, kind, rows, gen, impl)
                    if 0 in cands and not _swq3_ok(module, gen, rows):
                        cands = tuple(w for w in cands if w)
                        _say(f"SWQ3 at {rows} rows: differs from stock, or its repeats differ: not a candidate")
                    for w in cands:
                        for f in band_flavours:
                            if not _equal(fnv_call(w, f), want, masks):
                                raise ValueError(f"{kind} at {rows} rows, {w} warps, PDL {f} differs from stock")
                    if not _equal(current(), want, masks):
                        raise ValueError(f"{kind} at {rows} rows: the current kernel differs from stock (gate input)")
                gated[(kind, i)] = (width if kind.startswith("swq") else hidden, top_k, set(band_flavours), tuple(caps))
                fnv_call, current, want, masks = _inputs(module, kind, bench, gen, impl)
                reps = 32 if bench <= 512 else 4
                base = _graph_us(current, reps, device)
                times = {w: _graph_us(lambda w=w: fnv_call(w, serve_pdl), reps, device) for w in cands}
                best = min(times, key=times.get)
                if 0 in cands:
                    column[(kind, i)] = min((w for w in times if w), key=times.get)
                    a, b = times[column[(kind, i)]], times[0]
                    levlog.line("SWQ3", "timing", cases=[[[bench], round(a, 1), round(b, 1), best == 0]], failed="")
                    levlog.line("SWQ3", "verdict", ok=best == 0, bits=True, why=f"equal to stock's; {bench} expert-order rows: FNV-C / SWQ3 us {a:.1f} / {b:.1f}")
                take = base >= MIN_GAIN * times[best]
                if take:
                    choice[(kind, i)] = best
                lines.append(f"{kind} {lo}-{hi if hi < 1 << 60 else 'inf'} @ {bench}{' pdl' if serve_pdl else ''}: "
                             f"current {base:.1f} us, " + ", ".join(f"{w}w {t:.1f}" for w, t in times.items())
                             + (f" -> {best}w x{base / times[best]:.2f}" if take else " -> current"))
                del fnv_call, current, want, masks
        _S.gated, _S.column, _S.choice = gated, column, choice
        for line in lines:
            _say("FNV-C " + line)
        _say(f"FNV-C {'ON for ' + str(sorted(choice)) if choice else 'OFF (no band faster)'}: bit-equal to stock at "
             f"every band and flavour (values + amax, edge rows), {time.monotonic() - t0:.1f} s")
    except Exception as e:
        _S.choice, _S.gated = {}, {}
        _say(f"FNV-C OFF: {type(e).__name__}: {str(e)[:200]}")
    finally:
        torch.cuda.empty_cache()
