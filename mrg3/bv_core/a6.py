import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from bv_core import mxa

A6_ON = True
WIDTH, RANK = 2304, 64
EPS = 1e-6
INTERPRET = False
CFG = (
    (4096, dict(m=32, k=64, sw=4, ss=3, mm=32, bn=64, cols=576, mw=4, ms=3, m3=64, k3=32, w3=4, s3=3, mm3=16, bn3=64, cols3=576, mw3=4, ms3=2)),
    (12288, dict(m=16, k=64, sw=4, ss=3, mm=32, bn=64, cols=576, mw=4, ms=3, m3=64, k3=32, w3=4, s3=3, mm3=32, bn3=64, cols3=576, mw3=4, ms3=2)),
    (1 << 62, dict(m=32, k=64, sw=4, ss=3, mm=32, bn=64, cols=1152, mw=4, ms=3, m3=64, k3=32, w3=4, s3=3, mm3=32, bn3=64, cols3=2304, mw3=4, ms3=2)),
)
TOL = 6e-3
AN_ON = False


class _S:
    an_ok = None
    an_why = ""
    an = 0
    ok = None
    why = ""
    served = 0
    inline = 0


_EPS_C = tl.constexpr(1e-6)
_TWO_OVER_LN2 = tl.constexpr(2.8853900817779268)


@triton.jit
def _rsqrt(a, INTERP: tl.constexpr):
    if INTERP:
        return tl.rsqrt(a)
    else:
        return libdevice.rsqrt(a)


@triton.jit
def _bf16(a, INTERP: tl.constexpr):
    if INTERP:
        c = a * 65537.0
        return c - (c - a)
    else:
        return a.to(tl.bfloat16)


@triton.jit
def _bf16_in(b, INTERP: tl.constexpr):
    if INTERP:
        return b.to(tl.float32)
    else:
        return b


@triton.jit
def _coef(s0, s1, r0, r1):
    l0 = s0 * r0
    l1 = s1 * r1
    top = tl.maximum(l0, l1)
    e0 = tl.exp(l0 - top)
    e1 = tl.exp(l1 - top)
    inv = 1.0 / (e0 + e1)
    return e0 * r0 * inv, e1 * r1 * inv


@triton.jit(do_not_specialize=["T", "S", "eps"])
def _a6_side(X0, X1, Q, Down, Coef, P, SS, T, S, eps, NQ: tl.constexpr, W: tl.constexpr, R: tl.constexpr, BLOCK_M: tl.constexpr,
             BLOCK_K: tl.constexpr, STAGES: tl.constexpr, USE_PDL: tl.constexpr, INTERP: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    ok = rows < T
    okk = ok[:, None]
    ks = tl.arange(0, BLOCK_K)
    rank = tl.arange(0, R)
    at = rows[:, None].to(tl.int64) * W + ks[None, :]
    n0 = tl.zeros((BLOCK_M, BLOCK_K), tl.float32)
    n1 = tl.zeros((BLOCK_M, BLOCK_K), tl.float32)
    x01 = tl.zeros((BLOCK_M, BLOCK_K), tl.float32)
    a00 = tl.zeros((BLOCK_M, BLOCK_K), tl.float32)
    a01 = tl.zeros((BLOCK_M, BLOCK_K), tl.float32)
    if NQ == 3:
        a10 = tl.zeros((BLOCK_M, BLOCK_K), tl.float32)
        a11 = tl.zeros((BLOCK_M, BLOCK_K), tl.float32)
        a20 = tl.zeros((BLOCK_M, BLOCK_K), tl.float32)
        a21 = tl.zeros((BLOCK_M, BLOCK_K), tl.float32)
    for k in tl.range(0, W, BLOCK_K, num_stages=STAGES):
        x0 = tl.load(X0 + at + k, okk, other=0.0).to(tl.float32)
        x1 = tl.load(X1 + at + k, okk, other=0.0).to(tl.float32)
        n0 += x0 * x0
        n1 += x1 * x1
        x01 += x0 * x1
        q = tl.load(Q + k + ks)[None, :]
        a00 += q * x0
        a01 += q * x1
        if NQ == 3:
            q = tl.load(Q + W + k + ks)[None, :]
            a10 += q * x0
            a11 += q * x1
            q = tl.load(Q + 2 * W + k + ks)[None, :]
            a20 += q * x0
            a21 += q * x1
    n0s = tl.sum(n0, axis=1)
    n1s = tl.sum(n1, axis=1)
    x01s = tl.sum(x01, axis=1)
    r0 = tl.rsqrt(n0s * (1.0 / W) + eps)
    r1 = tl.rsqrt(n1s * (1.0 / W) + eps)
    c00, c01 = _coef(tl.sum(a00, axis=1), tl.sum(a01, axis=1), r0, r1)
    m0 = _rsqrt(tl.maximum(c00 * c00 * n0s + 2.0 * c00 * c01 * x01s + c01 * c01 * n1s, 0.0) * (1.0 / W) + _EPS_C, INTERP)[:, None]
    tl.store(Coef + rows.to(tl.int64) * 2, c00, ok)
    tl.store(Coef + rows.to(tl.int64) * 2 + 1, c01, ok)
    if NQ == 3:
        c10, c11 = _coef(tl.sum(a10, axis=1), tl.sum(a11, axis=1), r0, r1)
        c20, c21 = _coef(tl.sum(a20, axis=1), tl.sum(a21, axis=1), r0, r1)
        m1 = _rsqrt(tl.maximum(c10 * c10 * n0s + 2.0 * c10 * c11 * x01s + c11 * c11 * n1s, 0.0) * (1.0 / W) + _EPS_C, INTERP)[:, None]
        m2 = _rsqrt(tl.maximum(c20 * c20 * n0s + 2.0 * c20 * c21 * x01s + c21 * c21 * n1s, 0.0) * (1.0 / W) + _EPS_C, INTERP)[:, None]
        tl.store(Coef + (T + rows.to(tl.int64)) * 2, c10, ok)
        tl.store(Coef + (T + rows.to(tl.int64)) * 2 + 1, c11, ok)
        tl.store(Coef + (2 * T + rows.to(tl.int64)) * 2, c20, ok)
        tl.store(Coef + (2 * T + rows.to(tl.int64)) * 2 + 1, c21, ok)
    w0 = Down + W + rank[None, :] * (2 * W) + ks[:, None]
    p0 = tl.zeros((BLOCK_M, R), tl.float32)
    if NQ == 3:
        p1 = tl.zeros((BLOCK_M, R), tl.float32)
        p2 = tl.zeros((BLOCK_M, R), tl.float32)
    for k in tl.range(0, W, BLOCK_K, num_stages=STAGES):
        x0 = tl.load(X0 + at + k, okk, other=0.0).to(tl.float32)
        x1 = tl.load(X1 + at + k, okk, other=0.0).to(tl.float32)
        m = c00[:, None] * x0 + c01[:, None] * x1
        p0 = tl.dot(_bf16(m * m0, INTERP), _bf16_in(tl.load(w0 + k), INTERP), p0)
        if NQ == 3:
            m = c10[:, None] * x0 + c11[:, None] * x1
            p1 = tl.dot(_bf16(m * m1, INTERP), _bf16_in(tl.load(w0 + R * 2 * W + k), INTERP), p1)
            m = c20[:, None] * x0 + c21[:, None] * x1
            p2 = tl.dot(_bf16(m * m2, INTERP), _bf16_in(tl.load(w0 + 2 * R * 2 * W + k), INTERP), p2)
    z = rows.to(tl.int64)
    tl.store(P + (S * T + z)[:, None] * R + rank[None, :], p0, okk)
    if NQ == 3:
        tl.store(P + (3 * S * T + z)[:, None] * R + rank[None, :], p1, okk)
        tl.store(P + (5 * S * T + z)[:, None] * R + rank[None, :], p2, okk)


@triton.jit
def _tanh(x, INTERP: tl.constexpr):
    if INTERP:
        return 1.0 - 2.0 / (tl.exp2(x * 2.8853900817779268) + 1.0)
    else:
        return tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _blend(dest, message, forget, gain, INTERP: tl.constexpr):
    rf = tl.rsqrt(tl.exp2(forget * _TWO_OVER_LN2) + 1.0)
    rg = tl.rsqrt(tl.exp2(gain * _TWO_OVER_LN2) + 1.0)
    return message + 2.0 * ((rf * rf) * dest - (rg * rg) * message)


@triton.jit(do_not_specialize=["T", "DEST_STRIDE16", "eps"])
def _a6_mix(P, SS, Coef, Gain, Forget, Dest, X0, X1, Out, T, DEST_STRIDE16, eps, W: tl.constexpr, R: tl.constexpr, S: tl.constexpr,
            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, COLS: tl.constexpr, STAGES: tl.constexpr, USE_PDL: tl.constexpr,
            INTERP: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    m = tl.program_id(0).to(tl.int64)
    first = tl.program_id(1) * COLS
    rows = tl.program_id(2) * BLOCK_M + tl.arange(0, BLOCK_M)
    rank = tl.arange(0, R)
    row_ok = rows < T
    pd = tl.zeros((BLOCK_M, R), tl.float32)
    for s in tl.static_range(S):
        zd = ((m * 2) * S + s) * T + rows
        pd += tl.load(P + zd[:, None] * R + rank[None, :], row_ok[:, None], other=0.0)
    zm = ((m * 2 + 1) * S) * T + rows
    pm = tl.load(P + zm[:, None] * R + rank[None, :], row_ok[:, None], other=0.0)
    c0 = tl.load(Coef + (m * T + rows) * 2, row_ok, other=0.0)[:, None]
    c1 = tl.load(Coef + (m * T + rows) * 2 + 1, row_ok, other=0.0)[:, None]
    hidden = _bf16(pd + pm, INTERP)
    x_rows = rows[:, None].to(tl.int64) * W
    for start in tl.range(first, first + COLS, BLOCK_N, num_stages=STAGES):
        cols = start + tl.arange(0, BLOCK_N)
        offsets = x_rows + cols[None, :]
        dest = tl.load(Dest + m * DEST_STRIDE16 * 16 + offsets, row_ok[:, None], other=0.0)
        x0 = tl.load(X0 + offsets, row_ok[:, None], other=0.0)
        x1 = tl.load(X1 + offsets, row_ok[:, None], other=0.0)
        weights = m * (W * R) + cols[None, :] * R + rank[:, None]
        gain = tl.dot(hidden, _bf16_in(tl.load(Gain + weights), INTERP))
        forget = tl.dot(hidden, _bf16_in(tl.load(Forget + weights), INTERP))
        message = c0 * x0.to(tl.float32) + c1 * x1.to(tl.float32)
        tl.store(Out + m * T * W + offsets, _blend(dest, message, forget, gain, INTERP), row_ok[:, None])


@triton.jit
def _hidden(P, SS, m, T, rows, rank, eps, W: tl.constexpr, R: tl.constexpr, S: tl.constexpr, BLOCK_M: tl.constexpr, INTERP: tl.constexpr):
    ok = rows < T
    pd = tl.zeros((BLOCK_M, R), tl.float32)
    for s in tl.static_range(S):
        zd = ((m * 2) * S + s) * T + rows.to(tl.int64)
        pd += tl.load(P + zd[:, None] * R + rank[None, :], ok[:, None], other=0.0)
    zm = ((m * 2 + 1) * S) * T + rows.to(tl.int64)
    pm = tl.load(P + zm[:, None] * R + rank[None, :], ok[:, None], other=0.0)
    return _bf16(pd + pm, INTERP)


@triton.jit(do_not_specialize=["T", "DEST_STRIDE16", "eps"])
def _a6_mix3(P, SS, Coef, Gain, Forget, Dest, X0, X1, Out, T, DEST_STRIDE16, eps, W: tl.constexpr, R: tl.constexpr, S: tl.constexpr,
             SHARED: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, COLS: tl.constexpr, STAGES: tl.constexpr,
             USE_PDL: tl.constexpr, INTERP: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    first = tl.program_id(0) * COLS
    rows = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    rank = tl.arange(0, R)
    ok = rows < T
    okk = ok[:, None]
    h0 = _hidden(P, SS, 0, T, rows, rank, eps, W, R, S, BLOCK_M, INTERP)
    h1 = _hidden(P, SS, 1, T, rows, rank, eps, W, R, S, BLOCK_M, INTERP)
    h2 = _hidden(P, SS, 2, T, rows, rank, eps, W, R, S, BLOCK_M, INTERP)
    z = rows.to(tl.int64)
    c00 = tl.load(Coef + z * 2, ok, other=0.0)[:, None]
    c01 = tl.load(Coef + z * 2 + 1, ok, other=0.0)[:, None]
    c10 = tl.load(Coef + (T + z) * 2, ok, other=0.0)[:, None]
    c11 = tl.load(Coef + (T + z) * 2 + 1, ok, other=0.0)[:, None]
    c20 = tl.load(Coef + (2 * T + z) * 2, ok, other=0.0)[:, None]
    c21 = tl.load(Coef + (2 * T + z) * 2 + 1, ok, other=0.0)[:, None]
    x_rows = z[:, None] * W
    size = T.to(tl.int64) * W
    stride = DEST_STRIDE16.to(tl.int64) * 16
    for start in tl.range(first, first + COLS, BLOCK_N, num_stages=STAGES):
        cols = start + tl.arange(0, BLOCK_N)
        offsets = x_rows + cols[None, :]
        weights = cols[None, :] * R + rank[:, None]
        x0 = tl.load(X0 + offsets, okk, other=0.0).to(tl.float32)
        x1 = tl.load(X1 + offsets, okk, other=0.0).to(tl.float32)
        dest = tl.load(Dest + offsets, okk, other=0.0)
        gain = tl.dot(h0, _bf16_in(tl.load(Gain + weights), INTERP))
        forget = tl.dot(h0, _bf16_in(tl.load(Forget + weights), INTERP))
        tl.store(Out + offsets, _blend(dest, c00 * x0 + c01 * x1, forget, gain, INTERP), okk)
        if not SHARED:
            dest = tl.load(Dest + stride + offsets, okk, other=0.0)
        gain = tl.dot(h1, _bf16_in(tl.load(Gain + W * R + weights), INTERP))
        forget = tl.dot(h1, _bf16_in(tl.load(Forget + W * R + weights), INTERP))
        tl.store(Out + size + offsets, _blend(dest, c10 * x0 + c11 * x1, forget, gain, INTERP), okk)
        if not SHARED:
            dest = tl.load(Dest + 2 * stride + offsets, okk, other=0.0)
        gain = tl.dot(h2, _bf16_in(tl.load(Gain + 2 * W * R + weights), INTERP))
        forget = tl.dot(h2, _bf16_in(tl.load(Forget + 2 * W * R + weights), INTERP))
        tl.store(Out + 2 * size + offsets, _blend(dest, c20 * x0 + c21 * x1, forget, gain, INTERP), okk)


@triton.jit(do_not_specialize=["T", "DEST_STRIDE16", "eps", "neps"])
def _a6_mixn(P, SS, Coef, Gain, Forget, Dest, X0, X1, W0, W1, W2, Out, T, DEST_STRIDE16, eps, neps, NQ: tl.constexpr, W: tl.constexpr,
             R: tl.constexpr, S: tl.constexpr, SHARED: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, STAGES: tl.constexpr,
             BLOCK_P: tl.constexpr, USE_PDL: tl.constexpr, INTERP: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rank = tl.arange(0, R)
    ok = rows < T
    okk = ok[:, None]
    z = rows.to(tl.int64)
    h0 = _hidden(P, SS, 0, T, rows, rank, eps, W, R, S, BLOCK_M, INTERP)
    c00 = tl.load(Coef + z * 2, ok, other=0.0)[:, None]
    c01 = tl.load(Coef + z * 2 + 1, ok, other=0.0)[:, None]
    s0 = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    if NQ == 3:
        h1 = _hidden(P, SS, 1, T, rows, rank, eps, W, R, S, BLOCK_M, INTERP)
        h2 = _hidden(P, SS, 2, T, rows, rank, eps, W, R, S, BLOCK_M, INTERP)
        c10 = tl.load(Coef + (T + z) * 2, ok, other=0.0)[:, None]
        c11 = tl.load(Coef + (T + z) * 2 + 1, ok, other=0.0)[:, None]
        c20 = tl.load(Coef + (2 * T + z) * 2, ok, other=0.0)[:, None]
        c21 = tl.load(Coef + (2 * T + z) * 2 + 1, ok, other=0.0)[:, None]
        s1 = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        s2 = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    x_rows = z[:, None] * W
    size = T.to(tl.int64) * W
    stride = DEST_STRIDE16.to(tl.int64) * 16
    for start in tl.range(0, W, BLOCK_N, num_stages=STAGES):
        cols = start + tl.arange(0, BLOCK_N)
        offsets = x_rows + cols[None, :]
        weights = cols[None, :] * R + rank[:, None]
        x0 = tl.load(X0 + offsets, okk, other=0.0).to(tl.float32)
        x1 = tl.load(X1 + offsets, okk, other=0.0).to(tl.float32)
        dest = tl.load(Dest + offsets, okk, other=0.0)
        gain = tl.dot(h0, _bf16_in(tl.load(Gain + weights), INTERP))
        forget = tl.dot(h0, _bf16_in(tl.load(Forget + weights), INTERP))
        y = _blend(dest, c00 * x0 + c01 * x1, forget, gain, INTERP)
        s0 += y * y
        tl.store(Out + offsets, y.to(tl.bfloat16), okk)
        if NQ == 3:
            if not SHARED:
                dest = tl.load(Dest + stride + offsets, okk, other=0.0)
            gain = tl.dot(h1, _bf16_in(tl.load(Gain + W * R + weights), INTERP))
            forget = tl.dot(h1, _bf16_in(tl.load(Forget + W * R + weights), INTERP))
            y = _blend(dest, c10 * x0 + c11 * x1, forget, gain, INTERP)
            s1 += y * y
            tl.store(Out + size + offsets, y.to(tl.bfloat16), okk)
            if not SHARED:
                dest = tl.load(Dest + 2 * stride + offsets, okk, other=0.0)
            gain = tl.dot(h2, _bf16_in(tl.load(Gain + 2 * W * R + weights), INTERP))
            forget = tl.dot(h2, _bf16_in(tl.load(Forget + 2 * W * R + weights), INTERP))
            y = _blend(dest, c20 * x0 + c21 * x1, forget, gain, INTERP)
            s2 += y * y
            tl.store(Out + 2 * size + offsets, y.to(tl.bfloat16), okk)
    n0 = tl.rsqrt(tl.sum(s0, axis=1) * (1.0 / W) + neps)[:, None]
    if NQ == 3:
        n1 = tl.rsqrt(tl.sum(s1, axis=1) * (1.0 / W) + neps)[:, None]
        n2 = tl.rsqrt(tl.sum(s2, axis=1) * (1.0 / W) + neps)[:, None]
    tl.debug_barrier()
    for start in range(0, W, BLOCK_P):
        cols = start + tl.arange(0, BLOCK_P)
        cok = (cols < W)[None, :] & okk
        offsets = x_rows + cols[None, :]
        w = tl.load(W0 + cols, cols < W, other=0.0).to(tl.float32)[None, :]
        y = tl.load(Out + offsets, cok, other=0.0).to(tl.float32)
        tl.store(Out + offsets, (y * n0 * w).to(tl.bfloat16), cok)
        if NQ == 3:
            w = tl.load(W1 + cols, cols < W, other=0.0).to(tl.float32)[None, :]
            y = tl.load(Out + size + offsets, cok, other=0.0).to(tl.float32)
            tl.store(Out + size + offsets, (y * n1 * w).to(tl.bfloat16), cok)
            w = tl.load(W2 + cols, cols < W, other=0.0).to(tl.float32)[None, :]
            y = tl.load(Out + 2 * size + offsets, cok, other=0.0).to(tl.float32)
            tl.store(Out + 2 * size + offsets, (y * n2 * w).to(tl.bfloat16), cok)


def cfg(tokens):
    return next(c for top, c in CFG if tokens <= top)


def fits(bank, rows, queries, down):
    b = bank.blocks
    return (A6_ON and _S.ok is True and len(b) == 2 and all(x.dtype == torch.bfloat16 and x.is_contiguous() and tuple(x.shape) == (rows, WIDTH)
            and x.data_ptr() % 16 == 0 for x in b) and queries.dtype == torch.float32 and queries.is_contiguous()
            and queries.shape[0] in (1, 3) and down.shape[0] == queries.shape[0])


def buffers(num, split, tokens, device):
    return (torch.empty((num, 2, split, tokens, RANK), dtype=torch.float32, device=device),
            torch.empty((num, 2, split, tokens), dtype=torch.float32, device=device),
            torch.empty((num, tokens, 2), dtype=torch.float32, device=device))


def side(blocks, queries, down, p, ss, coef, split, pdl, c=None):
    tokens = blocks[0].shape[0]
    c = cfg(tokens) if c is None else c
    c = mxa.side_cfg(tokens, queries.shape[0], c)
    _a6_side[(triton.cdiv(tokens, c["m"]),)](
        blocks[0], blocks[1], queries, down, coef, p, ss, tokens, split, EPS, queries.shape[0], WIDTH, RANK, c["m"], c["k"], c.get("ss", 1), pdl, INTERPRET,
        num_warps=c["sw"], num_stages=c.get("ss", 1), enable_fp_fusion=True, **({"launch_pdl": True} if pdl else {}))


def mix3(dest, ds, blocks, gain, forget, p, ss, coef, split, pdl, c=None):
    tokens = coef.shape[1]
    c = cfg(tokens) if c is None else c
    out = torch.empty((3, tokens, WIDTH), dtype=torch.float32, device=dest.device)
    _a6_mix3[(triton.cdiv(WIDTH, c["cols3"]), triton.cdiv(tokens, c["mm3"]))](
        p, ss, coef, gain, forget, dest, blocks[0], blocks[1], out, tokens, ds, EPS, WIDTH, RANK, split, ds == 0, c["mm3"], c["bn3"],
        c["cols3"], c["ms3"], pdl, INTERPRET, num_warps=c["mw3"], num_stages=c["ms3"], enable_fp_fusion=True,
        **({"launch_pdl": True} if pdl else {}))
    return out


def norms_fit(norms):
    return all(getattr(n, "pre_weight", 0) is None and isinstance(n.weight, torch.Tensor) and n.weight.shape == (WIDTH,) and n.weight.is_contiguous()
               and n.weight.dtype in (torch.float32, torch.bfloat16) and n.output_dtype is torch.bfloat16 and n.eps == norms[0].eps
               and n.weight.dtype == norms[0].weight.dtype for n in norms)


def mixn(dest, ds, blocks, gain, forget, p, ss, coef, split, pdl, norms, c=None):
    num, tokens = coef.shape[0], coef.shape[1]
    c = cfgn(tokens, num) if c is None else c
    w = [n.weight for n in norms]
    out = torch.empty((num, tokens, WIDTH), dtype=torch.bfloat16, device=dest.device)
    _a6_mixn[(triton.cdiv(tokens, c["m"]),)](
        p, ss, coef, gain, forget, dest, blocks[0], blocks[1], w[0], w[len(w) // 2], w[-1], out, tokens, ds, EPS, norms[0].eps, num, WIDTH, RANK,
        split, ds == 0, c["m"], c["n"], c["s"], c["p"], pdl, INTERPRET, num_warps=c["w"], num_stages=c["s"], enable_fp_fusion=True,
        **({"launch_pdl": True} if pdl else {}))
    return out


CFGN = (
    (12288, dict(m=16, n=64, s=2, p=256, w=4), dict(m=16, n=128, s=2, p=256, w=4)),
    (1 << 62, dict(m=32, n=64, s=2, p=256, w=4), dict(m=32, n=64, s=3, p=256, w=4)),
)
AN_MIN = 4097


def cfgn(tokens, num):
    return next(c for top, c3, c1 in CFGN if tokens <= top for c in ((c3,) if num == 3 else (c1,)))


def mix(dest, ds, blocks, gain, forget, p, ss, coef, split, pdl, c=None):
    num, tokens = coef.shape[0], coef.shape[1]
    c = cfg(tokens) if c is None else c
    out = torch.empty((num, tokens, WIDTH), dtype=torch.float32, device=dest.device)
    _a6_mix[(num, triton.cdiv(WIDTH, c["cols"]), triton.cdiv(tokens, c["mm"]))](
        p, ss, coef, gain, forget, dest, blocks[0], blocks[1], out, tokens, ds, EPS, WIDTH, RANK, split, c["mm"], c["bn"], c["cols"],
        c["ms"], pdl, INTERPRET, num_warps=c["mw"], num_stages=c["ms"], enable_fp_fusion=True, **({"launch_pdl": True} if pdl else {}))
    return out
