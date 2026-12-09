import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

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
def _capped_swiglu(gate, up, gamma, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr, INTERP: tl.constexpr):
    sigmoid = _sigmoid(gate, INTERP)
    if GATE_CAP > 0:
        gate = GATE_CAP * _tanh(tl.div_rn(gate, GATE_CAP), INTERP)
    if UP_CAP > 0:
        up = UP_CAP * _tanh(tl.div_rn(up, UP_CAP), INTERP)
    return ((gate * sigmoid) * up) * gamma


@triton.jit
def _e2m1_round(x):
    a = tl.abs(x)
    r = tl.where(a <= 0.25, 0.0, tl.where(a < 0.75, 0.5, tl.where(a <= 1.25, 1.0, tl.where(
        a < 1.75, 1.5, tl.where(a <= 2.5, 2.0, tl.where(a < 3.5, 3.0, tl.where(a <= 5.0, 4.0, 6.0)))))))
    return tl.where(x < 0, -r, r)


@triton.jit
def _block_error(x, reconstructed):
    groups: tl.constexpr = x.shape[0]
    error = tl.abs(reconstructed - x)
    for width in tl.static_range(3, -1, -1):
        pairs = tl.reshape(error, (groups, 1 << width, 2))
        low, high = tl.split(pairs)
        error = low + high
    return tl.reshape(error, (groups,))


@triton.jit
def _nvfp4_values(x, amax):
    encoder_scale = tl.minimum(tl.div_rn(1536.0, amax), 3.4028234663852886e38)
    decoder_scale = tl.div_rn(1.0, encoder_scale)
    outer_scale = amax * (1.0 / 1536.0)
    block_max = tl.max(tl.abs(x), 1)
    scale6 = tl.minimum(block_max * (encoder_scale * (1.0 / 6.0)), 448.0)
    scale4 = tl.minimum(block_max * (encoder_scale * 0.25), 448.0)
    scale6 = scale6.to(tl.float8e4nv).to(tl.float32)
    scale4 = scale4.to(tl.float8e4nv).to(tl.float32)
    inverse6 = tl.minimum(tl.div_rn(1.0, scale6 * decoder_scale), 3.4028234663852886e38)
    inverse4 = tl.minimum(tl.div_rn(1.0, scale4 * decoder_scale), 3.4028234663852886e38)
    rounded6 = _e2m1_round(x * inverse6[:, None])
    rounded4 = _e2m1_round(x * inverse4[:, None])
    reconstructed6 = rounded6 * scale6[:, None]
    reconstructed4 = rounded4 * scale4[:, None]
    error6 = _block_error(x, reconstructed6 * outer_scale)
    error4 = _block_error(x, reconstructed4 * outer_scale)
    choose4 = error4 < error6
    return tl.where(choose4[:, None], reconstructed4, reconstructed6)


@triton.jit
def _scaled_swiglu(X, row, cols, mask, scale, gamma, N: tl.constexpr, GATE_CAP: tl.constexpr,
                   UP_CAP: tl.constexpr, INTERP: tl.constexpr):
    gate = tl.load(X + row * 2 * N + 2 * cols, mask, other=0)
    up = tl.load(X + row * 2 * N + 2 * cols + 1, mask, other=0)
    gate = (gate * scale).to(tl.bfloat16).to(tl.float32)
    up = (up * scale).to(tl.bfloat16).to(tl.float32)
    y = _capped_swiglu(gate, up, gamma, GATE_CAP, UP_CAP, INTERP)
    return y.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _swq_rows(X, Ids, Gammas, XAmax, WAmax, WDenominator, Y, YAmax, start, num_local,
              TOP_K: tl.constexpr, N: tl.constexpr, BA: tl.constexpr, BB: tl.constexpr,
              GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr, INTERP: tl.constexpr, USE_PDL: tl.constexpr = False):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0).to(tl.int64)
    expert = tl.load(Ids + row) - start
    if (expert < 0) | (expert >= num_local):
        return
    denominator = 1536.0 * tl.load(WDenominator)
    scale = (tl.load(XAmax + row // TOP_K) * tl.load(WAmax + expert)) * _rcp_rn(denominator, INTERP)
    gamma = tl.load(Gammas + row)
    ca = tl.arange(0, BA)
    ya = _scaled_swiglu(X, row, ca, ca < N, scale, gamma, N, GATE_CAP, UP_CAP, INTERP)
    if BB > 0:
        cb = BA + tl.arange(0, BB)
        yb = _scaled_swiglu(X, row, cb, cb < N, scale, gamma, N, GATE_CAP, UP_CAP, INTERP)
        amax = tl.maximum(tl.max(tl.abs(ya), 0), tl.max(tl.abs(yb), 0))
        tl.store(YAmax + row, amax)
        qa = tl.reshape(_nvfp4_values(tl.reshape(ya, (BA // 16, 16)), amax), (BA,))
        tl.store(Y + row * N + ca, qa.to(tl.bfloat16), ca < N)
        qb = tl.reshape(_nvfp4_values(tl.reshape(yb, (BB // 16, 16)), amax), (BB,))
        tl.store(Y + row * N + cb, qb.to(tl.bfloat16), cb < N)
    else:
        amax = tl.max(tl.abs(ya), 0)
        tl.store(YAmax + row, amax)
        qa = tl.reshape(_nvfp4_values(tl.reshape(ya, (BA // 16, 16)), amax), (BA,))
        tl.store(Y + row * N + ca, qa.to(tl.bfloat16), ca < N)


@triton.jit
def _fq_rows(X, Y, Amax, XS, K: tl.constexpr, BA: tl.constexpr, BB: tl.constexpr, USE_PDL: tl.constexpr = False):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0).to(tl.int64)
    ca = tl.arange(0, BA)
    xa = tl.load(X + row * XS + ca, ca < K, other=0).to(tl.float32)
    if BB > 0:
        cb = BA + tl.arange(0, BB)
        xb = tl.load(X + row * XS + cb, cb < K, other=0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(xa), 0), tl.max(tl.abs(xb), 0))
        tl.store(Amax + row, amax)
        ya = tl.reshape(_nvfp4_values(tl.reshape(xa, (BA // 16, 16)), amax), (BA,))
        tl.store(Y + row * K + ca, ya.to(Y.dtype.element_ty), ca < K)
        yb = tl.reshape(_nvfp4_values(tl.reshape(xb, (BB // 16, 16)), amax), (BB,))
        tl.store(Y + row * K + cb, yb.to(Y.dtype.element_ty), cb < K)
    else:
        amax = tl.max(tl.abs(xa), 0)
        tl.store(Amax + row, amax)
        ya = tl.reshape(_nvfp4_values(tl.reshape(xa, (BA // 16, 16)), amax), (BA,))
        tl.store(Y + row * K + ca, ya.to(Y.dtype.element_ty), ca < K)


@triton.jit
def _fq_scatter_rows(X, Y, Ids, Inv, AmaxS, XS, start, num_local, K: tl.constexpr, BA: tl.constexpr,
                     BB: tl.constexpr, TOP_K: tl.constexpr, USE_PDL: tl.constexpr = False):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0).to(tl.int64)
    ca = tl.arange(0, BA)
    xa = tl.load(X + row * XS + ca, ca < K, other=0).to(tl.float32)
    if BB > 0:
        cb = BA + tl.arange(0, BB)
        xb = tl.load(X + row * XS + cb, cb < K, other=0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(xa), 0), tl.max(tl.abs(xb), 0))
        ya = tl.reshape(_nvfp4_values(tl.reshape(xa, (BA // 16, 16)), amax), (BA,)).to(Y.dtype.element_ty)
        yb = tl.reshape(_nvfp4_values(tl.reshape(xb, (BB // 16, 16)), amax), (BB,)).to(Y.dtype.element_ty)
    else:
        amax = tl.max(tl.abs(xa), 0)
        ya = tl.reshape(_nvfp4_values(tl.reshape(xa, (BA // 16, 16)), amax), (BA,)).to(Y.dtype.element_ty)
    for kk in tl.static_range(TOP_K):
        src = row * TOP_K + kk
        expert = tl.load(Ids + src) - start
        local = (expert >= 0) & (expert < num_local)
        dst = tl.load(Inv + src, mask=local, other=0).to(tl.int64)
        bound = tl.where(local, K, 0)
        tl.store(Y + dst * K + ca, ya, ca < bound)
        if BB > 0:
            tl.store(Y + dst * K + cb, yb, cb < bound)
        tl.store(AmaxS + dst, amax, mask=local)


def fake_quantize_scatter(x, ids, inv, start, num_local, top_k, out, amax_sorted, num_warps=4, pdl=False):
    rows, width = x.shape
    if x.stride(1) != 1:
        raise ValueError("rows must be unit-stride")
    if rows:
        ba, bb = pieces(width)
        _fq_scatter_rows[(rows,)](x, out, ids, inv, amax_sorted, x.stride(0), start, num_local, width, ba, bb, top_k,
                                  bool(pdl), num_warps=num_warps, enable_fp_fusion=False, **launch_opts(pdl))
    return out, amax_sorted


def launch_opts(pdl):
    return {"launch_pdl": True} if pdl else {}


def fake_quantize(x, num_warps=4, pdl=False):
    rows, width = x.shape
    if x.stride(1) != 1:
        raise ValueError("rows must be unit-stride")
    y = torch.empty((rows, width), dtype=torch.bfloat16, device=x.device)
    amax = torch.empty(rows, dtype=torch.float32, device=x.device)
    if rows:
        ba, bb = pieces(width)
        _fq_rows[(rows,)](x, y, amax, x.stride(0), width, ba, bb, bool(pdl), num_warps=num_warps,
                          enable_fp_fusion=False, **launch_opts(pdl))
    return y, amax


def pieces(width):
    ba = 1 << (width.bit_length() - 1)
    rest = width - ba
    return ba, (0 if rest == 0 else triton.next_power_of_2(rest))


def supported(width):
    ba, bb = pieces(width)
    return width % 16 == 0 and ba >= 16 and (bb == 0 or bb >= 16) and ba + bb <= 4096


def swiglu_fake_quantize(acc, ids, gammas, scales, start, num_local, top_k, caps, num_warps=4, pdl=False):
    rows, width = acc.shape[0], acc.shape[1] // 2
    y = torch.empty((rows, width), dtype=torch.bfloat16, device=acc.device)
    amax = torch.empty(rows, dtype=torch.float32, device=acc.device)
    if not rows:
        return y, amax
    x_amax, w_amax, w_denominator = scales
    ba, bb = pieces(width)
    _swq_rows[(rows,)](acc, ids, gammas, x_amax, w_amax, w_denominator, y, amax, start, num_local,
                       top_k, width, ba, bb, *caps, INTERPRET, bool(pdl), num_warps=num_warps,
                       enable_fp_fusion=False, **launch_opts(pdl))
    return y, amax
