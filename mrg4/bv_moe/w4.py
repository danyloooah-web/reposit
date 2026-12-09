import torch
import triton
import triton.language as tl

W4_ON = True
W4_MIN, W4_MAX = 1152, 3583
CFG = dict(m=128, n=128, k=64, warps=4, stages=3)
LOW_ON = True
LOW, LOW_BLOCK, CFG_LOW = 576, 32, dict(m=64, n=128, k=64, warps=4, stages=3)
SWAP, DECODE = 0, 0
INTERPRET = False


class _S:
    verdict = {}
    served = 0
    stock = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_w4] {msg}", flush=True)


@triton.jit
def _bf16_pair(x, J: tl.constexpr):
    if J == 0:
        sign = x << 12
        mag = x << 6
    elif J == 1:
        sign = x << 8
        mag = x << 2
    elif J == 2:
        sign = x << 4
        mag = x >> 2
    else:
        sign = x
        mag = x >> 6
    return (sign & -2147450880) | (mag & 0x01C001C0)


@triton.jit
def _f16_pair(x, J: tl.constexpr):
    y = x >> (4 * J)
    return ((y & 0x00080008) << 12) | ((y & 0x00070007) << 9)


@triton.jit
def _scale_pair(b, DECODE: tl.constexpr):
    if DECODE == 0:
        return tl.where(b != 0, ((b << 4) + 0x7000) * 0x10001, 0)
    else:
        s = (b << 7) & 0xFFFF
        return s | (s << 16)


@triton.jit
def _f16(x):
    return x.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _mul(p, s, DECODE: tl.constexpr, ASM: tl.constexpr):
    if ASM:
        if DECODE == 0:
            return tl.inline_asm_elementwise("mul.rn.bf16x2 $0, $1, $2;", "=r,r,r", [p, s], dtype=tl.int32,
                                             is_pure=True, pack=1)
        else:
            return tl.inline_asm_elementwise(
                "{ .reg .b32 t; .reg .b16 lo, hi; .reg .f32 f0, f1; mul.rn.f16x2 t, $1, $2; mov.b32 {lo, hi}, t; "
                "cvt.f32.f16 f0, lo; cvt.f32.f16 f1, hi; cvt.rn.bf16x2.f32 $0, f1, f0; }",
                "=r,r,r", [p, s], dtype=tl.int32, is_pure=True, pack=1)
    else:
        if DECODE == 0:
            lo = (p << 16).to(tl.float32, bitcast=True) * (s << 16).to(tl.float32, bitcast=True)
            hi = (p & -65536).to(tl.float32, bitcast=True) * (s & -65536).to(tl.float32, bitcast=True)
        else:
            lo = _f16(p) * _f16(s)
            hi = _f16(p >> 16) * _f16(s >> 16)
        return (hi.to(tl.int32, bitcast=True) & -65536) | ((lo.to(tl.int32, bitcast=True) >> 16) & 0xFFFF)


@triton.jit
def _word_offs(N: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    tw = tl.arange(0, BLOCK_N // 16)[:, None, None, None]
    th = tl.arange(0, 8)[None, :, None, None]
    r = tl.arange(0, BLOCK_K // 16)[None, None, :, None]
    tq = tl.arange(0, 4)[None, None, None, :]
    return r * (2 * N) + 128 * (tw // 4) + 16 * th + 4 * tq + (tw % 4)


@triton.jit
def _scale_offs(N: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    t = tl.arange(0, BLOCK_N // 64)[:, None, None, None]
    a = tl.arange(0, 2)[None, :, None, None]
    th = tl.arange(0, 8)[None, None, :, None]
    r = tl.arange(0, BLOCK_K // 16)[None, None, None, :]
    return r * (N // 4) + 16 * t + 2 * th + a


@triton.jit
def _decode(words, sw, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, DECODE: tl.constexpr, ASM: tl.constexpr):
    s_lo = tl.reshape(tl.permute(tl.join(sw & 0xFF, (sw >> 8) & 0xFF), (0, 1, 4, 2, 3)),
                      (BLOCK_N // 16, 8, BLOCK_K // 16))
    s_hi = tl.reshape(tl.permute(tl.join((sw >> 16) & 0xFF, (sw >> 24) & 0xFF), (0, 1, 4, 2, 3)),
                      (BLOCK_N // 16, 8, BLOCK_K // 16))
    s0 = tl.broadcast_to(tl.expand_dims(_scale_pair(s_lo, DECODE), 3), (BLOCK_N // 16, 8, BLOCK_K // 16, 4))
    s1 = tl.broadcast_to(tl.expand_dims(_scale_pair(s_hi, DECODE), 3), (BLOCK_N // 16, 8, BLOCK_K // 16, 4))
    if DECODE == 0:
        q0 = _mul(_bf16_pair(words, 0), s0, DECODE, ASM)
        q1 = _mul(_bf16_pair(words, 1), s0, DECODE, ASM)
        q2 = _mul(_bf16_pair(words, 2), s1, DECODE, ASM)
        q3 = _mul(_bf16_pair(words, 3), s1, DECODE, ASM)
    else:
        q0 = _mul(_f16_pair(words, 0), s0, DECODE, ASM)
        q1 = _mul(_f16_pair(words, 1), s0, DECODE, ASM)
        q2 = _mul(_f16_pair(words, 2), s1, DECODE, ASM)
        q3 = _mul(_f16_pair(words, 3), s1, DECODE, ASM)
    q = tl.join(tl.join(q0, q1), tl.join(q2, q3))
    q = tl.reshape(tl.permute(q, (0, 5, 1, 2, 4, 3)), (BLOCK_N, BLOCK_K // 2))
    lo = q.to(tl.int16).to(tl.bfloat16, bitcast=True)
    hi = (q >> 16).to(tl.int16).to(tl.bfloat16, bitcast=True)
    return tl.reshape(tl.join(lo, hi), (BLOCK_N, BLOCK_K))


@triton.jit
def _dot(a, b, acc, ASM: tl.constexpr):
    if ASM:
        return tl.dot(a, b, acc)
    else:
        return tl.dot(a.to(tl.float32), b.to(tl.float32), acc)


@triton.jit
def _round_bf16(v, ASM: tl.constexpr):
    if ASM:
        return v.to(tl.bfloat16)
    else:
        b = v.to(tl.int32, bitcast=True)
        return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).to(tl.int16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _w4a16_kernel(X, Words, SWords, Out, Offsets, Dst2src, top_k,
                  E: tl.constexpr, E_POW2: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SWAP: tl.constexpr,
                  DECODE: tl.constexpr, ASM: tl.constexpr, GATHER: tl.constexpr, SCATTER: tl.constexpr):
    nb = tl.program_id(0)
    ex = tl.arange(0, E_POW2)
    lo_e = tl.load(Offsets + ex, mask=ex < E, other=0)
    hi_e = tl.load(Offsets + ex + 1, mask=ex < E, other=0)
    tiles_e = (hi_e - lo_e + BLOCK_M - 1) // BLOCK_M
    ends = tl.cumsum(tiles_e, 0)
    first = tl.load(Offsets)
    w_offs = _word_offs(N, BLOCK_N, BLOCK_K) + nb * (2 * BLOCK_N)
    s_offs = _scale_offs(N, BLOCK_N, BLOCK_K) + nb * (BLOCK_N // 4)
    kk = tl.arange(0, BLOCK_K)
    nn = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    for tile in range(tl.program_id(1), tl.sum(tiles_e, 0), tl.num_programs(1)):
        e = tl.sum((ends <= tile).to(tl.int32), 0)
        sel = ex == e
        row_end = tl.sum(tl.where(sel, hi_e, 0), 0) - first
        row0 = (tl.sum(tl.where(sel, lo_e, 0), 0) - first
                + (tile - tl.sum(tl.where(sel, ends - tiles_e, 0), 0)) * BLOCK_M)
        m = row0 + tl.arange(0, BLOCK_M)
        mc = tl.minimum(m, row_end - 1)
        if GATHER:
            xrow = tl.load(Dst2src + first + mc) // top_k
        else:
            xrow = mc
        x_ptr = X + xrow.to(tl.int64)[:, None] * K + kk[None, :]
        w_ptr = Words + e.to(tl.int64) * ((K // 16) * 2 * N) + w_offs
        s_ptr = SWords + e.to(tl.int64) * ((K // 16) * (N // 4)) + s_offs
        if SWAP:
            acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        else:
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(0, K // BLOCK_K):
            x = tl.load(x_ptr)
            w = _decode(tl.load(w_ptr), tl.load(s_ptr), BLOCK_N, BLOCK_K, DECODE, ASM)
            if SWAP:
                acc = _dot(w, tl.trans(x), acc, ASM)
            else:
                acc = _dot(x, tl.trans(w), acc, ASM)
            x_ptr += BLOCK_K
            w_ptr += (BLOCK_K // 16) * (2 * N)
            s_ptr += (BLOCK_K // 16) * (N // 4)
        if SWAP:
            res = tl.trans(acc)
        else:
            res = acc
        res = _round_bf16(res * 128.0, ASM)
        if SCATTER:
            orow = tl.load(Dst2src + first + mc)
        else:
            orow = m
        tl.store(Out + orow.to(tl.int64)[:, None] * N + nn[None, :], res, mask=(m < row_end)[:, None])


class Plan:
    __slots__ = ("counts", "offsets", "dst2src", "rows", "tokens", "stock_route", "_stock")

    def __init__(self, counts, offsets, dst2src, rows, tokens, stock_route):
        self.counts, self.offsets, self.dst2src, self.rows, self.tokens, self.stock_route = counts, offsets, dst2src, rows, tokens, stock_route
        self._stock = None

    def stock(self):
        if self._stock is None:
            self._stock = self.stock_route(self.counts, self.offsets, self.rows, self.tokens, self.dst2src, LOW_BLOCK if self.tokens < W4_MIN else None)
        return self._stock


def low(tokens, fmt):
    if not W4_ON or fmt != "nvfp4" or not LOW <= tokens < W4_MIN:
        return False
    from bv_core import levlog
    arm = levlog.arm("W4L")
    on = arm is True or (arm is None and LOW_ON)
    levlog.count("W4L", on)
    return on


def plan(counts, offsets, rows, tokens, dst2src, block_size, stock_route, low=False):
    if (not W4_ON or not (W4_MIN if not low else LOW) <= tokens <= W4_MAX or dst2src is None or block_size is not None
            or offsets.dtype != torch.int32 or dst2src.dtype != torch.int32 or offsets.numel() != counts.numel() + 1):
        return None
    from bv_core import levlog
    arm = None if low else levlog.arm("W4")
    if not low:
        levlog.count("W4", arm is not False)
    if arm is False:
        return None
    return Plan(counts, offsets, dst2src, rows, tokens, stock_route)


def _launch(xq, marlin, out_size, p, top_k):
    words, scales, _ = marlin
    experts, krows, cols = words.shape
    n, k = cols // 2, krows * 16
    rows, width = xq.shape
    c = CFG_LOW if p.tokens < W4_MIN else CFG
    total = rows * top_k
    if (n != out_size or k != width or words.dtype != torch.int32 or not words.is_contiguous() or not xq.is_contiguous()
            or tuple(scales.shape) != (experts, krows, n) or scales.element_size() != 1 or not scales.is_contiguous()
            or n % c["n"] or k % c["k"] or p.offsets.numel() != experts + 1):
        raise ValueError(f"W4: words {tuple(words.shape)} scales {tuple(scales.shape)} x {tuple(xq.shape)} out {out_size}")
    out = torch.empty((total, n), dtype=torch.bfloat16, device=xq.device)
    _w4a16_kernel[(n // c["n"], triton.cdiv(total, c["m"]) + experts)](
        xq, words, scales.view(torch.uint8).view(torch.int32), out, p.offsets, p.dst2src, top_k, experts,
        triton.next_power_of_2(experts), n, k, c["m"], c["n"], c["k"], SWAP, DECODE, not INTERPRET, True, True,
        num_warps=c["warps"], num_stages=c["stages"])
    return out


def _capturing():
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def gemm(xq, marlin, out_size, p, top_k, stock_gemm):
    key = (p.tokens, marlin[0].shape[1] if marlin[2] is not None else 0)
    ok = _S.verdict.get(key)
    if marlin[2] is None or ok is False or (ok is None and _capturing()):
        _S.stock += 1
        return stock_gemm(xq, marlin, out_size, p.stock(), top_k)
    if ok:
        _S.served += 1
        return _launch(xq, marlin, out_size, p, top_k)
    want = stock_gemm(xq, marlin, out_size, p.stock(), top_k)
    try:
        got = _launch(xq, marlin, out_size, p, top_k)
        first = int(p.offsets[0].item())
        live = p.dst2src[first: int(p.offsets[-1].item())].long()
        same = torch.equal(got[live].view(torch.int16), want[live].view(torch.int16))
        why = f"{live.numel()} routed rows {'equal' if same else 'DIFFER'}"
        if not same:
            d = got[live].view(torch.int16) != want[live].view(torch.int16)
            why += f" ({int(d.sum())} of {d.numel()} values)"
    except Exception as exc:
        same, why = False, f"{type(exc).__name__}: {str(exc)[:160]}"
    _S.verdict[key] = same
    if len(_S.verdict) <= 2 or not same:
        say(f"W4 {'ON' if same else 'OFF (Marlin)'} at {key[0]} tokens, K {key[1] * 16}: {why}")
    return want
