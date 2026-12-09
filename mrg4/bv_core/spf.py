"""SPF (ink2x r4spf1, 2026-12-04): the front of a pass-1 local FP8E prefill visit on each rank's own rows.

Today every rank runs the whole visit front on every row: the o_proj all-reduce (AR1) leaves the full sum on both ranks,
then attn_sconv, the MLP-side attention-residual mix + mlp_norm (ARN / ARX), the router GEMM + top-k and FP8E's E4M3
quantization each run over all rows. The SPE epilogue already finishes only its own rows (spe.own).

SPF, on the visits it serves (messages None, ARN serves the mix, AR1 serves the projection and MP1 does not, FP8E + CUT
take the MoE, SPE takes the epilogue, the row count is one whose router rows were checked at boot):
  1. AR1 as a reduce-scatter (spf_ar1.cuh: bv_ar1 with the pushed / consumed rows of a tile cut at spe.own's edge; the
     same GEMM tiles, slots, sequence words and keys, so it interleaves with AR1 on the same slots): rank r holds the
     summed rows of spe.own(rows, r), half the NVLink bytes.
  2. One signal, then the rows the conv cache and the conv's edge need (each sequence's last three rows, the tracked
     rows, the three rows above rank 1's edge) are copied from the peer's AR1 buffer (they are the peer's sums).
  3. attn_sconv as stock (the cache updates read the rows of 2), its conv kernel on own rows only (spf_scn.cuh: scn.cuh
     with a row window).
  4. ARX (the MLP-side mix + mlp_norm) on own rows, into a full-size output.
  5. The router (gate GEMM + top-k) on own rows; ids / weights rows exchanged (one signal).
  6. FP8E's quantization on own tokens (_fq8o: _fq8v's arithmetic) writing this rank's sorted rows and the token's E4M3
     codes / scales / amax into the peer's receive rows; one signal; the peer tokens' codes copied into the sorted rows
     (_fq8p).
  Everything after (plan, W13, SwiGLU, W2, combine, SPE) is today's.

Bit for bit: every row is computed by the same kernels as today (the router at a checked size only); prepare checks the
kernels on this rank and the two-rank protocol against today's path, ranks agree, else SPF is off. A visit whose MoE
does not reach FP8E's quantization after SPF started completes the rows by an exchange (no wrong rows).
"""
import os
import threading
import torch
import triton
import triton.language as tl

SPF_ON = True
SPF_SPI = True                        # r4spf2: loop visits SPI splits (begin_split)
SPF_ARN2 = True                       # r4x05: visits whose MLP-side mix is ARN's exact-tile kernel (_arn2 on this rank's rows)
SPF_ZRS = True                        # r4spf3: visits AR1 does not serve (the global layers): the ZCA two-shot as a reduce-scatter
WIDTH, TOP_K = 2304, 8
MAX_ROWS = 32768
STAGE = MAX_ROWS + 64                 # receive rows (tokens) of every exchange region
CH_A, CH_I, CH_Q, CH_X, CH_B = 0, 1, 2, 3, 7   # signal channels on SPF's own symmetric buffer (CH_B: the checks' barriers)
TIMEOUT_MS = 60000
GBN = 256                             # columns a program of the row copies
AR1_CHECK = (18432 + 40, 20000, 24576, 32768 - 8, 32768)
GATE_STEP = 16                        # router rows checked at boot: every multiple of 16 in [FP8E's MIN_TOKENS, MAX_TOKENS] (others: today)
_H = os.path.dirname(os.path.abspath(__file__))
FLAGS = ["--use_fast_math"]           # bv_ar1's flags (arf.FLAGS)


class _S:
    ok = None
    why = ""
    eq = False
    mods = {}
    thread = None
    rank = 0
    name = None
    raw = hdl = peer = None
    reg = {}
    preg = {}
    ybase = 0
    ypeer = None
    sizes = None
    spi_ok = None
    spi_why = ""
    splits = 0
    zrs_ok = None
    zrs_why = ""
    arn2_ok = None
    arn2_why = ""
    arn2 = 0
    zrs = 0
    plain = {}
    active = None
    served = 0
    gated = 0
    quantized = 0
    gathered = 0
    windows = 0
    recovered = 0
    rs = 0
    off = ""
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_spf] {msg}", flush=True)


def own(rows, rank):
    from bv_core import spe
    return spe.own(rows, rank)


# ---------------------------------------------------------------------------------------------------- kernels
@triton.jit(do_not_specialize=["n_seq", "n_track", "lo", "plo", "phi"])
def _gather(Y, YP, Qsl, Track, n_seq, n_track, lo, plo, phi, D: tl.constexpr, BN: tl.constexpr):
    """Rows the conv cache / the conv edge read, copied from the peer's AR1 rows (its sums) where the peer owns them."""
    i = tl.program_id(0)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ok = cols < D
    nt = 3 * n_seq
    is_t = i < nt
    is_k = (i >= nt) & (i < nt + n_track)
    b = tl.minimum(i // 3, n_seq - 1)
    s = tl.load(Qsl + b, mask=is_t, other=0).to(tl.int64)
    e = tl.load(Qsl + b + 1, mask=is_t, other=0).to(tl.int64)
    rt = e - 3 + (i % 3)
    tk = tl.load(Track + tl.maximum(i - nt, 0), mask=is_k, other=-1).to(tl.int64)
    re = (lo - 3 + (i - nt - n_track)).to(tl.int64)
    r = tl.where(is_t, rt, tl.where(is_k, tk, re))
    valid = (tl.where(is_t, rt >= s, True)) & (r >= plo) & (r < phi)
    at = tl.maximum(r, 0) * D + cols
    v = tl.load(YP + at, mask=ok & valid)
    tl.store(Y + at, v, mask=ok & valid)


@triton.jit(do_not_specialize=["lo", "n"])
def _rs_own(Y, YP, Out, lo, n, D: tl.constexpr, BN: tl.constexpr, R: tl.constexpr):
    """r4spf3: Out[r] = bf16(f32(Y[r]) + f32(YP[r])) for this rank's rows [lo, lo + n) (YP: the peer's partial) - the
    two-shot's sum of two ranks (c10 BFloat16 +: f32 add, round to nearest even; commutative)."""
    r0 = lo + tl.program_id(0).to(tl.int64) * R
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ok = cols < D
    for i in tl.static_range(R):
        r = r0 + i
        m = ok & (r < lo + n)
        a = tl.load(Y + r * D + cols, mask=m, other=0).to(tl.float32)
        b = tl.load(YP + r * D + cols, mask=m, other=0).to(tl.float32)
        tl.store(Out + r * D + cols, (a + b).to(tl.bfloat16), mask=m)


@triton.jit(do_not_specialize=["n_seq", "n_track", "lo", "rows"])
def _rs_x(Y, YP, Out, Qsl, Track, n_seq, n_track, lo, rows, D: tl.constexpr, BN: tl.constexpr):
    """r4spf3: the same sum for the rows the conv cache / the conv edge read (each sequence's last three rows, the
    tracked rows, the three rows above lo), wherever they are."""
    i = tl.program_id(0)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ok = cols < D
    nt = 3 * n_seq
    is_t = i < nt
    is_k = (i >= nt) & (i < nt + n_track)
    b = tl.minimum(i // 3, n_seq - 1)
    s = tl.load(Qsl + b, mask=is_t, other=0).to(tl.int64)
    e = tl.load(Qsl + b + 1, mask=is_t, other=0).to(tl.int64)
    rt = e - 3 + (i % 3)
    tk = tl.load(Track + tl.maximum(i - nt, 0), mask=is_k, other=-1).to(tl.int64)
    re = (lo - 3 + (i - nt - n_track)).to(tl.int64)
    r = tl.where(is_t, rt, tl.where(is_k, tk, re))
    valid = (tl.where(is_t, rt >= s, True)) & (r >= 0) & (r < rows)
    at = tl.maximum(r, 0) * D + cols
    a = tl.load(Y + at, mask=ok & valid, other=0).to(tl.float32)
    c = tl.load(YP + at, mask=ok & valid, other=0).to(tl.float32)
    tl.store(Out + at, (a + c).to(tl.bfloat16), mask=ok & valid)


@triton.jit(do_not_specialize=["lo", "n"])
def _xroutes(Wo, Io, LW, LI, PW, PI, lo, n, K: tl.constexpr, R: tl.constexpr):
    """r4spf3: this rank's routes (weights [n, K] f32, ids [n, K] i32) into rows [lo, lo + n) of the local and the peer's
    exchange regions, one launch (in place of four copies: 39 -> ~10 us on the pair bench)."""
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, K)
    m = (rows < n)[:, None]
    at = rows[:, None].to(tl.int64) * K + cols[None, :]
    to = (lo + rows[:, None]).to(tl.int64) * K + cols[None, :]
    w = tl.load(Wo + at, mask=m)
    i = tl.load(Io + at, mask=m)
    tl.store(LW + to, w, mask=m)
    tl.store(PW + to, w, mask=m)
    tl.store(LI + to, i, mask=m)
    tl.store(PI + to, i, mask=m)


@triton.jit(do_not_specialize=["n", "src0", "dst0"])
def _rows(Src, Dst, n, src0, dst0, D: tl.constexpr, BN: tl.constexpr):
    """Dst[dst0 + i] = Src[src0 + i] for i < n (bf16 rows; the exchange of a completion)."""
    i = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ok = cols < D
    v = tl.load(Src + (src0 + i) * D + cols, mask=ok)
    tl.store(Dst + (dst0 + i) * D + cols, v, mask=ok)


try:
    from bv_moe.f8e_ink import _nvfp4, _e4m3_rows
except Exception:          # FP8E absent: SPF stays off (prepare needs FP8E on)
    _nvfp4 = _e4m3_rows = None


@triton.jit(do_not_specialize=["lo", "xstride", "srs", "scs"])
def _fq8o(X, Amax, Src2dst, Offsets, Pos, Codes, Scales, PCodes, PScales, PAmax, lo, xstride, srs, scs,
          NUM: tl.constexpr,
          K: tl.constexpr, TOP_K: tl.constexpr, BA: tl.constexpr, BB: tl.constexpr, FAST: tl.constexpr):
    """f8e_ink._fq8v's arithmetic on token lo + program; plus the token's codes / scales / amax into the peer's
    receive rows (PCodes / PScales / PAmax, the peer's memory)."""
    token = lo + tl.program_id(0).to(tl.int64)
    kk = tl.arange(0, TOP_K)
    first = tl.load(Offsets)
    last = tl.load(Offsets + NUM)
    g = tl.load(Src2dst + token * TOP_K + kk)
    on = (g >= first) & (g < last)
    o = tl.load(Pos + (g - first), mask=on, other=0).to(tl.int64)
    ca = tl.arange(0, BA)
    cb = BA + tl.arange(0, BB)
    xa = tl.load(X + token * xstride + ca).to(tl.float32)
    xb = tl.load(X + token * xstride + cb).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(xa), 0), tl.max(tl.abs(xb), 0))
    tl.store(Amax + token, amax)
    tl.store(PAmax + token, amax)
    ya = tl.reshape(_nvfp4(tl.reshape(xa, (BA // 16, 16)), amax, FAST), (BA,)).to(tl.bfloat16).to(tl.float32)
    yb = tl.reshape(_nvfp4(tl.reshape(xb, (BB // 16, 16)), amax, FAST), (BB,)).to(tl.bfloat16).to(tl.float32)
    qa, sa = _e4m3_rows(ya, BA)
    qb, sb = _e4m3_rows(yb, BB)
    tl.store(PCodes + token * K + ca, qa)
    tl.store(PCodes + token * K + cb, qb)
    tl.store(PScales + token * (K // 128) + tl.arange(0, BA // 128), sa)
    tl.store(PScales + token * (K // 128) + BA // 128 + tl.arange(0, BB // 128), sb)
    for k in tl.static_range(TOP_K):
        sel = kk == k
        ok = tl.sum(tl.where(sel & on, 1, 0), 0) > 0
        at = tl.sum(tl.where(sel, o, 0), 0)
        tl.store(Codes + at * K + ca, qa, mask=ok & (ca >= 0))
        tl.store(Codes + at * K + cb, qb, mask=ok & (cb >= 0))
        tl.store(Scales + at * srs + tl.arange(0, BA // 128) * scs, sa, mask=ok & (tl.arange(0, BA // 128) >= 0))
        tl.store(Scales + at * srs + (BA // 128 + tl.arange(0, BB // 128)) * scs, sb,
                 mask=ok & (tl.arange(0, BB // 128) >= 0))

@triton.jit(do_not_specialize=["lo", "srs", "scs"])
def _fq8p(Amax, Src2dst, Offsets, Pos, Codes, Scales, LCodes, LScales, LAmax, lo, srs, scs, NUM: tl.constexpr,
          K: tl.constexpr, TOP_K: tl.constexpr, BA: tl.constexpr, BB: tl.constexpr):
    """The peer's token lo + program: its codes / scales / amax (received rows) into this rank's sorted rows."""
    token = lo + tl.program_id(0).to(tl.int64)
    kk = tl.arange(0, TOP_K)
    first = tl.load(Offsets)
    last = tl.load(Offsets + NUM)
    g = tl.load(Src2dst + token * TOP_K + kk)
    on = (g >= first) & (g < last)
    o = tl.load(Pos + (g - first), mask=on, other=0).to(tl.int64)
    ca = tl.arange(0, BA)
    cb = BA + tl.arange(0, BB)
    qa = tl.load(LCodes + token * K + ca)
    qb = tl.load(LCodes + token * K + cb)
    sa = tl.load(LScales + token * (K // 128) + tl.arange(0, BA // 128))
    sb = tl.load(LScales + token * (K // 128) + BA // 128 + tl.arange(0, BB // 128))
    tl.store(Amax + token, tl.load(LAmax + token))
    for k in tl.static_range(TOP_K):
        sel = kk == k
        ok = tl.sum(tl.where(sel & on, 1, 0), 0) > 0
        at = tl.sum(tl.where(sel, o, 0), 0)
        tl.store(Codes + at * K + ca, qa, mask=ok & (ca >= 0))
        tl.store(Codes + at * K + cb, qb, mask=ok & (cb >= 0))
        tl.store(Scales + at * srs + tl.arange(0, BA // 128) * scs, sa, mask=ok & (tl.arange(0, BA // 128) >= 0))
        tl.store(Scales + at * srs + (BA // 128 + tl.arange(0, BB // 128)) * scs, sb,
                 mask=ok & (tl.arange(0, BB // 128) >= 0))



def _load():
    from sglang.kernels.jit.utils import load_jit
    try:
        _S.mods["AR1S"] = load_jit("bv_spf_ar1", "ti", cuda_files=[os.path.join(_H, "spf_ar1.cuh")],
                                   cuda_wrappers=[(f, f"bv_spf_ar1::{f}") for f in ("run", "grid", "words")], extra_cuda_cflags=list(FLAGS))
    except Exception as exc:
        _S.mods["AR1S"] = exc
    for u in (4, 8):
        try:
            _S.mods[("SCN", u)] = load_jit("bv_spf_scn", f"0x{u}", cuda_files=[os.path.join(_H, "spf_scn.cuh")],
                                           cuda_wrappers=[("run", f"bv_spf_scn::run<0, {u}>")])
        except Exception as exc:
            _S.mods[("SCN", u)] = exc


def prebuild():
    if _S.thread is not None or not SPF_ON or not torch.cuda.is_available():
        return
    _S.thread = threading.Thread(target=_load, daemon=True, name="bv_spf_build")
    _S.thread.start()


def module(key):
    prebuild()
    if _S.thread is not None:
        _S.thread.join()
    if key not in _S.mods:
        _load()
    m = _S.mods[key]
    if isinstance(m, Exception):
        raise m
    return m


# ---------------------------------------------------------------------------------------------------- buffers
def _layout():
    """Byte offsets of the regions of SPF's symmetric buffer (each 256-aligned)."""
    at, out = 0, {}
    for name, nbytes in (("ids", STAGE * TOP_K * 4), ("w", STAGE * TOP_K * 4), ("cx", STAGE * WIDTH), ("cs", STAGE * (WIDTH // 128) * 4),
                         ("ca", STAGE * 4)):
        out[name] = (at, nbytes)
        at += (nbytes + 255) // 256 * 256
    return out, at


def _views(raw):
    lay, _ = _layout()
    v = {}
    for name, (at, nbytes) in lay.items():
        b = raw[at: at + nbytes]
        if name == "ids":
            v[name] = b.view(torch.int32).view(STAGE, TOP_K)
        elif name == "w":
            v[name] = b.view(torch.float32).view(STAGE, TOP_K)
        elif name == "cx":
            v[name] = b.view(torch.float8_e4m3fn).view(STAGE, WIDTH)
            v["stage"] = b[: (nbytes // (2 * WIDTH)) * 2 * WIDTH].view(torch.bfloat16).view(-1, WIDTH)
        elif name == "cs":
            v[name] = b.view(torch.float32).view(STAGE, WIDTH // 128)
        else:
            v[name] = b.view(torch.float32)
    return v


class Pair:
    """This rank's side of the exchanges: local / peer region views, rank, and the signal pair (a single-GPU test makes
    two Pairs with crossed views and no-op signals)."""
    __slots__ = ("rank", "loc", "peer", "signal", "wait", "ybase", "ypeer")

    def __init__(self, rank, loc, peer, signal, wait, ybase=0, ypeer=None):
        self.rank, self.loc, self.peer, self.signal, self.wait, self.ybase, self.ypeer = rank, loc, peer, signal, wait, ybase, ypeer


def _pair():
    hdl, r = _S.hdl, _S.rank
    return Pair(r, _S.reg, _S.preg, lambda ch: hdl.put_signal(1 - r, ch, TIMEOUT_MS), lambda ch: hdl.wait_signal(1 - r, ch, TIMEOUT_MS),
                _S.ybase, _S.ypeer)


# ---------------------------------------------------------------------------------------------------- pieces
def ar1_rs(weight, x, y, site, edge, rank, recv, peer, seq, ctas, timeout_ms):
    if x.stride(1) != 1 or x.stride(0) % 8 or x.data_ptr() % 16:
        x = x.clone(memory_format=torch.contiguous_format)
    module("AR1S").run(x, weight, int(x.stride(0)), y.data_ptr(), recv, peer, seq, rank, int(site) % 250, ctas, timeout_ms, int(edge))


def gather(pair, y, rows, qsl, track):
    """y's rows the conv cache / the conv edge read, from the peer's AR1 rows where the peer owns them."""
    lo, _ = own(rows, pair.rank)
    plo, phi = own(rows, 1 - pair.rank)
    n_seq = qsl.numel() - 1
    n_track = 0 if track is None else track.numel()
    tr = qsl if track is None else track.reshape(-1)
    if not tr.is_contiguous():
        tr = tr.contiguous()
    yp = pair.ypeer[: rows * WIDTH].view(rows, WIDTH)
    _gather[(3 * n_seq + n_track + 3, triton.cdiv(WIDTH, GBN))](y, yp, qsl, tr, n_seq, n_track, lo, plo, phi, WIDTH, GBN, num_warps=2)


RSR = 4                               # rows a program of _rs_own


def zca_rs(pair, y, out, rows, qsl, track):
    """r4spf3: out (a fresh [rows, WIDTH]) gets the two ranks' sum of y (this rank's partial, the ZCA buffer) and the
    peer's partial (its ZCA buffer) on this rank's rows and on the rows the conv cache / edge read. Both partials stay
    as they are (no write to either buffer), so no second signal is needed for the conv rows."""
    lo, hi = own(rows, pair.rank)
    yp = pair.ypeer[: rows * WIDTH].view(rows, WIDTH)
    _rs_own[(triton.cdiv(hi - lo, RSR), triton.cdiv(WIDTH, GBN))](y, yp, out, lo, hi - lo, WIDTH, GBN, RSR, num_warps=2)
    n_seq = qsl.numel() - 1
    n_track = 0 if track is None else track.numel()
    tr = qsl if track is None else track.reshape(-1)
    if not tr.is_contiguous():
        tr = tr.contiguous()
    _rs_x[(3 * n_seq + n_track + 3, triton.cdiv(WIDTH, GBN))](y, yp, out, qsl, tr, n_seq, n_track, lo, rows, WIDTH, GBN, num_warps=2)


def complete(pair, x, ch=CH_X):
    """x [rows, WIDTH] bf16 holds this rank's rows; the peer's rows from the peer (a recovery path, both ranks)."""
    rows = x.shape[0]
    lo, hi = own(rows, pair.rank)
    plo, phi = own(rows, 1 - pair.rank)
    stage, pstage = pair.loc["stage"], pair.peer["stage"]
    if max(hi - lo, phi - plo) > stage.shape[0]:
        raise ValueError("completion rows above the stage")
    _rows[(hi - lo, triton.cdiv(WIDTH, GBN))](x, pstage, hi - lo, lo, 0, WIDTH, GBN, num_warps=2)
    pair.signal(ch)
    pair.wait(ch)
    _rows[(phi - plo, triton.cdiv(WIDTH, GBN))](stage, x, phi - plo, 0, plo, WIDTH, GBN, num_warps=2)


def exchange_routes(pair, rows, weights_own, ids_own):
    lo, hi = own(rows, pair.rank)
    w, i = weights_own.contiguous(), ids_own.contiguous()
    _xroutes[(triton.cdiv(hi - lo, 64),)](w, i, pair.loc["w"], pair.loc["ids"], pair.peer["w"], pair.peer["ids"], lo, hi - lo, TOP_K, 64, num_warps=4)
    pair.signal(CH_I)
    pair.wait(CH_I)
    return pair.loc["w"][:rows], pair.loc["ids"][:rows]


def quantize_split(pair, x, plan, src2dst, a, sa, pos):
    """FP8E's quantize on this rank's tokens + the peer's codes: (a, sa) sorted rows, the tokens' amax [rows + 1]."""
    from bv_moe import f8e_ink as f8e
    fq8o, fq8p = _fq8o, _fq8p
    rows, width = x.shape
    lo, hi = own(rows, pair.rank)
    plo, phi = own(rows, 1 - pair.rank)
    ba, bb = f8e.tiles2(width)
    amax = torch.ones(rows + 1, dtype=torch.float32, device=x.device)
    fq8o[(hi - lo,)](x, amax, src2dst, plan.offsets, pos, a, sa, pair.peer["cx"], pair.peer["cs"], pair.peer["ca"], lo, x.stride(0), sa.stride(0), sa.stride(1), f8e.GROUPS, width,
                     TOP_K, ba, bb, f8e.FAST_E2M1, num_warps=f8e.FQ8_WARPS, enable_fp_fusion=False)
    pair.signal(CH_Q)
    pair.wait(CH_Q)
    fq8p[(phi - plo,)](amax, src2dst, plan.offsets, pos, a, sa, pair.loc["cx"], pair.loc["cs"], pair.loc["ca"], plo, sa.stride(0), sa.stride(1), f8e.GROUPS, width, TOP_K, ba, bb,
                       num_warps=f8e.FQ8_WARPS, enable_fp_fusion=False)
    return amax


def scn_window(args, blocks, unroll, lo, hi):
    (x, weight, dynamic, cache, idx, mask, cu, si, y, n, sx, sw0, sw1, sc0, sc1, sc2, d, w, head_dim, dyn, residual, scale, bm, bn) = args
    per = max(4, -(-(hi - lo) // (blocks * 4)) * 4)      # r4x07 SCW: the rows a block of a launch of the window's size (the full row count's gave the window half the blocks)
    module(("SCN", unroll)).run(x, sx, weight.data_ptr(), sw0, sw1, cache.data_ptr(), sc0, sc1, idx.data_ptr(), mask.data_ptr(), cu.data_ptr(), 0, 0, y.data_ptr(),
                                cu.numel() - 1, n, d, per, float(scale), int(lo), int(hi))


def arn2_rows(sources, addend, queries, norm, out, lo, hi):
    """r4x05: arn.launch(exact=True)'s kernel (_arn2, one program a row, one query) on rows [lo, hi) of every operand, into
    out[0, lo:hi] (out: [1, rows, WIDTH]): the compiled kernel and the per-row arithmetic of ARN's call on every row."""
    from bv_core import arn
    n, width, add = len(sources), sources[0].shape[1], addend is not None
    if not (2 <= n <= 5 and 0 <= lo < hi <= sources[0].shape[0] and width == WIDTH and tuple(queries.shape) == (1, WIDTH)):
        raise ValueError("operands are not _arn2's")
    x = [t[lo:hi] for t in sources]
    x = x + [x[-1]] * (5 - n)
    warps, c = arn.EXACT[1]
    ka = 2048 // c
    pdl = arn._pdl()
    w = norm.weight
    arn._arn2[(hi - lo,)](*x, (addend if add else sources[0])[lo:hi], queries, w, w, w, out[0, lo:hi], arn.EPS, norm.eps, (hi - lo) * width,
                          n, 1, add, width, c, ka, (width - ka * c) // c, pdl, num_warps=warps, enable_fp_fusion=False, **({"launch_pdl": True} if pdl else {}))


def arx_rows(sources, addend, queries, norm, out, lo, hi):
    """arx.launch's kernel on rows [lo, hi) of every operand, into out[0, lo:hi] (out: [1, rows, WIDTH])."""
    from bv_core import arn, arx
    rows, n, add = sources[0].shape[0], len(sources), addend is not None
    u, per = arx.how(rows, n, 1, add)
    x = [s[lo:hi] for s in sources]
    ptrs = [s.data_ptr() for s in x[1:]] + [0] * (5 - n)
    w = norm.weight.data_ptr()
    arx.module((n, 1, add, u, 0, 1)).run(x[0], *ptrs, addend[lo:hi].data_ptr() if add else 0, queries.data_ptr(), w, w, w, out[0, lo:hi].data_ptr(), 0, 0, hi - lo, per,
                                         float(arn.EPS), float(norm.eps))
    arx._S.served += 1


# ---------------------------------------------------------------------------------------------------- one visit
class Visit:
    __slots__ = ("layer", "rows", "lo", "hi", "edge", "rs", "aptr", "window", "xptr", "gate", "gated", "quantized", "recovered", "sources", "addend", "query",
                 "split", "zrs", "fb", "kind")

    def __init__(self, layer, rows):
        self.layer, self.rows = layer, rows
        self.lo, self.hi = own(rows, _S.rank)
        self.edge = own(rows, 0)[1]
        self.rs = self.window = self.gated = self.quantized = self.recovered = self.split = self.zrs = False
        self.fb = None
        self.kind = 3
        self.aptr = self.xptr = 0
        self.gate = None
        self.sources = self.addend = self.query = None


def _spe_key(module, forward_batch):
    meta = module._conv_state(forward_batch)
    cache = module._sconv_cache()
    pre = meta.precomputed
    weight = module._weight_2d()
    return (weight.dtype, weight.stride(), cache.dtype, cache.shape[1:], pre["safe_idx"].dtype, pre["cache_mask"].dtype, pre["cu"].dtype, pre["si"].dtype,
            meta.query_start_loc.dtype), weight


def _arn_plan(layer, state, rows):
    """(sources, addend, query) of arn.mlp when ARN serves it on ARX at this size, else None (the attention output's
    place is None: it is not computed yet)."""
    from bv_core import arn, arx, levlog
    if not (arn.on(rows) and state.attn_res.normalize_values) or levlog.arm("ARN") is not None or arx._S.bad or not arx.ARX_ON:
        return None
    lid = layer.layer_id
    boundary = state.attn_res.is_block_boundary(lid)
    sources = [*state.blocks, state.partial] + ([None] if boundary else [])
    add = not boundary
    q = state.attn_res.scaled_query("mlp", lid)
    if q is None:
        return None
    q = q.view(1, -1) if q.dim() == 1 else q
    n = len(sources)
    key = (arn.band(rows), n, 1, add)
    kind = arn._kind(arn._S.take[key]) if key in arn._S.take else None
    if not (kind == 3 and (n, 1, add) in arx.HOW) and not (kind is True and SPF_ARN2 and _S.arn2_ok is True and 2 <= n <= 5):
        return None
    norm = layer.mlp_norm
    if not (arn._norms_fit((norm,)) and norm.weight.dtype == torch.bfloat16 and norm.weight.data_ptr() % 16 == 0 and q.dtype is torch.float32 and q.is_contiguous()
            and q.shape == (1, WIDTH) and q.data_ptr() % 16 == 0):
        return None
    if not all(s.dim() == 2 and tuple(s.shape) == (rows, WIDTH) and s.dtype is torch.bfloat16 and s.is_contiguous() and s.data_ptr() % 16 == 0 for s in sources if s is not None):
        return None
    return sources, add, q, 3 if kind == 3 else 2


def _common(layer, state, rows, forward_batch):
    """FP8E + CUT take this visit's MoE, SPE its epilogue, the residual stream is laid out as SPE reads it."""
    from bv_core import levlog, spe
    from bv_moe import cut, f8e_ink, msn
    if levlog.arm("SPF") is False:
        return False
    experts = getattr(layer.mlp, "experts", None)
    if experts is None:
        return False
    ext = cut.ext_of(experts)
    entry = f8e_ink._S.mods.get(id(experts))
    if not (f8e_ink.F8E_W13 and f8e_ink.takes(experts, rows) and ext is not None and entry is not None and entry.ext is ext and rows >= msn.SORTED
            and f8e_ink.PT_FQ8V and f8e_ink._S.pt_fq8v is True):
        return False
    if not (spe._S.ok is True and spe.MIN_ROWS <= rows <= spe.MAX_ROWS and levlog.arm("SPE") is not False):
        return False
    key, weight = _spe_key(layer.mlp_sconv, forward_batch)
    if key != spe._S.key or getattr(layer.mlp_sconv, "is_dynamic", False) or getattr(layer.mlp_sconv, "use_residual", True) is not True or tuple(weight.shape) != (WIDTH, 4):
        return False
    return state.partial.dim() == 2 and tuple(state.partial.shape) == (rows, WIDTH) and state.partial.dtype is torch.bfloat16 and state.partial.is_contiguous()


def begin(layer, state, tokens, fused, front, mode, forward_batch):
    """lpn._forward, after arf.visit: decide whether SPF serves this visit (every rank alike: shapes and verdicts only)."""
    from bv_core import levlog
    _S.active = None
    fused = tuple(fused)
    if not (SPF_ON and _S.ok is True and front and not fused[1]) or mode.is_decode() or mode.is_target_verify():
        return
    # AR1 serves the projection: its reduce-scatter (r4spf1). It does not (the global layers): the ZCA buffer's two-shot
    # as a reduce-scatter (r4spf3, _zca_reduce), when prepare checked it.
    zrs = not fused[0]
    if zrs and not (SPF_ZRS and _S.zrs_ok is True):
        return
    rows = int(tokens)
    if _S.sizes is None or rows not in _S.sizes:
        return
    try:
        if not _common(layer, state, rows, forward_batch):
            return
        plan = _arn_plan(layer, state, rows)
    except Exception as exc:
        say(f"begin: {type(exc).__name__}: {str(exc)[:160]} (today's path)")
        return
    if plan is None:
        return
    v = Visit(layer, rows)
    v.sources, v.addend, v.query, v.kind = plan
    v.zrs, v.fb = zrs, forward_batch
    _S.active = v
    levlog.count("SPF", True)


def begin_split(layer, state, tokens, fused, split, mode, forward_batch):
    """lpn._forward, right after begin (r4spf2): a loop visit SPI splits. SPI already mixes the MLP side on this rank's
    rows and runs the router on the two halves apart (spi.gate_split); SPF keeps its rows here instead of SPI's BF16
    push: the reduce-scatter, conv rows and window as in begin, SPI's MLP side without its push, the router on this
    rank's rows (the call SPI makes for them) with the routes exchanged, FP8E's quantize split. Any size of FP8E's range
    (the router rows are SPI's own calls: no size check)."""
    from bv_core import levlog, spi
    fused = tuple(fused)
    if not split or _S.active is not None or not (SPF_ON and SPF_SPI and _S.ok is True and _S.spi_ok is True and not fused[1]):
        return
    zrs = not fused[0]
    if zrs and not (SPF_ZRS and _S.zrs_ok is True):
        return
    if mode.is_decode() or mode.is_target_verify() or spi._S.pending is not None:
        return
    rows = int(tokens)
    try:
        if not _common(layer, state, rows, forward_batch):
            return
    except Exception as exc:
        say(f"begin_split: {type(exc).__name__}: {str(exc)[:160]} (today's path)")
        return
    v = Visit(layer, rows)
    v.split, v.zrs, v.fb = True, zrs, forward_batch
    _S.active = v
    levlog.count("SPF", True)


def _spi_mlp(layer, state, attention_output, bank):
    """spi.mlp with SPF: a split visit SPF serves takes SPI's MLP side on this rank's rows without the BF16 push."""
    from bv_core import spi
    v = _S.active
    if v is None or not v.split or v.layer is not layer:
        return _S.plain["spi_mlp"](layer, state, attention_output, bank)
    rows = v.rows
    if not (tuple(attention_output.shape) == (rows, WIDTH) and attention_output.dtype is torch.bfloat16):
        say("a split visit's attention output not laid out as read: the rows completed, SPI as today")
        _recover(attention_output)
        v.split = False
        return _S.plain["spi_mlp"](layer, state, attention_output, bank)
    if state.attn_res.is_block_boundary(layer.layer_id):
        sources, addend = [*state.blocks, state.partial, attention_output], None
    else:
        sources, addend = [*state.blocks, state.partial], attention_output.contiguous()
    query = state.attn_res.scaled_query("mlp", layer.layer_id).view(1, -1).contiguous()
    x = spi._mlp([s.contiguous() for s in sources], addend, query, *spi._bank(layer, bank, "mlp"), layer.mlp_norm, push=False)[0]
    spi._S.served += 1
    v.xptr = x.data_ptr()
    gate = layer.mlp.gate
    plain = type(gate).forward.__get__(gate)

    def forward(xx):
        return _gate(v, plain, xx)
    gate.forward = forward
    v.gate = gate
    return x


def _launch1(weight, x, y, site):
    """arf.launch1 with SPF: the reduce-scatter on a visit SPF serves."""
    from bv_core import arf
    v = _S.active
    if v is None or v.zrs or x.shape[0] != v.rows or y.data_ptr() != _S.ybase or v.rs:
        return _S.plain["launch1"](weight, x, y, site)
    ar1_rs(weight, x, y, site, v.edge, arf._S.rank, arf._S.recv["AR1"].data_ptr(), arf._S.peer["AR1"], arf._S.seq["AR1"].data_ptr(), arf._S.grid["AR1"], arf.TIMEOUT_MS)
    v.rs = True
    _S.rs += 1


def rows_in(layer, attention, forward_batch):
    """lpn._forward, before attn_sconv: the peer's AR1 rows the conv reads beyond this rank's rows."""
    v = _S.active
    if v is None:
        return
    if v.zrs:
        # r4spf3: the ZCA reduce-scatter summed the conv rows too (or the two-shot ran: every row summed)
        v.aptr, v.window = attention.data_ptr(), True
        return
    pair = _pair()
    pair.signal(CH_A)
    pair.wait(CH_A)
    if v.rs:
        if attention.data_ptr() != _S.ybase or tuple(attention.shape) != (v.rows, WIDTH) or not attention.is_contiguous():
            raise RuntimeError("SPF: the attention output is not AR1's buffer after the reduce-scatter")
        meta = layer.attn_sconv._conv_state(forward_batch)
        gather(pair, attention, v.rows, meta.query_start_loc, meta.track_conv_indices)
        _S.gathered += 1
    v.aptr, v.window = attention.data_ptr(), True


def _zca_reduce(x, group, acc_f32=False, tag=""):
    """zca._reduce with SPF (r4spf3): on a visit SPF serves whose projection AR1 does not take (the global layers), the
    ZCA buffer's two-shot becomes a reduce-scatter into a fresh tensor (zca_rs); every other call as before."""
    v = _S.active
    if (v is None or not v.zrs or v.rs or tag or acc_f32 or x.data_ptr() != _S.ybase or tuple(x.shape) != (v.rows, WIDTH) or x.dtype is not torch.bfloat16
            or getattr(group, "world_size", 0) != 2):
        return _S.plain["zca_reduce"](x, group, acc_f32=acc_f32, tag=tag)
    from bv_core import arf, ovl
    if arf.done(x):
        return x
    ovl.fire()
    pair = _pair()
    pair.signal(CH_A)
    pair.wait(CH_A)
    out = torch.empty((v.rows, WIDTH), dtype=torch.bfloat16, device=x.device)
    meta = v.layer.attn_sconv._conv_state(v.fb)
    zca_rs(pair, x, out, v.rows, meta.query_start_loc, meta.track_conv_indices)
    v.rs = True
    _S.zrs += 1
    return out


def _scn_launch(args, epi, partial, attention, blocks, unroll):
    """scn.launch with SPF: the attention conv of a visit SPF serves on this rank's rows only."""
    v = _S.active
    if v is not None and v.window and epi == 0 and args[9] == v.rows and args[0].data_ptr() == v.aptr and ("SCN", unroll) in _S.mods:
        v.window = False
        scn_window(args, blocks, unroll, v.lo, v.hi)
        _S.windows += 1
        return
    return _S.plain["scn_launch"](args, epi, partial, attention, blocks, unroll)


def mlp(layer, state, attention):
    """lpn._forward, in place of arn.mlp on a visit SPF serves: [1, rows, WIDTH], this rank's rows filled."""
    from bv_core import arn, axc, levlog
    v = _S.active
    rows = v.rows
    sources = [attention if s is None else s for s in v.sources]
    addend = attention if v.addend else None
    if not (tuple(attention.shape) == (rows, WIDTH) and attention.dtype is torch.bfloat16 and attention.is_contiguous() and attention.data_ptr() % 16 == 0) or axc._S.pending is not None:
        say("an attention output not laid out as read: the rows completed, ARN on every row")
        _recover(attention)
        return _S.plain["arn_mlp"](layer, state, attention)
    out = torch.empty((1, rows, WIDTH), dtype=torch.bfloat16, device=attention.device)
    if v.kind == 3:
        arx_rows(sources, addend, v.query, layer.mlp_norm, out, v.lo, v.hi)
    else:
        arn2_rows(sources, addend, v.query, layer.mlp_norm, out, v.lo, v.hi)
        _S.arn2 += 1
    arn._S.served += 1
    levlog.count("ARN", True)
    v.xptr = out.data_ptr()
    gate = layer.mlp.gate
    plain = type(gate).forward.__get__(gate)

    def forward(x):
        return _gate(v, plain, x)
    gate.forward = forward
    v.gate = gate
    return out


def _recover(t):
    v = _S.active
    v.recovered = True
    _S.recovered += 1
    complete(_pair(), t)


def _gate(v, plain, x):
    from bv_moe import cut, f8e_ink, msn
    if v is not _S.active or v.gated or x.data_ptr() != v.xptr or tuple(x.shape) != (v.rows, WIDTH):
        return plain(x)
    experts = v.layer.mlp.experts
    entry = f8e_ink._S.now
    if not (entry is not None and entry is f8e_ink._S.mods.get(id(experts)) and cut._S.current is entry.ext and f8e_ink.takes(experts, v.rows) and v.rows >= msn.SORTED):
        say("a served visit's MoE is not FP8E's at the router: the rows completed, the router on every row")
        _recover(x)
        return plain(x)
    w_own, ids_own = plain(x[v.lo:v.hi])
    if not (w_own.dtype is torch.float32 and ids_own.dtype is torch.int32 and tuple(w_own.shape) == (v.hi - v.lo, TOP_K) and tuple(ids_own.shape) == (v.hi - v.lo, TOP_K)):
        say(f"the router returned {w_own.dtype} / {ids_own.dtype} {tuple(w_own.shape)}: the rows completed, the router on every row")
        _recover(x)
        return plain(x)
    v.gated = True
    _S.gated += 1
    return exchange_routes(_pair(), v.rows, w_own, ids_own)


def _quantize(x, plan, src2dst):
    """f8e_ink.quantize with SPF."""
    from bv_moe import f8e_ink as f8e
    v = _S.active
    if v is None or not v.gated or v.recovered or v.quantized or x.data_ptr() != v.xptr or tuple(x.shape) != (v.rows, WIDTH):
        return _S.plain["quantize"](x, plan, src2dst)
    tokens, width = x.shape
    c = f8e.Call(f8e._S.now, plan, src2dst, tokens, x.device)
    c.a = f8e._pempty("ah", (f8e.M_CAP, width), torch.float8_e4m3fn, x.device)
    c.sa = f8e._scales_buf("sc", width, x.device)
    amax = quantize_split(_pair(), x, plan, src2dst, c.a, c.sa, c.pos)
    f8e._S.call = c
    v.quantized = True
    _S.quantized += 1
    return c.a, amax[:tokens]


def finish(mlp_out, attention):
    """lpn._forward, after the MoE: SPE must take the epilogue (it reads this rank's rows only); else the rows of the
    attention output are completed first. A served visit whose quantize was not SPF's has been completed at the router."""
    from bv_core import spe
    v = _S.active
    if v is None:
        return
    if v.gated and not v.quantized and not v.recovered:
        _S.ok, _S.off = False, "FP8E's quantize did not take a served visit"
        say("SPF OFF: FP8E's quantize did not take a served visit (rows may be wrong for this visit)")
    held = spe._S.held
    if not (held is not None and isinstance(mlp_out, torch.Tensor) and mlp_out.data_ptr() == held.data_ptr() and mlp_out.shape == held.shape):
        say("SPE does not take a served visit's epilogue: the attention rows completed")
        _recover(attention)
    else:
        _S.served += 1
        _S.splits += int(v.split)


def leave():
    v, _S.active = _S.active, None
    if v is not None and v.gate is not None:
        try:
            del v.gate.forward
        except AttributeError:
            pass


# ---------------------------------------------------------------------------------------------------- prepare
def _arn_mlp(layer, state, attention_output):
    """arn.mlp with SPF: a visit SPF serves takes mlp() (this rank's rows)."""
    v = _S.active
    if v is not None and v.layer is layer:
        return mlp(layer, state, attention_output)
    return _S.plain["arn_mlp"](layer, state, attention_output)


def _install():
    """The module attributes the base calls through (arf.launch1, scn.launch, arn.mlp, f8e_ink.quantize) get SPF's
    dispatchers; each hands every call SPF does not serve to the function it replaced."""
    from bv_core import arf, arn, scn
    from bv_moe import f8e_ink
    if "launch1" not in _S.plain:
        _S.plain["launch1"], arf.launch1 = arf.launch1, _launch1
        _S.plain["scn_launch"], scn.launch = scn.launch, _scn_launch
        _S.plain["arn_mlp"], arn.mlp = arn.mlp, _arn_mlp
        _S.plain["quantize"], f8e_ink.quantize = f8e_ink.quantize, _quantize
    if _S.spi_ok is True and "spi_mlp" not in _S.plain:
        from bv_core import spi
        _S.plain["spi_mlp"], spi.mlp = spi.mlp, _spi_mlp
    if _S.zrs_ok is True and "zca_reduce" not in _S.plain:
        from bv_core import zca
        _S.plain["zca_reduce"], zca._reduce = zca._reduce, _zca_reduce


def _conv_rows(rows, qsl, track):
    """The rows zca_rs sums: this rank's, each sequence's last three, the tracked ones, the three above this rank's."""
    need = set(range(*own(rows, _S.rank)))
    q = qsl.tolist()
    for b in range(len(q) - 1):
        need.update(range(max(q[b], q[b + 1] - 3), q[b + 1]))
    if track is not None:
        need.update(r for r in track.flatten().tolist() if 0 <= r < rows)
    lo_ = own(rows, _S.rank)[0]
    need.update(range(max(lo_ - 3, 0), lo_))
    return sorted(need)


def _zrs_check(dev):
    """r4spf3, both ranks: zca_rs on the real ZCA buffers against torch's two-shot (the rows it sums, bits)."""
    from bv_core import arf, zca
    ybuf = zca._S.buf[1]
    name = arf._parallel().attn_tp_group.device_group.group_name
    pair = _pair()
    n = 0
    for rows in (18432 + 40, 24576, 32768):
        lens = [3, 1, rows // 3, 2]
        lens.append(rows - sum(lens))
        qsl = torch.tensor([0] + torch.tensor(lens).cumsum(0).tolist(), dtype=torch.int32, device=dev)
        track = torch.tensor([[rows // 2 - 1, rows // 2, rows // 2 + 1], [5, 6, 7]], dtype=torch.int64, device=dev)
        gr = torch.Generator(device=dev).manual_seed(4460 + rows + _S.rank)
        mine = (torch.randn((rows, WIDTH), generator=gr, device=dev) * torch.exp(torch.randn((rows, 1), generator=gr, device=dev))).to(torch.bfloat16)
        view = ybuf[: rows * WIDTH].view(rows, WIDTH)
        _S.hdl.barrier(channel=CH_B)
        view.copy_(mine)
        _S.hdl.barrier(channel=CH_B)
        torch.ops.symm_mem.two_shot_all_reduce_(view.view(-1), "sum", name)
        _S.hdl.barrier(channel=CH_B)
        ref = view.clone()
        _S.hdl.barrier(channel=CH_B)
        view.copy_(mine)
        out = torch.full((rows, WIDTH), float("nan"), dtype=torch.bfloat16, device=dev)
        pair.signal(CH_A)
        pair.wait(CH_A)
        zca_rs(pair, view, out, rows, qsl, track)
        torch.cuda.synchronize(dev)
        idx = torch.tensor(_conv_rows(rows, qsl, track), device=dev)
        if not _same16(out[idx], ref[idx]):
            raise ValueError(f"ZCA reduce-scatter {rows} rows: {int((out[idx].view(torch.int16) != ref[idx].view(torch.int16)).sum())} values differ from the two-shot")
        _S.hdl.barrier(channel=CH_B)
        n += 1
        del mine, ref, out
    return n


def _spi_check(layer, dev):
    """r4spf2, this rank: SPI's MLP side without its push, on this rank's rows, equals the unsplit steps (SPI's own
    reference, spi._Case.today) at FP8E sizes."""
    from bv_core import arf, spi
    weights = layer.controller_weights
    if not (spi._S.eq and spi._S.buf is not None and spi._S.rank == _S.rank == arf._S.rank):
        raise ValueError("SPI is off or its rank is not SPF's")
    n = 0
    for rows, sources in ((18432 + 40, 3), (24576, 4), (32768, 4), (32768 - 16, 2)):
        c = spi._Case(layer, weights, rows, sources, dev, 7)
        _, want = c.today()
        lo, hi = own(rows, _S.rank)
        for addend in (c.att, None):
            srcs = list(c.sources) if addend is not None else [*c.sources, c.att]
            if addend is None:
                ref = torch.empty((rows, WIDTH), dtype=torch.bfloat16, device=dev)
                spi._controllers(srcs, None, c.qm, c.blocks, c.queries[3:4].contiguous(), c.wm, layer.mlp_norm, [ref])
            else:
                ref = want
            spi._S.buf.fill_(float("nan"))
            got = spi._mlp(srcs, addend, c.qm, c.blocks, c.queries[3:4].contiguous(), c.wm, layer.mlp_norm, push=False)[0]
            if spi._S.pending is not None:
                raise ValueError("SPI without its push left a pending wait")
            if not _same16(got[lo:hi], ref[lo:hi]):
                raise ValueError(f"SPI MLP side without its push, {rows} rows, {sources} sources, addend {addend is not None}: differs from the unsplit steps")
            n += 1
        del c, want
    torch.cuda.synchronize(dev)
    return n


def _arn2_check(layer, dev):
    """r4x05, this rank: _arn2 on each rank's rows against arn.launch(exact=True) on every row (bits): eager, repeated
    into a poisoned output, and replayed from a CUDA graph."""
    from bv_core import arn
    norm = layer.mlp_norm
    if not (arn._norms_fit((norm,)) and norm.weight.dtype == torch.bfloat16):
        raise ValueError("the layer's RMSNorm is not the one ARN fuses")
    g = torch.Generator(device=dev).manual_seed(4470)
    n = 0
    for nsrc, add, T in ((2, True, 18432 + 40), (2, True, 32768), (2, False, 24576), (3, True, 20000), (4, True, 32768 - 16), (5, True, 18432), (5, False, 32768)):
        src = [(torch.randn((T, WIDTH), generator=g, device=dev) * torch.exp(torch.rand((T, 1), generator=g, device=dev) * 3 - 1)).to(torch.bfloat16) for _ in range(nsrc + 1)]
        src[0][::101] = 0
        q = (torch.randn((1, WIDTH), generator=g, device=dev) * 0.02).contiguous()
        addend = src[nsrc] if add else None
        ref = arn.launch(src[:nsrc], addend, q, (norm,), exact=True)
        for rank in (0, 1):
            lo, hi = own(T, rank)
            out = torch.empty((1, T, WIDTH), dtype=torch.bfloat16, device=dev)
            graph = torch.cuda.CUDAGraph()
            torch.cuda.synchronize(dev)
            with torch.cuda.graph(graph):
                arn2_rows(src[:nsrc], addend, q, norm, out, lo, hi)
            for how in ("eager", "repeat", "graph"):
                out.view(torch.int16).fill_(0x7FC1)
                if how == "graph":
                    graph.replay()
                else:
                    arn2_rows(src[:nsrc], addend, q, norm, out, lo, hi)
                torch.cuda.synchronize(dev)
                if not _same16(out[0, lo:hi], ref[0, lo:hi]):
                    raise ValueError(f"_arn2 rows, {nsrc} sources, addend {add}, {T} rows, rank {rank}, {how}: differs from _arn2 on every row")
                if lo > 0 and int((out[0, :lo].view(torch.int16) != 0x7FC1).sum()) or hi < T and int((out[0, hi:].view(torch.int16) != 0x7FC1).sum()):
                    raise ValueError(f"_arn2 rows, {T} rows, rank {rank}, {how}: wrote outside its rows")
                n += 1
            graph.reset()
            del graph, out
        del src, ref
    torch.cuda.synchronize(dev)
    return n


def _same16(a, b):
    return bool(torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)))


def _local_checks(layer, dev):
    """This rank: the windowed conv, ARX on row slices and the FP8E split kernels against today's kernels (bits)."""
    from bv_core import arn, scn
    from bv_moe import f8e_ink as f8e
    g = torch.Generator(device=dev).manual_seed(4401)
    n = 0
    # conv window vs scn on every row
    for T in (12296, 24576 + 40):
        conv = layer.attn_sconv
        w = conv._weight_2d()
        cache = (torch.randn((6, 3, WIDTH), generator=g, device=dev) * 3).to(torch.bfloat16)
        lens = [5, 1, 0, T // 2 - 7, 2, T - (5 + 1 + 0 + T // 2 - 7 + 2)]
        cu = torch.tensor([0] + torch.tensor(lens).cumsum(0).tolist(), dtype=torch.int64, device=dev)
        idx = torch.tensor([1, 2, 0, 3, 4, 5], dtype=torch.int64, device=dev)
        mask = torch.tensor([True, False, True, True, True, True], device=dev)
        x = (torch.randn((T, WIDTH), generator=g, device=dev) * 3).to(torch.bfloat16)
        si = torch.zeros(T, dtype=torch.int32, device=dev)
        for unroll in (4, 8):
            for blocks in (256, 512):
                ref = torch.full((T, WIDTH), float("nan"), dtype=torch.bfloat16, device=dev)
                args = (x, w, None, cache, idx, mask, cu, si, ref, T, x.stride(0), *w.stride(), *cache.stride(), WIDTH, 4, WIDTH, False, True, (4 + 1) ** -0.5, 16, 128)
                _S.plain.get("scn_launch", scn.launch)(args, 0, None, None, blocks, unroll)
                for rank in (0, 1):
                    lo, hi = own(T, rank)
                    out = torch.full((T, WIDTH), float("nan"), dtype=torch.bfloat16, device=dev)
                    scn_window((*args[:8], out, *args[9:]), blocks, unroll, lo, hi)
                    if not _same16(out[lo:hi], ref[lo:hi]):
                        raise ValueError(f"conv window {T} rows, rank {rank}, launch {blocks, unroll}: differs from scn")
                    n += 1
    # ARX on row slices vs arn.launch(exact=3) on every row
    norm = layer.mlp_norm
    for nsrc, add in ((2, True), (3, True), (3, False), (4, True)):
        T = 20000 + 24 * nsrc
        src = [(torch.randn((T, WIDTH), generator=g, device=dev) * torch.exp(torch.rand((T, 1), generator=g, device=dev) * 3 - 1)).to(torch.bfloat16) for _ in range(nsrc + 1)]
        q = torch.randn((1, WIDTH), generator=g, device=dev) * 0.02
        addend = src[nsrc] if add else None
        ref = arn.launch(src[:nsrc], addend, q, (norm,), exact=3)
        for rank in (0, 1):
            lo, hi = own(T, rank)
            out = torch.full((1, T, WIDTH), float("nan"), dtype=torch.bfloat16, device=dev)
            arx_rows(src[:nsrc], addend, q, norm, out, lo, hi)
            if not _same16(out[0, lo:hi], ref[0, lo:hi]):
                raise ValueError(f"ARX rows {nsrc} sources, addend {add}, rank {rank}: differs from ARX on every row")
            n += 1
    # FP8E split (both ranks' halves on this GPU, crossed regions) vs _fq8v on every token
    loc = [_test_regions(dev), _test_regions(dev)]
    for tokens in (4096 + 37, 8192):       # the kernels do not depend on the size; small operands (boot headroom)
        for rank in (0, 1):
            plan, ids, src2dst, _ = f8e._synthetic_plan(tokens, rank, g, dev)
            x = (torch.randn((tokens, WIDTH), generator=g, device=dev) * torch.exp(torch.randn((tokens, 1), generator=g, device=dev))).to(torch.bfloat16)
            ref_c = f8e.Call(None, plan, src2dst, tokens, dev)
            a0 = torch.zeros((tokens * TOP_K + f8e.GROUPS * f8e.ALIGN, WIDTH), dtype=torch.float8_e4m3fn, device=dev)
            s0 = f8e._scales_buf(None, WIDTH, dev, fill=1.0, rows=tokens * TOP_K + f8e.GROUPS * f8e.ALIGN)
            m0 = torch.ones(tokens + 1, dtype=torch.float32, device=dev)
            ba, bb = f8e.tiles2(WIDTH)
            f8e._fq8v[(tokens,)](x, m0, src2dst, plan.offsets, ref_c.pos, a0, s0, x.stride(0), s0.stride(0), s0.stride(1), f8e.GROUPS, WIDTH, TOP_K, ba, bb, f8e.FAST_E2M1,
                                 num_warps=f8e.FQ8_WARPS, enable_fp_fusion=False)
            a1, s1 = torch.zeros_like(a0), torch.ones_like(s0)
            peer_rank = 1 - rank
            # the peer's half first, as the peer would: its _fq8o pushes its tokens' codes into this rank's regions
            fq8o = _fq8o
            plo, phi = own(tokens, peer_rank)
            scratch_a, scratch_s = torch.zeros_like(a0), torch.ones_like(s0)
            scratch_m = torch.ones(tokens + 1, dtype=torch.float32, device=dev)
            fq8o[(phi - plo,)](x, scratch_m, src2dst, plan.offsets, ref_c.pos, scratch_a, scratch_s, loc[rank]["cx"], loc[rank]["cs"], loc[rank]["ca"], plo, x.stride(0), scratch_s.stride(0), scratch_s.stride(1),
                               f8e.GROUPS, WIDTH, TOP_K, ba, bb, f8e.FAST_E2M1, num_warps=f8e.FQ8_WARPS, enable_fp_fusion=False)
            pair = Pair(rank, loc[rank], loc[peer_rank], lambda ch: None, lambda ch: None)
            m1 = quantize_split(pair, x, plan, src2dst, a1, s1, ref_c.pos)
            live = int(plan.offsets[-1] - plan.offsets[0])
            pos = ref_c.pos[:live].long()
            if not (torch.equal(a1[pos].view(torch.uint8), a0[pos].view(torch.uint8)) and torch.equal(s1[pos], s0[pos])
                    and torch.equal(m1[:tokens].view(torch.int32), m0[:tokens].view(torch.int32))):
                raise ValueError(f"FP8E split {tokens} tokens, rank {rank}: differs from _fq8v")
            n += 1
            del a0, s0, a1, s1, scratch_a, scratch_s
    del loc
    torch.cuda.synchronize(dev)
    return n


def _test_regions(dev):
    _, total = _layout()
    return _views(torch.zeros(total, dtype=torch.uint8, device=dev))


def _gate_sizes(gate, dev, agree):
    """Router rows checked: for every size of FP8E's range, the gate on this rank's rows equals those rows of the gate on
    every row (weights and ids, bits); ranks agree; the sizes both ranks pass are served."""
    from bv_moe import f8e_ink as f8e, rtk
    from bv_moe import nodes as impl_moe
    stock = impl_moe._stock_module()
    lo_t, hi_t = f8e.MIN_TOKENS, f8e.MAX_TOKENS
    g = torch.Generator(device=dev).manual_seed(4402)
    x = (torch.randn((hi_t, WIDTH), generator=g, device=dev) * torch.exp(torch.randn((hi_t, 1), generator=g, device=dev))).to(torch.bfloat16)
    sizes = list(range(lo_t, hi_t + 1, GATE_STEP))
    bad = torch.zeros(len(sizes), dtype=torch.float32, device=dev)
    plain = type(gate).forward.__get__(gate)
    with rtk.routed(stock):
        for i, rows in enumerate(sizes):
            lo, hi = own(rows, _S.rank)
            wf, idf = plain(x[:rows])
            wh, idh = plain(x[lo:hi])
            if wh.dtype is not torch.float32 or idh.dtype is not torch.int32 or wf.dtype is not torch.float32:
                raise ValueError(f"router dtypes {wf.dtype} / {idf.dtype}")
            bad[i] = ((wf[lo:hi].view(torch.int32) != wh.view(torch.int32)).any() | (idf[lo:hi] != idh).any()).float()
    for group in agree:
        bad, _ = group(bad)
    ok = [rows for rows, b in zip(sizes, bad.tolist()) if b < 0.5]
    return set(ok), len(sizes)


def _pair_checks(layer, dev):
    """Both ranks: AR1 reduce-scatter vs AR1 on every row (own rows, slots empty after), the conv rows from the peer, the
    routes / codes exchanges and a completion, against what the peer holds (each rank knows the peer's inputs)."""
    from bv_core import arf
    pair = _pair()
    n = 0
    wo = layer.attn.wo_ud
    k = wo.weight.shape[1]
    from bv_core import zca
    ybuf = zca._S.buf[1]
    recv, peer, seq, grid = arf._S.recv["AR1"].data_ptr(), arf._S.peer["AR1"], arf._S.seq["AR1"].data_ptr(), arf._S.grid["AR1"]
    for rows in AR1_CHECK:
        xs = []
        for r in (0, 1):
            gr = torch.Generator(device=dev).manual_seed(4410 + rows + r)
            xs.append((torch.randn((rows, k), generator=gr, device=dev) * torch.exp(torch.randn((rows, 1), generator=gr, device=dev))).to(torch.bfloat16))
        mine = xs[_S.rank]
        view = ybuf[: rows * WIDTH].view(rows, WIDTH)
        for rep in range(2):
            _S.hdl.barrier(channel=CH_B)
            _S.plain.get("launch1", arf.launch1)(wo.weight, mine + 0, view, rep)
            ref = view.clone()
            view.view(torch.int16).fill_(0x7FC1)
            _S.hdl.barrier(channel=CH_B)
            edge = own(rows, 0)[1]
            ar1_rs(wo.weight, mine + 0, view, rep + 1, edge, arf._S.rank, recv, peer, seq, grid, arf.TIMEOUT_MS)
            lo, hi = own(rows, _S.rank)
            if not _same16(view[lo:hi], ref[lo:hi]):
                raise ValueError(f"AR1 reduce-scatter {rows} rows, repeat {rep}: {int((view[lo:hi].view(torch.int16) != ref[lo:hi].view(torch.int16)).sum())} values differ from AR1")
            # the conv rows: every row the gather may copy is the peer's sum (ref); the others stay this rank's
            torch.cuda.synchronize(dev)
            _S.hdl.barrier(channel=CH_B)
            lens = [3, 1, rows // 3, 2, rows - (3 + 1 + rows // 3 + 2)]
            qsl = torch.tensor([0] + torch.tensor(lens).cumsum(0).tolist(), dtype=torch.int32, device=dev)
            track = torch.tensor([[rows // 2 - 1, rows // 2, rows // 2 + 1], [5, 6, 7]], dtype=torch.int64, device=dev)
            before = view.clone()
            pair.signal(CH_A)
            pair.wait(CH_A)
            gather(pair, view, rows, qsl, track)
            torch.cuda.synchronize(dev)
            need = set()
            for b in range(len(lens)):
                s, e = int(qsl[b]), int(qsl[b + 1])
                need.update(r for r in range(max(s, e - 3), e))
            need.update(int(t) for t in track.flatten().tolist())
            need.update(range(max(lo - 3, 0), lo) if lo > 0 else ())
            plo, phi = own(rows, 1 - _S.rank)
            want = before.clone()
            idx = sorted(r for r in need if plo <= r < phi)
            if idx:
                it = torch.tensor(idx, device=dev)
                want[it] = ref[it]
            if not _same16(view, want):
                raise ValueError(f"conv rows from the peer, {rows} rows: differ")
            _S.hdl.barrier(channel=CH_B)
            n += 1
    torch.cuda.synchronize(dev)
    left = int((arf._S.recv["AR1"] != -1).sum())
    if left:
        raise ValueError(f"{left} AR1 receive words are not empty after the reduce-scatter checks")
    # routes / codes / completion exchanges: each rank's inputs are seeded by rank, so each knows the peer's
    for rows in (18432 + 40, 32768):
        lo, hi = own(rows, _S.rank)
        full_w, full_i = [], []
        for r in (0, 1):
            gr = torch.Generator(device=dev).manual_seed(4420 + rows + r)
            full_w.append(torch.rand((rows, TOP_K), generator=gr, device=dev))
            full_i.append(torch.randint(0, 128, (rows, TOP_K), generator=gr, device=dev, dtype=torch.int32))
        want_w = torch.cat([full_w[0][: own(rows, 0)[1]], full_w[1][own(rows, 1)[0]:]])
        want_i = torch.cat([full_i[0][: own(rows, 0)[1]], full_i[1][own(rows, 1)[0]:]])
        _S.hdl.barrier(channel=CH_B)
        w, i = exchange_routes(pair, rows, full_w[_S.rank][lo:hi], full_i[_S.rank][lo:hi])
        torch.cuda.synchronize(dev)
        if not (torch.equal(w.view(torch.int32), want_w.view(torch.int32)) and torch.equal(i, want_i)):
            raise ValueError(f"routes exchange {rows} rows: differs")
        xr = []
        for r in (0, 1):
            gr = torch.Generator(device=dev).manual_seed(4430 + rows + r)
            xr.append((torch.randn((rows, WIDTH), generator=gr, device=dev)).to(torch.bfloat16))
        want_x = torch.cat([xr[0][: own(rows, 0)[1]], xr[1][own(rows, 1)[0]:]])
        x = xr[_S.rank].clone()
        _S.hdl.barrier(channel=CH_B)
        complete(pair, x)
        torch.cuda.synchronize(dev)
        if not _same16(x, want_x):
            raise ValueError(f"completion {rows} rows: differs")
        n += 2
    # codes exchange: the split quantize on both ranks vs _fq8v on every token (one x for both ranks, this rank's plan)
    from bv_moe import f8e_ink as f8e
    for tokens in (4096 + 37, 8192):
        gr = torch.Generator(device=dev).manual_seed(4440 + tokens)
        x = (torch.randn((tokens, WIDTH), generator=gr, device=dev) * torch.exp(torch.randn((tokens, 1), generator=gr, device=dev))).to(torch.bfloat16)
        gp = torch.Generator(device=dev).manual_seed(4450 + tokens + _S.rank)
        plan, ids, src2dst, _ = f8e._synthetic_plan(tokens, _S.rank, gp, dev)
        c = f8e.Call(None, plan, src2dst, tokens, dev)
        a0 = torch.zeros((tokens * TOP_K + f8e.GROUPS * f8e.ALIGN, WIDTH), dtype=torch.float8_e4m3fn, device=dev)
        s0 = f8e._scales_buf(None, WIDTH, dev, fill=1.0, rows=tokens * TOP_K + f8e.GROUPS * f8e.ALIGN)
        m0 = torch.ones(tokens + 1, dtype=torch.float32, device=dev)
        ba, bb = f8e.tiles2(WIDTH)
        f8e._fq8v[(tokens,)](x, m0, src2dst, plan.offsets, c.pos, a0, s0, x.stride(0), s0.stride(0), s0.stride(1), f8e.GROUPS, WIDTH, TOP_K, ba, bb, f8e.FAST_E2M1,
                             num_warps=f8e.FQ8_WARPS, enable_fp_fusion=False)
        a1, s1 = torch.zeros_like(a0), torch.ones_like(s0)
        _S.hdl.barrier(channel=CH_B)
        m1 = quantize_split(pair, x, plan, src2dst, a1, s1, c.pos)
        torch.cuda.synchronize(dev)
        live = int(plan.offsets[-1] - plan.offsets[0])
        pos = c.pos[:live].long()
        if not (torch.equal(a1[pos].view(torch.uint8), a0[pos].view(torch.uint8)) and torch.equal(s1[pos], s0[pos])
                and torch.equal(m1[:tokens].view(torch.int32), m0[:tokens].view(torch.int32))):
            raise ValueError(f"split quantize {tokens} tokens: differs from _fq8v on every token")
        n += 1
        del a0, s0, a1, s1
    _S.hdl.barrier(channel=CH_B)
    return n


def prepare(layer, agree, capturing, agreed):
    """Once per process, from lpn._prepare_ovl right after spe.prepare (every rank alike)."""
    if _S.ok is not None or capturing():
        return
    import torch.distributed._symmetric_memory as symm_mem
    from bv_core import arf, gbench, spe, symm, zca
    from bv_moe import f8e_ink
    dev = layer.controller_weights[0].device
    pre = [(SPF_ON, "SPF_ON is off"), (arf._S.ok is True, "AR1 is off"), (spe._S.ok is True, "SPE is off"), (f8e_ink._S.ok is True, "FP8E is off"),
           (zca._S.buf is not None, "no ZCA buffer")]
    state = [all(ok for ok, _ in pre), next((why for ok, why in pre if not ok), "")]

    def stage(fn):
        if not state[0]:
            agreed(False, state[1], agree, dev)
            return None
        got = None
        try:
            got = fn()
        except Exception as exc:
            state[0], state[1] = False, f"{type(exc).__name__}: {str(exc)[:240]}"
        state[0], state[1] = agreed(state[0], state[1], agree, dev)
        return got

    def kernels():
        m = module("AR1S")
        module(("SCN", 4))
        module(("SCN", 8))
        if int(m.grid()) != arf._S.grid["AR1"] or int(m.words()) != arf._S.words["AR1"]:
            raise ValueError(f"AR1S grid / words {int(m.grid())} / {int(m.words())} are not AR1's")

    def bind():
        _, total = _layout()
        _S.name, _S.rank = spe._S.name, spe._S.rank
        if arf._S.rank != _S.rank:
            raise ValueError("AR1's rank is not SPE's")
        with torch.inference_mode(False), torch.no_grad():
            _S.raw = symm_mem.empty(total, dtype=torch.uint8, device=dev)
        with symm.no_multicast():
            _S.hdl = symm_mem.rendezvous(_S.raw, _S.name)
        if int(_S.hdl.rank) != _S.rank:
            raise ValueError("SPF's rank is not SPE's")
        _S.peer = _S.hdl.get_buffer(1 - _S.rank, (total,), torch.uint8)
        _S.reg, _S.preg = _views(_S.raw), _views(_S.peer)
        ybuf = zca._S.buf[1]
        tp = arf._parallel().attn_tp_group.device_group.group_name
        with symm.no_multicast():
            yh = symm_mem.rendezvous(ybuf, tp)
        _S.ybase = ybuf.data_ptr()
        _S.ypeer = yh.get_buffer(1 - _S.rank, (ybuf.numel(),), torch.bfloat16)

    def release():
        torch.cuda.synchronize(dev)
        gbench._empty()

    stage(kernels)
    nl = stage(lambda: _local_checks(layer, dev))
    release()
    stage(bind)
    sizes = stage(lambda: _gate_sizes(layer.mlp.gate, dev, agree))
    release()
    np_ = stage(lambda: _pair_checks(layer, dev))
    release()
    # r4spf2: loop visits SPI splits; agreed apart (a failure here keeps SPF on the pass-1 visits)
    sok, swhy, ns = bool(state[0] and SPF_SPI), "" if SPF_SPI else "SPF_SPI is off", 0
    if not state[0]:
        swhy = "SPF is off"
    if sok:
        try:
            ns = _spi_check(layer, dev)
        except Exception as exc:
            sok, swhy = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    sok, swhy = agreed(sok, swhy, agree, dev)
    _S.spi_ok, _S.spi_why = bool(sok), (f"{ns} SPI MLP sides without the push equal to the unsplit steps" if sok else swhy)
    release()
    # r4spf3: the ZCA two-shot as a reduce-scatter; agreed apart (a failure keeps phases 1 and 2)
    zok, zwhy, nz = bool(state[0] and SPF_ZRS), "" if SPF_ZRS else "SPF_ZRS is off", 0
    if not state[0]:
        zwhy = "SPF is off"
    if zok:
        try:
            nz = _zrs_check(dev)
        except Exception as exc:
            zok, zwhy = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    zok, zwhy = agreed(zok, zwhy, agree, dev)
    _S.zrs_ok, _S.zrs_why = bool(zok), (f"{nz} two-rank reduce-scatters equal to the two-shot" if zok else zwhy)
    release()
    # r4x05: _arn2 on this rank's rows; agreed apart (a failure keeps today's behaviour: those visits are not served)
    aok, awhy, na = bool(state[0] and SPF_ARN2), "" if SPF_ARN2 else "SPF_ARN2 is off", 0
    if not state[0]:
        awhy = "SPF is off"
    if aok:
        try:
            na = _arn2_check(layer, dev)
        except Exception as exc:
            aok, awhy = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    aok, awhy = agreed(aok, awhy, agree, dev)
    _S.arn2_ok, _S.arn2_why = bool(aok), (f"{na} _arn2 row launches (eager, repeat, graph replay) equal to _arn2 on every row" if aok else awhy)
    release()
    _S.eq = bool(state[0])
    if state[0]:
        _S.sizes = sizes[0]
        _install()
    _S.ok = bool(state[0] and _S.sizes)
    _S.why = state[1] if not state[0] else (f"{nl} local + {np_} two-rank checks bit-equal to today's kernels / AR1; router rows equal at "
                                            f"{len(sizes[0])} of {sizes[1]} sizes; SPI split visits {'ON' if _S.spi_ok else 'OFF'} ({_S.spi_why}); ZCA reduce-scatter {'ON' if _S.zrs_ok else 'OFF'} ({_S.zrs_why}); _arn2 rows {'ON' if _S.arn2_ok else 'OFF'} ({_S.arn2_why})")
    if not _S.ok:
        _S.raw = _S.peer = _S.hdl = None
        _S.reg, _S.preg = {}, {}
    gbench._empty()
    say(f"SPF {'ON' if _S.ok else 'OFF (today path)'}: {_S.why}")


def status():
    return (f"{_S.ok} ({_S.why}); served {_S.served} (SPI split {_S.splits}), AR1 reduce-scatters {_S.rs}, ZCA reduce-scatters {_S.zrs}, conv rows gathered {_S.gathered}, conv windows {_S.windows}, "
            f"routers {_S.gated}, quantizes {_S.quantized}, completions {_S.recovered}{', off: ' + _S.off if _S.off else ''}")
