"""F8E (ink2x, our lever; see bv_moe/ink2x_provenance.py): the NVFP4 expert products of large prefill MoE
calls on FP8 tensor cores (DeepGEMM's m-grouped FP8 GEMM, psum layout), inside this bundle's own sorted MoE flow
(bv_base.moe_route): its routing, CUT's EP split (64 own + 8 boundary experts a rank), the combine and the EP sum stay
the base's. LOSSY by FP8 (E4M3) rounding of both operands: 2-3 % row error on the products (numbers in
bv_moe/ink2x_provenance.py).

One served call (tokens in [MIN_TOKENS, MAX_TOKENS], an NVFP4 module with CUT's plan on, i.e. GROUPS = 72 groups):
  layout   _lay: each group padded to ALIGN rows (DeepGEMM's psum convention: group g starts at align(end[g - 1]) and
           ends at ends[g] = pstart[g] + count[g]); the padded row of each local sorted position (pos) and of each
           source row (s2p, -1 when the row is not on this rank); the padded offsets (poffs) for the combine.
  acts     _fq8: per token, the base's NVFP4 fake quantization (stock _nvfp4_values on the two tiles of
           fake_quant_sorted: the same BF16 values as its xs), then E4M3 codes with a power-of-two scale per 128
           columns, written at the padded rows of the token's local routes (as fake_quant_sorted writes its xs rows).
  weights  _dec8: the base's own NVFP4 -> BF16 unpack arithmetic (bv_base.grouped._pairs / _scaled: bit for bit the
           BF16 weight its BF16 GEMMs read) times 2^-e of the weight's 128 x 128 tile (exact), rounded to E4M3 (RNE).
           Codes are decoded per call into the base's MoE scratch (w13 at byte 0, w2 behind it: 382 + 191 MB of its
           764 MB; nothing persistent but the tile scales, ~140 KB a layer). Tile exponents are fixed at prepare.
  w13      DeepGEMM FP8 grouped product -> BF16 [M_CAP, 2304] (only the groups' rows are written).
  swiglu   _sw8: stock _scaled_swiglu + _nvfp4_values (the base's _swiglu_fq_sorted arithmetic) on the padded acc row,
           the row amax at the source row (as the base), then E4M3 codes + power-of-two 1 x 128 scales at the padded
           row: w2's operand.
  w2       DeepGEMM FP8 grouped product -> BF16 [M_CAP, 2304] (padded rows).
  combine  the base's own (arf MP1 / spc3 / cut._sorted_partial_cut) through a plan whose offsets are the padded ones
           (first 0, last = the padded end) and whose src2dst is s2p (-1 outside this rank).
Hang rule: every kernel a served call launches is built, loaded and checked by prebuild() (Triton: one specialisation
each - runtime ints and index pointers not specialised; DeepGEMM: two kernels, a constant M = M_CAP rows, constant
group count and hint). prebuild runs in the tree-cache factory (after model load, before the scheduler's watchdog)
and, if the graph-capture warm-up's first call comes first, at the first NVFP4 layer's prepare; later prepares only
compute tile exponents (torch + the prebuilt decode). No host synchronisation inside a served call; capture-safe
(grids and buffer shapes from host ints only: M_CAP rows always).
Fail closed: F8E_ON False, prebuild's checks failing on a rank, a layer's decode probe failing, or CUT off for the
module -> the base's path, decided on both ranks alike (_agree) per module.
"""
from __future__ import annotations

import contextlib
import functools
import time
import traceback

import torch
import triton
import triton.language as tl
from sglang.kernels.ops.gemm.inkling2_marlin_sm90 import _row_scale, _scaled_swiglu
from sglang.kernels.ops.moe.inkling2_experts_sm90 import _block_error, _nvfp4_values
from bv_base.grouped import _pairs, _scaled
from bv_moe.swq3 import TILE, WARP, _block_max, _candidate, _e2m1, _quarter, _rcp

F8E_ON = True
F8E_W13 = True            # True: w13 and w2 on FP8 (real weights: MoE rows ~10 % off, the w13 error amplified by the
                          # hidden's NVFP4 re-quantization); False: w2 only (~3 %), the base's w13 + SwiGLU untouched
OVERLAP = True            # the per-call weight conversion as ovl side-stream jobs (in place of the base's BF16 unpack)
FAST_E2M1 = True          # _nvfp4_fast (swq3._e2m1, the base's magic-number RNE) in place of stock's where-chain
SW8_WARPS = 4             # warps of _sw8 / _fq8 programs (one row / token a program; H200: _fq8 fastest at 2)
FQ8_WARPS = 2
PT_FQ8V = True            # PT (r4pt): _fq8v in place of _fq8 (bit for bit; H200 32K: 188 vs 206 us)
PT_DEC8F = True           # PT: _dec8f in place of _dec8 (bit for bit; 292 vs 333 us a visit, w13 + w2)
PT_SIDE_MULT = 0          # PT: > 0 = ovl side-stream decode jobs on the persistent _dec8pf, MULT x SMs programs
SCM = True                # r4c1s: both products' activation scales column-major ([K / 128, M_CAP] memory, the
                          # [M_CAP, K / 128] view to DeepGEMM): DeepGEMM skips its per-call transpose_fp32 (15 + 12 us
                          # a 32K visit); same values, same bits (prebuild checks; failure -> row-major as before)
LAY2 = True               # r4x02: the call's padded layout by _lay2 (Pos per expert group) + _s2p (each route's padded
                          # row) in place of the p2s fill + _lay; the same int32 layout (checked), ~-49 us a 32K visit
LAY2_BLOCK = 1024         # r4x02: rows a _lay2 program per pass of its group loop
SW9 = True                # SwiGLU + NVFP4 + E4M3 in one pass laid out as the base's swq3 (a lane = a 16-column block,
                          # one warp, 4 rows a program): bit for bit _sw8's output (prebuild checks), fewer instructions
SWQ3_PATH = False         # True: SwiGLU + NVFP4 by the base's swq3 kernel on the padded rows, then _y8 to E4M3; H200
                          # (round 2): 485 + 189 us at 32K, 206 + 174 at 16K vs _sw8's 712 / 281 -> _sw8 (one pass)
MIN_TOKENS = 18432         # served MoE calls: tokens in [MIN_TOKENS, MAX_TOKENS]. H200 round 2 (decode on ovl), a visit:
                           # 32K -13..-15 %, 24K -16..-20 %, 20K -18 %, 18K -13 %, 16K +7..-5 % (the base's own 16K
                           # time varies with its boot-time MGX choice), 12K -1..+3 %, 8K +8 %
MAX_TOKENS = 32768         # the engine's prefill chunk (bv_base.engine.CHUNK)
TOP_K = 8
NN, K13, K2 = 2304, 2304, 1152
OWN, CUT_K = 64, 8
GROUPS = OWN + CUT_K       # CUT's plan: 64 own + 8 boundary experts
ALIGN = 128                # DeepGEMM's contiguous-layout alignment on SM90
M_CAP = MAX_TOKENS * TOP_K + GROUPS * ALIGN      # 271,360 rows: every served call's operand / output rows
HINT = (MAX_TOKENS * TOP_K // 2 // GROUPS + ALIGN - 1) // ALIGN * ALIGN   # 1,920: expected rows a group (constant)
WEIGHT_TOL = 0.08          # layer probe: FP8 weight rows against the base's BF16 rows (C: ~0.01-0.03 expected)
GEMM_TOL = 2e-2            # prebuild: DeepGEMM against torch on the same FP8 operands
LOW_E, HIGH_E = -100, 100  # power-of-two exponent clamp (zero / subnormal tiles -> codes 0)


class _S:
    ok = None              # prebuild verdict on this rank
    why = ""
    prebuilt = None
    mods = {}              # id(experts) -> Entry
    now = None             # Entry of the module in the current forward_moe (active)
    call = None
    served = 0
    probe = []
    off = []
    said = set()
    dg = None
    hint = True
    seconds = 0.0
    own = {}
    jobs = 0
    inline = 0
    pt_fq8v = None
    pt_dec8f = None
    pt_dec8pf = None
    pt_why = []
    pt_dec8f_w13 = None
    lay2 = None            # r4x02: LAY2's verdict, agreed by both ranks at the first NVFP4 prepare
    lay2_local = None      # r4x02: this rank's checks (prebuild eager / repeat, then prepare's graph replay)
    lay2_why = "not checked"
    nsm = 0
    scm = SCM              # r4c1s: the served scale layout (prebuild may turn it off)


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[ink2x f8e] {msg}", flush=True)


def _jit(nospec=(), noalign=()):
    """triton.jit with the given runtime ints and index pointers left unspecialised (one compile each: prebuild's)."""
    return triton.jit(do_not_specialize=tuple(nospec), do_not_specialize_on_alignment=tuple(noalign))


# ---------------------------------------------------------------------------------------------------- Triton kernels
@triton.jit
def _pow2(t):
    """(2^e, 2^-e) with e minimal such that t 2^-e <= 448 (E4M3's largest); t == 0 or tiny -> e = LOW_E."""
    bits = t.to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 0xFF) - 135 + ((bits & 0x7FFFFF) > 0x600000).to(tl.int32)
    e = tl.minimum(tl.maximum(e, -100), 100)
    return ((e + 127) << 23).to(tl.float32, bitcast=True), ((127 - e) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _nvfp4_fast(x, amax):
    """stock _nvfp4_values with its e2m1 rounding done by swq3._e2m1 (round to nearest even onto the e2m1 grid,
    saturating at 6: the same values as stock's _e2m1_round; prebuild checks the whole chain bit for bit)."""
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
    reconstructed6 = _e2m1(x * inverse6[:, None]) * scale6[:, None]
    reconstructed4 = _e2m1(x * inverse4[:, None]) * scale4[:, None]
    error6 = _block_error(x, reconstructed6 * outer_scale)
    error4 = _block_error(x, reconstructed4 * outer_scale)
    return tl.where((error4 < error6)[:, None], reconstructed4, reconstructed6)


@triton.jit
def _nvfp4(x, amax, FAST: tl.constexpr):
    if FAST:
        return _nvfp4_fast(x, amax)
    return _nvfp4_values(x, amax)


@triton.jit
def _e4m3_rows(y, W: tl.constexpr):
    """[W] values -> ([W] E4M3 codes, [W / 128] power-of-two scales) per 128 columns."""
    y2 = tl.reshape(y, (W // 128, 128))
    s, inv = _pow2(tl.max(tl.abs(y2), 1))
    return tl.reshape((y2 * inv[:, None]).to(tl.float8e4nv), (W,)), s


@_jit(nospec=("n_rows",), noalign=("Offsets", "Src2dst", "S2p", "Pos", "Ends", "POffs", "P2s"))
def _lay(Offsets, Src2dst, S2p, Pos, Ends, POffs, P2s, n_rows, NUM: tl.constexpr, NP: tl.constexpr,
         BLOCK: tl.constexpr):
    e_idx = tl.arange(0, NP)
    valid = e_idx < NUM
    starts = tl.load(Offsets + e_idx, mask=valid, other=0)
    stops = tl.load(Offsets + e_idx + 1, mask=valid, other=0)
    count = stops - starts
    padded = (count + 127) // 128 * 128
    pstart = tl.cumsum(padded, 0) - padded
    first = tl.load(Offsets)
    last = tl.load(Offsets + NUM)
    if tl.program_id(0) == 0:
        tl.store(Ends + e_idx, pstart + count, mask=valid)
        tl.store(POffs + e_idx, pstart, mask=valid)
        tl.store(POffs + NUM + tl.arange(0, 1), tl.sum(padded, 0) + tl.zeros((1,), tl.int32))
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = r < n_rows
    g = tl.load(Src2dst + r, mask=live, other=-1)
    local = live & (g >= first) & (g < last)
    e = tl.sum(((stops[None, :] <= g[:, None]) & valid[None, :]).to(tl.int32), 1)
    sel = e_idx[None, :] == e[:, None]
    pos = tl.sum(tl.where(sel, (pstart - starts)[None, :], 0), 1) + g
    tl.store(S2p + r, tl.where(local, pos, -1), mask=live)
    tl.store(Pos + (g - first), pos, mask=local)
    tl.store(P2s + pos, r, mask=local)


@_jit(nospec=("xstride", "srs", "scs"), noalign=("Amax", "Src2dst", "Offsets", "Pos"))
def _fq8(X, Amax, Src2dst, Offsets, Pos, Codes, Scales, xstride, srs, scs, NUM: tl.constexpr, K: tl.constexpr,
         TOP_K: tl.constexpr, BA: tl.constexpr, BB: tl.constexpr, FAST: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    ca = tl.arange(0, BA)
    cb = BA + tl.arange(0, BB)
    xa = tl.load(X + token * xstride + ca).to(tl.float32)
    xb = tl.load(X + token * xstride + cb).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(xa), 0), tl.max(tl.abs(xb), 0))
    tl.store(Amax + token, amax)
    ya = tl.reshape(_nvfp4(tl.reshape(xa, (BA // 16, 16)), amax, FAST), (BA,)).to(tl.bfloat16).to(tl.float32)
    yb = tl.reshape(_nvfp4(tl.reshape(xb, (BB // 16, 16)), amax, FAST), (BB,)).to(tl.bfloat16).to(tl.float32)
    qa, sa = _e4m3_rows(ya, BA)
    qb, sb = _e4m3_rows(yb, BB)
    first = tl.load(Offsets)
    last = tl.load(Offsets + NUM)
    for k in tl.static_range(TOP_K):
        g = tl.load(Src2dst + token * TOP_K + k)
        if (g >= first) & (g < last):
            o = tl.load(Pos + (g - first)).to(tl.int64)
            tl.store(Codes + o * K + ca, qa)
            tl.store(Codes + o * K + cb, qb)
            tl.store(Scales + o * srs + tl.arange(0, BA // 128) * scs, sa)
            tl.store(Scales + o * srs + (BA // 128 + tl.arange(0, BB // 128)) * scs, sb)


@_jit(nospec=("start", "srs", "scs"), noalign=("Dst2src", "Offsets", "Pos", "Ids", "Gammas", "XAmax", "WAmax", "WDen",
                                            "YAmax"))
def _sw8(Acc, Dst2src, Offsets, Pos, Ids, Gammas, XAmax, WAmax, WDen, Codes, Scales, YAmax, start, srs, scs,
         NUM: tl.constexpr, TOP_K: tl.constexpr, N: tl.constexpr, BA: tl.constexpr, BB: tl.constexpr,
         GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr, FAST: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)
    lo = tl.load(Offsets)
    if lo + i >= tl.load(Offsets + NUM):
        return
    src = tl.load(Dst2src + lo + i).to(tl.int64)
    expert = tl.load(Ids + src) - start
    scale = _row_scale(XAmax, WAmax, WDen, expert, src // TOP_K)
    gamma = tl.load(Gammas + src)
    r = tl.load(Pos + i).to(tl.int64)
    ca = tl.arange(0, BA)
    cb = BA + tl.arange(0, BB)
    ya = _scaled_swiglu(Acc, r, ca, ca < N, scale, gamma, N, GATE_CAP, UP_CAP)
    yb = _scaled_swiglu(Acc, r, cb, cb < N, scale, gamma, N, GATE_CAP, UP_CAP)
    amax = tl.maximum(tl.max(tl.abs(ya), 0), tl.max(tl.abs(yb), 0))
    tl.store(YAmax + src, amax)
    qa = tl.reshape(_nvfp4(tl.reshape(ya, (BA // 16, 16)), amax, FAST), (BA,)).to(tl.bfloat16).to(tl.float32)
    qb = tl.reshape(_nvfp4(tl.reshape(yb, (BB // 16, 16)), amax, FAST), (BB,)).to(tl.bfloat16).to(tl.float32)
    ca8, sa = _e4m3_rows(qa, BA)
    cb8, sb = _e4m3_rows(qb, BB)
    tl.store(Codes + r * N + ca, ca8)
    tl.store(Codes + r * N + cb, cb8)
    tl.store(Scales + r * srs + tl.arange(0, BA // 128) * scs, sa)
    tl.store(Scales + r * srs + (BA // 128 + tl.arange(0, BB // 128)) * scs, sb)


@_jit(nospec=("srs", "scs"), noalign=("Offsets", "Pos"))
def _h8(H, Offsets, Pos, Codes, Scales, srs, scs, NUM: tl.constexpr, N: tl.constexpr, BA: tl.constexpr,
        BB: tl.constexpr):
    """w2-only mode: the base's hidden row i (BF16 NVFP4 values, sorted) as E4M3 codes + 1 x 128 power-of-two scales at
    its padded row."""
    i = tl.program_id(0).to(tl.int64)
    if tl.load(Offsets) + i >= tl.load(Offsets + NUM):
        return
    r = tl.load(Pos + i).to(tl.int64)
    ca = tl.arange(0, BA)
    cb = BA + tl.arange(0, BB)
    qa, sa = _e4m3_rows(tl.load(H + i * N + ca).to(tl.float32), BA)
    qb, sb = _e4m3_rows(tl.load(H + i * N + cb).to(tl.float32), BB)
    tl.store(Codes + r * N + ca, qa)
    tl.store(Codes + r * N + cb, qb)
    tl.store(Scales + r * srs + tl.arange(0, BA // 128) * scs, sa)
    tl.store(Scales + r * srs + (BA // 128 + tl.arange(0, BB // 128)) * scs, sb)


@triton.jit
def _vals(y0, y1, y2, y3, block_max, amax, outer):
    """swq3._store_block's arithmetic (stock's NVFP4 choice between the /6 and /4 block scales) without its store: the
    16 NVFP4 values of each lane's block, as the BF16 values the base stores."""
    encoder = tl.minimum(tl.div_rn(1536.0, amax), 3.4028234663852886e38)
    decoder = tl.div_rn(1.0, encoder)
    a0, a1, a2, a3, error6 = _candidate(y0, y1, y2, y3, block_max, encoder * (1.0 / 6.0), decoder, outer)
    b0, b1, b2, b3, error4 = _candidate(y0, y1, y2, y3, block_max, encoder * 0.25, decoder, outer)
    c4 = (error4 < error6)[:, None]
    return (tl.where(c4, b0, a0).to(tl.bfloat16).to(tl.float32), tl.where(c4, b1, a1).to(tl.bfloat16).to(tl.float32),
            tl.where(c4, b2, a2).to(tl.bfloat16).to(tl.float32), tl.where(c4, b3, a3).to(tl.bfloat16).to(tl.float32))


@triton.jit
def _put8(Codes, Scales, offset, soffset, live, v0, v1, v2, v3, lane):
    """A lane's 16 values (4 x [WARP, 4]) as E4M3 at offset; the 128-column tile = 8 lanes: its power-of-two scale
    (_pow2 of the tile's max) stored by the tile's first lane at soffset."""
    t = tl.max(tl.reshape(_block_max(v0, v1, v2, v3), (WARP // 8, 8)), 1)
    s, inv = _pow2(t)
    inv = tl.reshape(tl.broadcast_to(inv[:, None], (WARP // 8, 8)), (WARP,))[:, None]
    s = tl.reshape(tl.broadcast_to(s[:, None], (WARP // 8, 8)), (WARP,))
    ptr = Codes + offset[:, None] + tl.arange(0, 4)[None, :]
    lead = (lane % 8) == 0
    if live is None:
        tl.store(ptr, (v0 * inv).to(tl.float8e4nv))
        tl.store(ptr + 4, (v1 * inv).to(tl.float8e4nv))
        tl.store(ptr + 8, (v2 * inv).to(tl.float8e4nv))
        tl.store(ptr + 12, (v3 * inv).to(tl.float8e4nv))
        tl.store(Scales + soffset, s, mask=lead)
    else:
        tl.store(ptr, (v0 * inv).to(tl.float8e4nv), mask=live[:, None])
        tl.store(ptr + 4, (v1 * inv).to(tl.float8e4nv), mask=live[:, None])
        tl.store(ptr + 8, (v2 * inv).to(tl.float8e4nv), mask=live[:, None])
        tl.store(ptr + 12, (v3 * inv).to(tl.float8e4nv), mask=live[:, None])
        tl.store(Scales + soffset, s, mask=lead & live)


@_jit(nospec=("start", "srs", "scs"), noalign=("Dst2src", "Offsets", "Pos", "Ids", "Gammas", "XAmax", "WAmax", "WDen",
                                            "YAmax"))
def _sw9(X, Dst2src, Offsets, Pos, Ids, Gammas, XAmax, WAmax, WDen, Codes, Scales, YAmax, start, srs, scs,
         NUM: tl.constexpr,
         TOP_K: tl.constexpr, N: tl.constexpr, ROWS: tl.constexpr, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr):
    """_sw8's output (SwiGLU of the padded acc row, stock's NVFP4 re-quantization, E4M3 1 x 128 at the padded row, the
    row amax at the source row) laid out as the base's swq3._swiglu_fq3_sorted: one warp, ROWS sorted rows a program,
    a lane = one 16-column NVFP4 block of tiles a / b (columns 0..1023), the 128-column tails of the ROWS rows together
    (TAIL lanes a row). Its SwiGLU (_quarter) and block choice (_candidate) are swq3's (stock's arithmetic)."""
    TAIL: tl.constexpr = WARP // ROWS
    first = tl.program_id(0).to(tl.int64) * ROWS
    lo = tl.load(Offsets).to(tl.int64)
    live = tl.load(Offsets + NUM).to(tl.int64) - lo - first
    if live <= 0:
        return
    rcp = _rcp(1536.0 * tl.load(WDen))
    lane = tl.arange(0, WARP)
    tail_row = lane // TAIL
    tail_live = tail_row < live
    tail_src = tl.load(Dst2src + lo + first + tail_row, mask=tail_live, other=0).to(tl.int64)
    tail_p = tl.load(Pos + first + tail_row, mask=tail_live, other=0).to(tl.int64)
    tail_expert = tl.load(Ids + tail_src, mask=tail_live, other=0) - start
    tail_scale = (tl.load(XAmax + tail_src // TOP_K, mask=tail_live, other=0) *
                  tl.load(WAmax + tail_expert, mask=tail_live, other=0)) * rcp
    tail_gamma = tl.load(Gammas + tail_src, mask=tail_live, other=0)
    tail_x = tail_p * (2 * N) + 2 * (N - 16 * TAIL) + 32 * (lane % TAIL)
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
            p = tl.load(Pos + row).to(tl.int64)
            expert = tl.load(Ids + src) - start
            scale = (tl.load(XAmax + src // TOP_K) * tl.load(WAmax + expert)) * rcp
            gamma = tl.load(Gammas + src)
            x = p * (2 * N) + 32 * lane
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
            va0, va1, va2, va3 = _vals(a0, a1, a2, a3, a_max, amax, outer)
            _put8(Codes, Scales, p * N + 16 * lane, p * srs + (lane // 8) * scs, None, va0, va1, va2, va3, lane)
            vb0, vb1, vb2, vb3 = _vals(b0, b1, b2, b3, b_max, amax, outer)
            _put8(Codes, Scales, p * N + TILE + 16 * lane, p * srs + (TILE // 128 + lane // 8) * scs, None, vb0, vb1,
                  vb2, vb3, lane)
    vt0, vt1, vt2, vt3 = _vals(t0, t1, t2, t3, tail_max, tail_amax, (tail_amax * (1.0 / 1536.0))[:, None])
    _put8(Codes, Scales, tail_p * N + (N - 16 * TAIL) + 16 * (lane % TAIL), tail_p * srs + ((N - 16 * TAIL) // 128) * scs,
          tail_live, vt0, vt1, vt2, vt3, lane)


@_jit(nospec=("srs", "scs"), noalign=("POffs",))
def _y8(Y, POffs, Codes, Scales, srs, scs, NUM: tl.constexpr, N: tl.constexpr, BA: tl.constexpr, BB: tl.constexpr):
    """SWQ3_PATH: padded row r < POffs[NUM] of swq3's BF16 hidden -> E4M3 codes + 1 x 128 power-of-two scales (padding
    rows too: never read by the w2 product)."""
    r = tl.program_id(0).to(tl.int64)
    if r >= tl.load(POffs + NUM):
        return
    ca = tl.arange(0, BA)
    cb = BA + tl.arange(0, BB)
    qa, sa = _e4m3_rows(tl.load(Y + r * N + ca).to(tl.float32), BA)
    qb, sb = _e4m3_rows(tl.load(Y + r * N + cb).to(tl.float32), BB)
    tl.store(Codes + r * N + ca, qa)
    tl.store(Codes + r * N + cb, qb)
    tl.store(Scales + r * srs + tl.arange(0, BA // 128) * scs, sa)
    tl.store(Scales + r * srs + (BA // 128 + tl.arange(0, BB // 128)) * scs, sb)


@_jit(nospec=("first",), noalign=("Inv",))
def _dec8(Words, Scales, Inv, Out, first, N: tl.constexpr, K: tl.constexpr, R: tl.constexpr):
    """bv_base.grouped._unpack's words / scales reads and BF16 arithmetic (bit for bit its BF16 weight), then x 2^-e of
    the 128 x 128 tile and E4M3 (RNE): a program writes 64 N rows x 128 K columns = one tile's quarter-half."""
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
    v = _scaled(h, s2)
    slot = first + e
    inv = tl.load(Inv + (slot * (N // 128) + tile // 2) * (K // 128) + r0 // 8)
    lo = ((v << 16).to(tl.float32, bitcast=True) * inv).to(tl.float8e4nv)
    hi = ((v & -65536).to(tl.float32, bitcast=True) * inv).to(tl.float8e4nv)
    q8 = tl.reshape(tl.join(lo, hi), (64, R * 16))
    n = (tile * 64 + nl).to(tl.int64)
    k = r0 * 16 + tl.arange(0, R * 16)
    tl.store(Out + slot * N * K + n[:, None] * K + k[None, :], q8)



@_jit(noalign=("Offsets", "Pos"))
def _lay2(Offsets, Pos, Ends, POffs, NUM: tl.constexpr, NP: tl.constexpr, BLOCK: tl.constexpr):
    """r4x02: _lay's Pos / Ends / POffs. Program (j, c): the sorted rows i of group j from Offsets[j] + c * BLOCK, then
    every num_programs(1) * BLOCK rows to the group's end (any group size); Pos[i - first] = i + pstart[j] - starts[j]
    (_lay's int32 arithmetic); program (0, 0) writes ends / poffs."""
    j = tl.program_id(0)
    c = tl.program_id(1)
    nc = tl.num_programs(1)
    s_j = tl.load(Offsets + j)
    e_j = tl.load(Offsets + j + 1)
    head = (j == 0) & (c == 0)
    if head | (s_j + c * BLOCK < e_j):
        e_idx = tl.arange(0, NP)
        valid = e_idx < NUM
        starts = tl.load(Offsets + e_idx, mask=valid, other=0)
        stops = tl.load(Offsets + e_idx + 1, mask=valid, other=0)
        count = stops - starts
        padded = (count + 127) // 128 * 128
        pstart = tl.cumsum(padded, 0) - padded
        if head:
            tl.store(Ends + e_idx, pstart + count, mask=valid)
            tl.store(POffs + e_idx, pstart, mask=valid)
            tl.store(POffs + NUM + tl.arange(0, 1), tl.sum(padded, 0) + tl.zeros((1,), tl.int32))
        first = tl.load(Offsets)
        delta = tl.sum(tl.where(e_idx == j, pstart - starts, 0), 0)
        while s_j + c * BLOCK < e_j:
            i = s_j + c * BLOCK + tl.arange(0, BLOCK)
            tl.store(Pos + (i - first), i + delta, mask=i < e_j)
            c += nc


@_jit(nospec=("n",), noalign=("Src2dst", "Offsets", "Pos", "S2p"))
def _s2p(Src2dst, Offsets, Pos, S2p, n, NUM: tl.constexpr, BLOCK: tl.constexpr):
    """r4x02: _lay's S2p - a route's padded row (Pos of its sorted row), -1 when the row is not on this rank."""
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = r < n
    first = tl.load(Offsets)
    last = tl.load(Offsets + NUM)
    g = tl.load(Src2dst + r, mask=m, other=-1)
    on = m & (g >= first) & (g < last)
    tl.store(S2p + r, tl.where(on, tl.load(Pos + (g - first), mask=on, other=0), -1), mask=m)


# ---------------------------------------------------------------------------------------------------- PT (r4pt)
@triton.jit
def _q8pair(h, s2, c):
    """PT: grouped._scaled's f16x2 product of a word pair, then x c (= 128 x 2^-e, exact) and E4M3 (RN) of both halves,
    packed (low byte = the low half): the codes of _dec8's BF16 round trip, which is exact here (an e2m1 value times an
    E4M3 scale has at most 6 significant bits, also after an f16 subnormal rounding)."""
    return tl.inline_asm_elementwise(
        "{ .reg .b32 p; .reg .b16 lo, hi; .reg .f32 f0, f1; "
        "mul.rn.f16x2 p, $1, $2; mov.b32 {lo, hi}, p; cvt.f32.f16 f0, lo; cvt.f32.f16 f1, hi; "
        "mul.rn.f32 f0, f0, $3; mul.rn.f32 f1, f1, $3; cvt.rn.satfinite.e4m3x2.f32 $0, f1, f0; }",
        "=h,r,r,f", [h, s2, c], dtype=tl.int16, is_pure=True, pack=1)


@triton.jit
def _dec8_item(Words, Scales, Inv, Out16, first, e, tile, r0, N: tl.constexpr, K: tl.constexpr, R: tl.constexpr):
    """PT: one _dec8 program's item (expert e, 64-row N tile, R rows of K / 16) with _q8pair's packed codes."""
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
    slot = first + e
    inv = tl.load(Inv + (slot * (N // 128) + tile // 2) * (K // 128) + r0 // 8)
    v = _q8pair(h, s2, tl.zeros((64, R * 8), tl.float32) + inv * 128.0)
    n = (tile * 64 + nl).to(tl.int64)
    kp = r0 * 8 + tl.arange(0, R * 8)
    tl.store(Out16 + slot * N * (K // 2) + n[:, None] * (K // 2) + kp[None, :], v)


@_jit(nospec=("first",), noalign=("Inv",))
def _dec8f(Words, Scales, Inv, Out16, first, N: tl.constexpr, K: tl.constexpr, R: tl.constexpr):
    """PT: _dec8 (same grid, same codes) on _dec8_item; Out16 = the codes viewed as int16 (two codes a store lane)."""
    _dec8_item(Words, Scales, Inv, Out16, first, tl.program_id(0).to(tl.int64), tl.program_id(1),
               tl.program_id(2) * R, N, K, R)


@_jit(nospec=("first", "total", "nprog"), noalign=("Inv",))
def _dec8pf(Words, Scales, Inv, Out16, first, total, nprog, N: tl.constexpr, K: tl.constexpr, R: tl.constexpr):
    """PT --side: _dec8f's items on a persistent grid of nprog programs (all resident at once)."""
    TN: tl.constexpr = N // 64
    TK: tl.constexpr = K // (16 * R)
    for w in range(tl.program_id(0), total, nprog):
        _dec8_item(Words, Scales, Inv, Out16, first, (w // (TN * TK)).to(tl.int64), (w // TK) % TN, (w % TK) * R,
                   N, K, R)


@_jit(nospec=("xstride", "srs", "scs"), noalign=("Amax", "Src2dst", "Offsets", "Pos"))
def _fq8v(X, Amax, Src2dst, Offsets, Pos, Codes, Scales, xstride, srs, scs, NUM: tl.constexpr, K: tl.constexpr,
          TOP_K: tl.constexpr, BA: tl.constexpr, BB: tl.constexpr, FAST: tl.constexpr):
    """PT: _fq8's arithmetic; the token's TOP_K destination rows read as one vector first, codes / scales stored with
    masks (no per-route dependent scalar loads and branches)."""
    token = tl.program_id(0).to(tl.int64)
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
    ya = tl.reshape(_nvfp4(tl.reshape(xa, (BA // 16, 16)), amax, FAST), (BA,)).to(tl.bfloat16).to(tl.float32)
    yb = tl.reshape(_nvfp4(tl.reshape(xb, (BB // 16, 16)), amax, FAST), (BB,)).to(tl.bfloat16).to(tl.float32)
    qa, sa = _e4m3_rows(ya, BA)
    qb, sb = _e4m3_rows(yb, BB)
    for k in tl.static_range(TOP_K):
        sel = kk == k
        ok = tl.sum(tl.where(sel & on, 1, 0), 0) > 0
        at = tl.sum(tl.where(sel, o, 0), 0)
        tl.store(Codes + at * K + ca, qa, mask=ok & (ca >= 0))
        tl.store(Codes + at * K + cb, qb, mask=ok & (cb >= 0))
        tl.store(Scales + at * srs + tl.arange(0, BA // 128) * scs, sa, mask=ok & (tl.arange(0, BA // 128) >= 0))
        tl.store(Scales + at * srs + (BA // 128 + tl.arange(0, BB // 128)) * scs, sb,
                 mask=ok & (tl.arange(0, BB // 128) >= 0))


# ---------------------------------------------------------------------------------------------------- host helpers
def tiles2(width):
    """fake_quant_sorted / swiglu_fq2's two tiles (swiglu_fq2.tiles), both multiples of 128 here."""
    block_a = 1 << (width.bit_length() - 1)
    rest = width - block_a
    if rest <= 0 or rest & (rest - 1) or block_a % 128 or rest % 128:
        raise ValueError(f"F8E needs a width of two power-of-two tiles of 128s, got {width}")
    return block_a, rest


def pow2_exponents(t):
    """Torch twin of _pow2's exponent: e minimal with t 2^-e <= 448, clamped to [LOW_E, HIGH_E] (t >= 0, float32)."""
    t = t.to(torch.float32)
    bits = t.view(torch.int32)
    e = ((bits >> 23) & 0xFF) - 135 + ((bits & 0x7FFFFF) > 0x600000).to(torch.int32)
    return e.clamp(LOW_E, HIGH_E)


def e4m3_reference(values, exps_cols):
    """Torch reference of the codes: values [R, C] float32, exps per 128 columns [R, C / 128] -> E4M3 codes."""
    r, c = values.shape
    inv = torch.exp2(-exps_cols.to(torch.float32))
    return (values.view(r, c // 128, 128) * inv[:, :, None]).view(r, c).to(torch.float8_e4m3fn)


def _codes(scratch, name, groups=GROUPS):
    """E4M3 codes [groups, N, K] in the base's MoE scratch: w13 at byte 0, w2 behind w13's codes."""
    raw = scratch.view(torch.uint8)
    n13 = groups * NN * K13
    if name == "w13":
        return raw[:n13].view(torch.float8_e4m3fn).view(groups, NN, K13)
    return raw[n13:n13 + groups * NN * K2].view(torch.float8_e4m3fn).view(groups, NN, K2)


def _buffer(name, device):
    """(codes view, the tensor it lives in) of a weight's E4M3 codes: w13 at the start of the base's MoE scratch
    (moe_route._SCRATCH, where its BF16 w13 unpack goes); w2 at the start of ovl's w2 buffer (buf2, where its BF16 w2
    unpack goes) when it exists, else behind w13's codes (w13 on FP8) or a buffer of our own (w2-only mode)."""
    from bv_base import moe_route
    from bv_core import ovl
    scratch = moe_route._SCRATCH[device]
    if name == "w13":
        return _codes(scratch, "w13"), scratch
    buf2 = ovl._S.buf2.get(device)
    if buf2 is not None and buf2.numel() * buf2.element_size() >= GROUPS * NN * K2:
        return buf2.view(torch.uint8)[:GROUPS * NN * K2].view(torch.float8_e4m3fn).view(GROUPS, NN, K2), buf2
    if F8E_W13:
        return _codes(scratch, "w2"), scratch
    own = _S.own.get(device)
    if own is None:
        own = _S.own[device] = torch.empty(GROUPS * NN * K2, dtype=torch.uint8, device=device)
    return own.view(torch.float8_e4m3fn).view(GROUPS, NN, K2), own


def _decode(pieces, inv, out, n, k):
    for first, words, scales in pieces:
        if words.shape[0]:
            _dec8[(words.shape[0], n // 64, k // 128)](words, scales.view(torch.uint8), inv, out, int(first), n, k, 8,
                                                       num_warps=4)


def _decode_fast(pieces, inv, out, n, k):
    """PT: _decode on _dec8f when prebuild (and the layer probes) found it bit for bit, else _decode."""
    if not (PT_DEC8F and _S.pt_dec8f is True):
        return _decode(pieces, inv, out, n, k)
    o16 = out.view(torch.int16)
    for first, words, scales in pieces:
        if words.shape[0]:
            _dec8f[(words.shape[0], n // 64, k // 128)](words, scales.view(torch.uint8), inv, o16, int(first), n, k, 8,
                                                        num_warps=4)


def _decode_side(pieces, inv, out, n, k, nprog=None):
    """PT: a side-stream job's decode: the persistent _dec8pf (PT_SIDE_MULT x SMs programs) when on and checked,
    else _decode_fast."""
    g0 = nprog if nprog is not None else PT_SIDE_MULT * _S.nsm
    if nprog is None and not (PT_SIDE_MULT > 0 and _S.pt_dec8pf is True and _S.nsm):
        return _decode_fast(pieces, inv, out, n, k)
    o16 = out.view(torch.int16)
    for first, words, scales in pieces:
        e = words.shape[0]
        if e:
            total = e * (n // 64) * (k // 128)
            g = max(1, min(int(g0), total))
            _dec8pf[(g,)](words, scales.view(torch.uint8), inv, o16, int(first), total, g, n, k, 8, num_warps=4)


def _scales_buf(name, width, device, fill=None, rows=M_CAP):
    """r4c1s: a product's activation scales [rows, width / 128] fp32: column-major (_S.scm: the view of [width / 128,
    rows] memory, which DeepGEMM takes without its transpose) or row-major (as before). name: the FPB region or None."""
    if _S.scm:
        t = (_pempty(name, (width // 128, rows), torch.float32, device) if name else
             torch.empty((width // 128, rows), dtype=torch.float32, device=device)).t()
    else:
        t = (_pempty(name, (rows, width // 128), torch.float32, device) if name else
             torch.empty((rows, width // 128), dtype=torch.float32, device=device))
    if fill is not None:
        t.fill_(fill)
    return t


def _gemm(a, sa, b, sb, ends, out):
    if _S.hint:
        _S.dg.m_grouped_fp8_gemm_nt_contiguous((a, sa), (b, sb), out, ends, use_psum_layout=True,
                                               expected_m_for_psum_layout=HINT)
    else:
        _S.dg.m_grouped_fp8_gemm_nt_contiguous((a, sa), (b, sb), out, ends, use_psum_layout=True)
    return out


def _release(t):
    from bv_base import moe_route
    moe_route._release(t)


# ---------------------------------------------------------------------------------------------------- per module
class Entry:
    def __init__(self, experts, ext, p13, p2, s13, i13, s2, i2):
        self.ext, self.p13, self.p2 = ext, p13, p2
        self.s13, self.i13, self.s2, self.i2 = s13, i13, s2, i2
        self.words = (experts._marlin["w13"][0], experts._marlin["w2"][0])


def _pieces(experts, ext, name, k):
    words, scales, _ = experts._marlin[name]
    r_words, r_scales = ext.remote[(NN, k)]
    own = 0 if ext.rank == 0 else ext.k
    far = ext.num_local if ext.rank == 0 else 0
    return [(own, words, scales), (far, r_words, r_scales)]


def _tile_table(pieces, n, k, device, chunk=4):
    """Per-slot 128 x 128 tile scales 2^e of the base's BF16 weights (exact powers of two) and a decode probe of every
    expert: _dec8's codes against the torch RNE conversion of the base's own BF16 unpack (bit for bit), and the FP8
    weight rows' relative error against the BF16 rows. Returns (scales, inverses [GROUPS, n/128, k/128], worst row
    error, codes off the torch twin)."""
    from bv_base import grouped
    scales_t = torch.ones((GROUPS, n // 128, k // 128), dtype=torch.float32, device=device)
    bf = torch.empty((chunk, n, k), dtype=torch.bfloat16, device=device)
    out = torch.empty((chunk, n, k), dtype=torch.float8_e4m3fn, device=device)
    worst, bad = 0.0, 0
    for first, words, scales in pieces:
        for j in range(0, words.shape[0], chunk):
            c = min(chunk, words.shape[0] - j)
            w = grouped.unpack(words[j:j + c], scales[j:j + c], bf[:c])
            exps = pow2_exponents(w.view(c, n // 128, 128, k // 128, 128).abs().amax(dim=(2, 4)).float())
            s_c = torch.exp2(exps.float())
            scales_t[first + j:first + j + c] = s_c
            _decode([(0, words[j:j + c], scales[j:j + c])], torch.reciprocal(s_c).contiguous(), out[:c], n, k)
            if PT_DEC8F and _S.pt_dec8f is True:
                alt = torch.empty_like(out[:c])
                _decode_fast([(0, words[j:j + c], scales[j:j + c])], torch.reciprocal(s_c).contiguous(), alt, n, k)
                if not torch.equal(alt.view(torch.uint8), out[:c].view(torch.uint8)):
                    _S.pt_dec8f = False
                    _S.pt_why.append("_dec8f differs on a layer's real weights: off")
                del alt
            want = e4m3_reference(w.float().view(c * n, k), exps.repeat_interleave(128, dim=1).reshape(c * n, k // 128))
            bad += int((out[:c].view(torch.uint8).view(c * n, k) != want.view(torch.uint8)).sum())
            got = out[:c].float().view(c, n, k // 128, 128) * s_c.repeat_interleave(128, dim=1)[:, :, :, None]
            ref = w.float().view(c, n, k // 128, 128)
            err = (got - ref).flatten(2).norm(dim=2) / ref.flatten(2).norm(dim=2).clamp_min(1e-30)
            worst = max(worst, float(err.max()))
            del want, got, ref, err
    del bf, out
    return scales_t.contiguous(), torch.reciprocal(scales_t).contiguous(), worst, bad


def prepare(experts, fmt, agree, capturing):
    """Per NVFP4 module (after cut.prepare): tile exponents of the 72 slots and the decode probe; one agreement a
    module (both ranks call it for every NVFP4 module outside a capture)."""
    if fmt != "nvfp4" or capturing():
        return
    ok, why, entry = False, "", None
    try:
        if not F8E_ON:
            raise RuntimeError("F8E_ON is off")
        if _S.prebuilt is None:
            prebuild()
        if _S.ok is not True:
            raise RuntimeError(f"prebuild: {_S.why}")
        from bv_moe import cut
        from bv_base import moe_route
        ext = cut._S.mods.get(id(experts))
        marlin = experts._marlin
        device = marlin["w13"][0].device
        if ext is None or ext.n != GROUPS or ext.k != CUT_K or ext.num_local != OWN:
            raise RuntimeError("no CUT plan of 64 + 8 experts for this module")
        if experts.output_sizes["w13"] != NN or experts.output_sizes["w2"] != NN or marlin["w13"][0].shape[1] * 16 != K13 \
                or marlin["w2"][0].shape[1] * 16 != K2 or int(experts.top_k) != TOP_K:
            raise RuntimeError("shapes / top_k are not the ones F8E is written for")
        scratch = moe_route._SCRATCH.get(device)
        if scratch is None or scratch.numel() * 2 < GROUPS * NN * (K13 + K2):
            raise RuntimeError("the base's MoE scratch cannot hold both codes")
        t = time.time()
        p13, p2 = _pieces(experts, ext, "w13", K13), _pieces(experts, ext, "w2", K2)
        s13, i13, e13, b13 = _tile_table(p13, NN, K13, device)
        s2, i2, e2, b2 = _tile_table(p2, NN, K2, device)
        entry = Entry(experts, ext, p13, p2, s13, i13, s2, i2)
        worst = max(e13, e2)
        ok = b13 + b2 == 0 and worst <= WEIGHT_TOL and bool(torch.isfinite(s13).all() and torch.isfinite(s2).all())
        why = f"decode probe: {b13 + b2} codes off the torch RNE twin, weight rows err max {worst:.3e} ({time.time() - t:.2f} s)"
        _S.probe.append(worst)
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    ok = bool(agree(experts, ok))
    if _S.lay2 is None:            # r4x02: LAY2 decided once, at every rank's first NVFP4 prepare (outside a capture)
        local = bool(LAY2 and not SWQ3_PATH and _S.lay2_local is True)
        if local:
            local, gwhy = _lay2_check(torch.device("cuda", torch.cuda.current_device()), True)
            _S.lay2_why = f"{_S.lay2_why}; {gwhy}"
        _S.lay2 = bool(agree(experts, local))
        say(f"LAY2 {'ON' if _S.lay2 else 'OFF'}: {_S.lay2_why}" + ("" if _S.lay2 or not local else " (a peer rank refused)"))
    if ok:
        _S.mods[id(experts)] = entry
        if len(_S.mods) in (1, 20):
            say(f"F8E ON for {len(_S.mods)} module(s) from {MIN_TOKENS} to {MAX_TOKENS} tokens: {why}")
    else:
        _S.off.append(why or "a peer rank refused")
        say(f"F8E OFF for a module: {_S.off[-1]}")


# ---------------------------------------------------------------------------------------------------- FPB (r4fin3)
FPB_ON = False             # persistent M_CAP buffers (see r4fin3: allocated in prebuild, reused by every served visit)
FPB_PAD = 256


class _P:
    ok = False
    bufs = {}
    why = "not allocated"


def _palloc(device):
    """The persistent regions (raw bytes), once, after prebuild's checks; failure -> per-visit buffers."""
    if not FPB_ON or _P.ok:
        return
    try:
        sizes = {"ah": M_CAP * K13, "sc": M_CAP * (K13 // 128) * 4, "ao": M_CAP * NN * 2, "p2s": M_CAP * 4}
        _P.bufs = {k: torch.empty(v + FPB_PAD, dtype=torch.uint8, device=device) for k, v in sizes.items()}
        _P.ok = True
        _P.why = f"{sum(sizes.values()) / 2 ** 30:.2f} GiB persistent ({', '.join(f'{k} {v / 2 ** 20:.0f} MiB' for k, v in sizes.items())})"
    except Exception as exc:
        _P.bufs, _P.ok = {}, False
        _P.why = f"allocation failed: {type(exc).__name__}: {str(exc)[:160]}"


def _pempty(name, shape, dtype, device):
    """A [shape] view at the start of persistent region `name` when FPB serves, else torch.empty (as before)."""
    if FPB_ON and _P.ok:
        raw = _P.bufs[name]
        n = 1
        for s in shape:
            n *= int(s)
        nbytes = n * torch.empty((), dtype=dtype).element_size()
        if raw.device == torch.device(device) and nbytes + FPB_PAD <= raw.numel():
            return raw[:nbytes].view(dtype).view(*shape)
    return torch.empty(shape, dtype=dtype, device=device)


def _prelease(t):
    """moe_route._release for per-visit buffers only (a persistent region is never released)."""
    if not (FPB_ON and _P.ok):
        _release(t)


# ---------------------------------------------------------------------------------------------------- one call
class Call:
    def __init__(self, entry, plan, src2dst, tokens, device):
        n = tokens * TOP_K
        self.entry, self.plan, self.tokens = entry, plan, tokens
        self.s2p = torch.empty(n, dtype=torch.int32, device=device)
        self.pos = torch.empty(n, dtype=torch.int32, device=device)
        self.ends = torch.empty(GROUPS, dtype=torch.int32, device=device)
        self.poffs = torch.empty(GROUPS + 1, dtype=torch.int32, device=device)
        if LAY2 and _S.lay2 is True and not SWQ3_PATH:
            self.p2s = None        # r4x02: read only by SWQ3_PATH
            _lay_split(plan.offsets, src2dst, self.pos, self.s2p, self.ends, self.poffs, tokens, n)
        else:
            self.p2s = _pempty("p2s", (M_CAP,), torch.int32, device)
            self.p2s.fill_(n)
            _lay[(triton.cdiv(n, 128),)](plan.offsets, src2dst, self.s2p, self.pos, self.ends, self.poffs, self.p2s, n,
                                         GROUPS, 128, 128, num_warps=4)
        self.a = self.sa = self.h = self.hs = None


def _lay_split(offsets, src2dst, pos, s2p, ends, poffs, tokens, n):
    """r4x02: _lay2 + _s2p (grids from host ints only: capture-safe)."""
    _lay2[(GROUPS, triton.cdiv(max(int(tokens), 1), LAY2_BLOCK))](offsets, pos, ends, poffs, GROUPS, 128, LAY2_BLOCK,
                                                                 num_warps=4)
    _s2p[(triton.cdiv(max(int(n), 1), 1024),)](src2dst, offsets, pos, s2p, n, GROUPS, 1024, num_warps=4)


def _lay2_plan(ids, rank, device):
    """r4x02 check plan: routes sorted by expert (stable); this rank's GROUPS groups = experts [base, base + GROUPS)
    (base 0 or 128 - GROUPS) as offsets into the global sorted order; src2dst = a route's sorted position."""
    flat = ids.reshape(-1).long()
    order = torch.sort(flat, stable=True).indices
    src2dst = torch.empty_like(order)
    src2dst[order] = torch.arange(order.numel(), device=device)
    cum = torch.zeros(129, dtype=torch.long, device=device)
    cum[1:] = torch.cumsum(torch.bincount(flat, minlength=128), 0)
    base = 0 if rank == 0 else 128 - GROUPS
    return cum[base:base + GROUPS + 1].to(torch.int32).contiguous(), src2dst.to(torch.int32).contiguous()


def _lay2_cases(device, quick=False):
    """(name, ids [tokens, TOP_K] int32): random routers 1 .. MAX_TOKENS tokens and routing extremes."""
    g = torch.Generator(device=device).manual_seed(5150)
    ar = torch.arange(TOP_K, device=device)
    out = []
    for tokens in ((3, 1000, MAX_TOKENS) if quick else (1, 2, 3, 127, 128, 129, 1000, 4097, MIN_TOKENS, MAX_TOKENS)):
        logits = torch.randn((tokens, 128), generator=g, device=device) + 2 * torch.randn((1, 128), generator=g, device=device)
        out.append((f"random {tokens}", logits.topk(TOP_K, dim=1).indices.to(torch.int32)))
    out += [("a chunk on experts 0..7", ar[None, :].expand(MAX_TOKENS, TOP_K).to(torch.int32)),
            ("rows on 120..127", (120 + ar)[None, :].expand(2048, TOP_K).to(torch.int32)),
            ("rows on 60..67", (60 + ar)[None, :].expand(2048, TOP_K).to(torch.int32)),
            ("one token", torch.tensor([[3, 9, 60, 63, 64, 70, 71, 127]], dtype=torch.int32, device=device))]
    if not quick:
        out += [("rows on 0..7", ar[None, :].expand(2048, TOP_K).to(torch.int32)),
                ("rows on 64..71", (64 + ar)[None, :].expand(2048, TOP_K).to(torch.int32)),
                ("one token on 120..127", (120 + ar)[None, :].to(torch.int32))]
    return out


def _lay2_compare(name, ids, rank, device, graph):
    """_lay2 + _s2p against _lay on one plan: eager (twice) or a CUDA graph (replayed twice); '' when bit equal."""
    tokens = ids.shape[0]
    n = tokens * TOP_K
    offs, src2dst = _lay2_plan(ids, rank, device)
    live = int(offs[-1] - offs[0])
    i32 = dict(dtype=torch.int32, device=device)
    ref = dict(s2p=torch.full((n,), -7, **i32), pos=torch.full((n,), -7, **i32), ends=torch.full((GROUPS,), -7, **i32),
               poffs=torch.full((GROUPS + 1,), -7, **i32), p2s=torch.full((M_CAP,), n, **i32))
    _lay[(triton.cdiv(n, 128),)](offs, src2dst, ref["s2p"], ref["pos"], ref["ends"], ref["poffs"], ref["p2s"], n,
                                 GROUPS, 128, 128, num_warps=4)
    new = dict(s2p=torch.empty((n,), **i32), pos=torch.empty((n,), **i32), ends=torch.empty((GROUPS,), **i32),
               poffs=torch.empty((GROUPS + 1,), **i32))
    run = lambda: _lay_split(offs, src2dst, new["pos"], new["s2p"], new["ends"], new["poffs"], tokens, n)
    if graph:
        from bv_core import gbench as _gb  # r4st: the device's one check stream
        side = _gb.stream(device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):
            run()
        torch.cuda.current_stream(device).wait_stream(side)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, capture_error_mode="thread_local"):
            run()
    for _ in range(2):
        for t in new.values():
            t.fill_(-9)
        gr.replay() if graph else run()
        torch.cuda.synchronize(device)
        if not (torch.equal(new["pos"][:live], ref["pos"][:live]) and torch.equal(new["s2p"], ref["s2p"])
                and torch.equal(new["ends"], ref["ends"]) and torch.equal(new["poffs"], ref["poffs"])):
            return f"{name}, rank {rank}{' (graph)' if graph else ''}: differs from _lay"
    return ""


def _lay2_check(device, graph):
    """(ok, why) of LAY2 on this rank: every case, both ranks' offsets."""
    try:
        cases = _lay2_cases(device, quick=graph)
        for name, ids in cases:
            for rank in (0, 1):
                bad = _lay2_compare(name, ids, rank, device, graph)
                if bad:
                    return False, bad
        return True, (f"{'graph replay' if graph else 'eager + repeat'} bit for bit = _lay on {2 * len(cases)} plans "
                      f"(1 .. {MAX_TOKENS} tokens, a whole chunk on one group, empty groups, no local rows, both ranks)")
    except Exception as exc:
        return False, f"{type(exc).__name__}: {str(exc)[:200]}"


def takes(experts, tokens):
    return F8E_ON and _S.ok is True and id(experts) in _S.mods and MIN_TOKENS <= tokens <= MAX_TOKENS


def skips(experts, name, tokens):
    """True when F8E serves weight `name` of this call (no BF16 unpack job then: its E4M3 codes take the buffer)."""
    if not takes(experts, tokens) or (name == "w13" and not F8E_W13):
        return False
    from bv_moe import cut
    return cut.ext_of(experts) is _S.mods[id(experts)].ext


@contextlib.contextmanager
def active(experts, tokens):
    saved = _S.now
    _S.now = _S.mods[id(experts)] if takes(experts, tokens) else None
    try:
        yield
    finally:
        _S.now = saved
        _S.call = None


def claims(tokens, plan):
    """0: the base serves; 1: F8E serves w13 + SwiGLU + w2; 2: F8E serves w2 only (F8E_W13 False)."""
    e = _S.now
    ok = (e is not None and MIN_TOKENS <= tokens <= MAX_TOKENS and getattr(plan, "ext", None) is e.ext
          and plan.offsets.numel() == GROUPS + 1 and plan.dst2src.numel() == tokens * TOP_K)
    return (1 if F8E_W13 else 2) if ok else 0


def quantize(x, plan, src2dst):
    """w13's operand at the padded rows, and the tokens' amax (fake_quant_sorted's)."""
    tokens, width = x.shape
    ba, bb = tiles2(width)
    c = Call(_S.now, plan, src2dst, tokens, x.device)
    c.a = _pempty("ah", (M_CAP, width), torch.float8_e4m3fn, x.device)
    c.sa = _scales_buf("sc", width, x.device)
    amax = torch.ones(tokens + 1, dtype=torch.float32, device=x.device)
    (_fq8v if PT_FQ8V and _S.pt_fq8v is True else _fq8)[(tokens,)](
        x, amax, src2dst, plan.offsets, c.pos, c.a, c.sa, x.stride(0), c.sa.stride(0), c.sa.stride(1), GROUPS, width,
        TOP_K, ba, bb,
                    FAST_E2M1, num_warps=FQ8_WARPS, enable_fp_fusion=False)
    _S.call = c
    return c.a, amax[:tokens]


def _weights(entry, name, device):
    """The E4M3 codes of this call's weight `name`: decoded by our ovl job (fired on the side stream during the
    attention; waited here) or, without one, inline. Any other job still writing the buffer is waited first."""
    from bv_core import ovl
    words = entry.words[0 if name == "w13" else 1]
    job = ovl.take(("unpack", id(words)))
    out, buf = _buffer(name, device)
    ovl.guard(buf)
    if job is not None and job.data.get("f8e") == name and job.data.get("entry") is entry and job.data["buf"] is buf:
        _S.jobs += 1
        return out
    _S.inline += 1
    _decode_fast(entry.p13 if name == "w13" else entry.p2, entry.i13 if name == "w13" else entry.i2, out, NN,
            K13 if name == "w13" else K2)
    return out


def _start_job(job):
    e, name = job.data["entry"], job.data["f8e"]
    out, _ = _buffer(name, job.device)
    _decode_side(e.p13 if name == "w13" else e.p2, e.i13 if name == "w13" else e.i2, out, NN, K13 if name == "w13" else K2)
    job.data["out"] = out


def arm(experts, name, rows):
    """ovl.arm_unpack's hook: True when F8E serves `name` of this call (no BF16 unpack job then); with OVERLAP the
    weight's E4M3 decode is armed instead, under the BF16 job's key ("unpack", id(words)), so that the base's guard /
    settle / overwrite checks treat it as the job writing that buffer (its size / count / ext never match a BF16 one)."""
    if not skips(experts, name, rows):
        return False
    if OVERLAP:
        from bv_core import ovl
        e = _S.mods[id(experts)]
        words = e.words[0 if name == "w13" else 1]
        key = ("unpack", id(words))
        if not any(j.key == key for j in ovl._S.armed) and not any(j.key == key for j in ovl._S.fired):
            _, buf = _buffer(name, words.device)
            ovl.arm(ovl.Job(key, _start_job, words.device, (experts, words), size=None, pieces=None, count=None, buf=buf,
                            fp8=None, ext=None, out=None, f8e=name, entry=e))
    return True


def w13(xq):
    c = _S.call
    e = c.entry
    codes = _weights(e, "w13", xq.device)
    acc = _pempty("ao", (M_CAP, NN), torch.bfloat16, xq.device)
    _gemm(c.a, c.sa, codes, e.s13, c.ends, acc)
    _prelease(c.a)
    _prelease(c.sa)
    c.a = c.sa = None
    return acc


def swiglu(acc, ids, gammas, scales, start, num_local, top_k, caps):
    """w2's operand (codes, scales) at the padded rows, and the routed rows' amax (at source rows, as the base)."""
    c = _S.call
    c.h, c.hs, amax = _swiglu_into(c, acc, ids, gammas, scales, int(start), int(top_k), caps)
    _prelease(acc)
    return c.h, amax


def _swiglu_into(c, acc, ids, gammas, scales, start, top_k, caps):
    """(codes, scales) of w2's operand at the padded rows and the routed rows' amax [ids.numel()] (at source rows).
    SWQ3_PATH: the base's swq3 kernel over the padded rows (a plan of the padded offsets and the padded rows' source
    rows; padding rows read the sentinel source row n = ids.numel(): ids / gammas get one spare entry, the tokens' amax
    has one (quantize), the hidden amax one), then _y8."""
    x_amax, w_amax, w_den = scales
    n = ids.numel()
    dev = acc.device
    ba, bb = tiles2(K2)
    h = _pempty("ah", (M_CAP, K2), torch.float8_e4m3fn, dev)
    hs = _scales_buf("sc", K2, dev)
    amax = torch.empty(n + 1, dtype=torch.float32, device=dev)
    if SWQ3_PATH:
        from types import SimpleNamespace
        from bv_moe import swq3
        ids_x = torch.empty(n + 1, dtype=ids.dtype, device=dev)
        ids_x[:n].copy_(ids)
        ids_x[n:].fill_(start)
        gam_x = torch.zeros(n + 1, dtype=gammas.dtype, device=dev)
        gam_x[:n].copy_(gammas)
        y = torch.empty((M_CAP, K2), dtype=torch.bfloat16, device=dev)
        swq3.launch(acc, SimpleNamespace(dst2src=c.p2s, offsets=c.poffs), ids_x, gam_x, (x_amax, w_amax, w_den), start,
                    GROUPS, top_k, caps, y, amax)
        _y8[(M_CAP,)](y, c.poffs, h, hs, hs.stride(0), hs.stride(1), GROUPS, K2, ba, bb, num_warps=2)
        _release(y)
    elif SW9:
        from bv_moe import swq3
        rows = swq3.rows_a_program(K2, caps)
        _sw9[(triton.cdiv(n, rows),)](acc, c.plan.dst2src, c.plan.offsets, c.pos, ids, gammas, x_amax, w_amax, w_den, h,
                                      hs, amax, start, hs.stride(0), hs.stride(1), GROUPS, top_k, K2, rows,
                                      float(caps[0]), float(caps[1]),
                                      num_warps=1, enable_fp_fusion=False)
    else:
        _sw8[(n,)](acc, c.plan.dst2src, c.plan.offsets, c.pos, ids, gammas, x_amax, w_amax, w_den, h, hs, amax, start,
                   hs.stride(0), hs.stride(1),
                   GROUPS, top_k, K2, ba, bb, float(caps[0]), float(caps[1]), FAST_E2M1, num_warps=SW8_WARPS,
                   enable_fp_fusion=False)
    return h, hs, amax[:n]


def w2(hidden):
    return _w2_call(_S.call, hidden.device)


def w2_rows(hidden, plan, src2dst):
    """w2-only mode: the base's BF16 hidden rows (sorted, after its own w13 + SwiGLU) -> E4M3 at the padded rows ->
    DeepGEMM w2 -> padded output (the combine then runs through combine_plan)."""
    tokens = src2dst.numel() // TOP_K
    c = Call(_S.now, plan, src2dst, tokens, hidden.device)
    ba, bb = tiles2(K2)
    c.h = torch.empty((M_CAP, K2), dtype=torch.float8_e4m3fn, device=hidden.device)
    c.hs = _scales_buf(None, K2, hidden.device)
    _h8[(src2dst.numel(),)](hidden, plan.offsets, c.pos, c.h, c.hs, c.hs.stride(0), c.hs.stride(1), GROUPS, K2, ba, bb,
                            num_warps=4)
    _release(hidden)
    _S.call = c
    return _w2_call(c, hidden.device)


def _w2_call(c, device):
    e = c.entry
    codes = _weights(e, "w2", device)
    out = _pempty("ao", (M_CAP, NN), torch.bfloat16, device)
    _gemm(c.h, c.hs, codes, e.s2, c.ends, out)
    _prelease(c.h)
    _prelease(c.hs)
    c.h = c.hs = None
    _S.served += 1
    return out


def combine_plan(base):
    """The base's combine through the padded rows: offsets = the padded offsets (first 0), src2dst = s2p."""
    c = _S.call
    plan = type(base)(None, c.poffs, base.dst2src)
    plan.ext = getattr(base, "ext", None)
    return plan, c.s2p


# ---------------------------------------------------------------------------------------------------- prebuild
def _synthetic_marlin(experts, k, g, device):
    """Marlin-shaped NVFP4 words [E, k/16, 2 NN] and positive E4M3 scale bytes [E, k/16, NN] (msn.SCALE_BYTES)."""
    words = torch.randint(-2 ** 31, 2 ** 31 - 1, (experts, k // 16, 2 * NN), dtype=torch.int64, generator=g,
                          device=device).to(torch.int32)
    scales = torch.randint(104, 247, (experts, k // 16, NN), dtype=torch.int32, generator=g, device=device)
    return words, scales.to(torch.uint8).view(torch.float8_e4m3fn)


def _synthetic_plan(tokens, rank, g, device):
    """Routes of `tokens` tokens over 128 experts as CUT's plan of `rank` (72 groups, the boundary at half the rows)."""
    from bv_base import grouped, moe_combine
    logits = torch.randn((tokens, 2 * OWN), generator=g, device=device)
    logits[:, 3] -= 30.0                     # one empty group (an own expert no token picks)
    ids = logits.topk(TOP_K, dim=1).indices.to(torch.int32).flatten()
    perm = torch.sort(ids.long(), stable=True).indices.to(torch.int32)
    counts = torch.bincount(ids.long(), minlength=2 * OWN)
    off = torch.zeros(2 * OWN + 1, dtype=torch.int32, device=device)
    off[1:] = counts.cumsum(0).to(torch.int32)
    half = torch.tensor(ids.numel() // 2, dtype=torch.int32, device=device)
    a = 0 if rank == 0 else OWN - CUT_K
    offsets = (torch.minimum(off[:GROUPS + 1], half) if rank == 0 else torch.maximum(off[a:a + GROUPS + 1], half)).contiguous()
    plan = grouped.Plan(None, offsets, perm)
    return plan, ids, moe_combine.inverse(perm), a


def _rows_err(u, v):
    return ((u.float() - v.float()).norm(dim=1) / v.float().norm(dim=1).clamp_min(1e-30))


def _warm_dg(device):
    """DeepGEMM's two kernels (constant M = M_CAP, GROUPS groups, the hint) on the base's dgjit thread."""
    side = torch.cuda.Stream(device)
    with torch.cuda.device(device), torch.cuda.stream(side):
        ends = torch.full((GROUPS,), ALIGN, dtype=torch.int32, device=device)
        for k in (K13, K2):
            a = torch.zeros((M_CAP, k), dtype=torch.float8_e4m3fn, device=device)
            sa = _scales_buf(None, k, device, fill=1.0)
            b = torch.zeros((GROUPS, NN, k), dtype=torch.float8_e4m3fn, device=device)
            sb = torch.ones((GROUPS, NN // 128, k // 128), dtype=torch.float32, device=device)
            out = torch.empty((M_CAP, NN), dtype=torch.bfloat16, device=device)
            try:
                _gemm(a, sa, b, sb, ends, out)
            except TypeError:
                _S.hint = False
                _gemm(a, sa, b, sb, ends, out)
            side.synchronize()
            del a, sa, b, sb, out
    side.synchronize()


def _checks(device):
    """Every kernel a served call launches, at its served specialisation, against torch / the base's own kernels."""
    from bv_base import grouped, swiglu_fq2
    from sglang.kernels.ops.moe import inkling2_experts_sm90 as e90
    g = torch.Generator(device=device).manual_seed(80408)
    lines = []
    # weights: decode of 8 synthetic experts a shape (the tile table, the probe = codes bit for bit vs torch RNE)
    b = {}
    for name, k in (("w13", K13), ("w2", K2)):
        words, scales = _synthetic_marlin(8, k, g, device)
        pieces = [(0, words, scales)]
        s_t, inv, worst, bad = _tile_table_small(pieces, NN, k, device)
        if bad or worst > WEIGHT_TOL:
            return False, f"{name} decode: {bad} codes off the torch RNE twin, rows err {worst:.3e}"
        codes = torch.empty((GROUPS, NN, k), dtype=torch.float8_e4m3fn, device=device)
        full_inv = inv.repeat(GROUPS // 8, 1, 1).contiguous()
        _decode([(j, words, scales) for j in range(0, GROUPS, 8)], full_inv, codes, NN, k)
        b[name] = (codes, s_t.repeat(GROUPS // 8, 1, 1).contiguous(), words, scales)
        if PT_DEC8F or PT_SIDE_MULT > 0:
            _S.nsm = torch.cuda.get_device_properties(device).multi_processor_count
            pieces8 = [(j, words, scales) for j in range(0, GROUPS, 8)]
            alt = torch.zeros_like(codes)
            _S.pt_dec8f = True
            _decode_fast(pieces8, full_inv, alt, NN, k)
            same = torch.equal(alt.view(torch.uint8), codes.view(torch.uint8))
            _S.pt_dec8f = same and (name == "w13" or _S.pt_dec8f_w13)
            _S.pt_dec8f_w13 = _S.pt_dec8f if name == "w13" else _S.pt_dec8f_w13
            if PT_SIDE_MULT > 0:
                same_p = True
                for npg in (PT_SIDE_MULT * _S.nsm, 7):
                    alt.zero_()
                    _decode_side(pieces8, full_inv, alt, NN, k, nprog=npg)
                    same_p = same_p and torch.equal(alt.view(torch.uint8), codes.view(torch.uint8))
                _S.pt_dec8pf = same_p and (name == "w13" or _S.pt_dec8pf is True)
            del alt
            lines.append(f"PT {name}: _dec8f {'exact' if same else 'DIFFERS (off)'}"
                         + (f", _dec8pf {'exact' if _S.pt_dec8pf else 'DIFFERS (off)'}" if PT_SIDE_MULT > 0 else ""))
        lines.append(f"{name} decode exact, rows err {worst:.2e}")
    ok_all = True
    for rank in (0, 1):
        tokens = 1024 + 37 * rank
        plan, ids, src2dst, a0 = _synthetic_plan(tokens, rank, g, device)
        x = (torch.randn((tokens, K13), generator=g, device=device) *
             torch.exp(torch.randn((tokens, 1), generator=g, device=device))).to(torch.bfloat16)
        gam = torch.rand(tokens * TOP_K, generator=g, device=device)
        c = Call(None, plan, src2dst, tokens, device)
        ba, bb = tiles2(K13)
        c.a = torch.zeros((M_CAP, K13), dtype=torch.float8_e4m3fn, device=device)
        c.sa = _scales_buf(None, K13, device, fill=1.0)
        amax = torch.ones(tokens + 1, dtype=torch.float32, device=device)
        _fq8[(tokens,)](x, amax, src2dst, plan.offsets, c.pos, c.a, c.sa, x.stride(0), c.sa.stride(0), c.sa.stride(1),
                        GROUPS, K13, TOP_K, ba, bb,
                        FAST_E2M1, num_warps=FQ8_WARPS, enable_fp_fusion=False)
        first, last = int(plan.offsets[0]), int(plan.offsets[-1])
        live = last - first
        pos = c.pos[:live].long()
        if PT_FQ8V:
            a_v = torch.zeros_like(c.a)
            s_v = torch.ones_like(c.sa)
            m_v = torch.ones_like(amax)
            _fq8v[(tokens,)](x, m_v, src2dst, plan.offsets, c.pos, a_v, s_v, x.stride(0), s_v.stride(0), s_v.stride(1),
                             GROUPS, K13, TOP_K, ba, bb,
                             FAST_E2M1, num_warps=FQ8_WARPS, enable_fp_fusion=False)
            same = (torch.equal(a_v[pos].view(torch.uint8), c.a[pos].view(torch.uint8)) and torch.equal(s_v[pos], c.sa[pos])
                    and torch.equal(m_v[:tokens].view(torch.int32), amax[:tokens].view(torch.int32)))
            _S.pt_fq8v = same and (rank == 0 or _S.pt_fq8v is True)
            del a_v, s_v, m_v
            lines.append(f"PT rank {rank}: _fq8v {'exact' if same else 'DIFFERS (off)'}")
        src = plan.dst2src[first:last].long()
        # layout: pos / s2p / ends / poffs against a host recomputation
        offs = plan.offsets.cpu().long()
        cnt = offs[1:] - offs[:-1]
        padded = (cnt + 127) // 128 * 128
        pstart = torch.cumsum(padded, 0) - padded
        want_pos = torch.cat([pstart[e] + torch.arange(int(cnt[e])) for e in range(GROUPS)]) if live else torch.zeros(0)
        s2p_want = torch.full((tokens * TOP_K,), -1, dtype=torch.int64)
        s2p_want[src.cpu()] = want_pos
        if not (torch.equal(pos.cpu(), want_pos) and torch.equal(c.ends.cpu().long(), pstart + cnt)
                and torch.equal(c.s2p.cpu().long(), s2p_want) and int(c.poffs[-1]) == int(padded.sum())
                and torch.equal(c.poffs[:-1].cpu().long(), pstart)):
            return False, f"rank {rank}: the padded layout differs from its host recomputation"
        # activations: the stock fake quantization, then the torch twin of the 1 x 128 codes
        xq, xa = e90.fake_quantize(x)
        if not torch.equal(xa.view(torch.int32), amax[:tokens].view(torch.int32)):
            return False, f"rank {rank}: token amax differs from stock fake_quantize's"
        yq = xq.float()
        ye = pow2_exponents(yq.view(tokens, K13 // 128, 128).abs().amax(dim=2))
        want = e4m3_reference(yq, ye)
        rows = (src // TOP_K)
        if not (torch.equal(c.a[pos].view(torch.uint8), want[rows].view(torch.uint8))
                and torch.equal(c.sa[pos], torch.exp2(ye[rows].float()))):
            return False, f"rank {rank}: w13 operand differs from stock fake_quantize + E4M3 1 x 128 (torch)"
        # w13 product: DeepGEMM against torch on the same FP8 operands, every group
        codes13, s13 = b["w13"][0], b["w13"][1]
        acc = torch.full((M_CAP, NN), float("nan"), dtype=torch.bfloat16, device=device)
        _gemm(c.a, c.sa, codes13, s13, c.ends, acc)
        deq_a = (c.a[pos].float().view(live, K13 // 128, 128) * c.sa[pos][:, :, None]).view(live, K13)
        worst = 0.0
        for e in range(GROUPS):
            lo, hi = int(offs[e] - offs[0]), int(offs[e + 1] - offs[0])
            if hi == lo:
                continue
            wdq = (codes13[e].float().view(NN // 128, 128, K13 // 128, 128) * s13[e][:, None, :, None]).view(NN, K13)
            ref = deq_a[lo:hi] @ wdq.T
            worst = max(worst, float(_rows_err(acc[pos[lo:hi]], ref).max()))
        if not worst <= GEMM_TOL:
            return False, f"rank {rank}: DeepGEMM w13 rows err {worst:.3e} against torch on the same codes"
        lines.append(f"rank {rank}: layout, w13 operand exact; w13 rows err {worst:.2e}")
        if _S.scm:
            # r4c1s: DeepGEMM's w13 product with the column-major scales = with today's row-major ones, bit for bit
            acc_r = torch.full((M_CAP, NN), float("nan"), dtype=torch.bfloat16, device=device)
            _gemm(c.a, c.sa.contiguous(), codes13, s13, c.ends, acc_r)
            if not torch.equal(acc_r[pos].view(torch.int16), acc[pos].view(torch.int16)):
                return False, f"rank {rank}: DeepGEMM w13 with column-major scales differs from row-major (bits)"
            del acc_r
        # SwiGLU: _sw8 against the base's _swiglu_fq_sorted on the unpadded rows, then the torch E4M3 twin
        acc_u = acc[pos].contiguous()
        w_amax = torch.rand(GROUPS, generator=g, device=device) * 4 + 1
        den = torch.full((1,), 3.0, dtype=torch.float32, device=device)
        caps = (4.0, 25.0)
        sa2, sb2 = tiles2(K2)
        h, hs, h_amax = _swiglu_into(c, acc, ids, gam, (amax, w_amax, den), a0, TOP_K, caps)
        if SW9 and not SWQ3_PATH:
            h8, hs8 = torch.zeros_like(h), torch.ones_like(hs)
            a8 = torch.empty(tokens * TOP_K + 1, dtype=torch.float32, device=device)
            _sw8[(tokens * TOP_K,)](acc, plan.dst2src, plan.offsets, c.pos, ids, gam, amax, w_amax, den, h8, hs8, a8, a0,
                                    hs8.stride(0), hs8.stride(1),
                                    GROUPS, TOP_K, K2, sa2, sb2, caps[0], caps[1], FAST_E2M1, num_warps=SW8_WARPS,
                                    enable_fp_fusion=False)
            if not (torch.equal(h[pos].view(torch.uint8), h8[pos].view(torch.uint8)) and torch.equal(hs[pos], hs8[pos])
                    and torch.equal(h_amax[src].view(torch.int32), a8[src].view(torch.int32))):
                return False, (f"rank {rank}: _sw9 differs from _sw8: {int((h[pos].view(torch.uint8) != h8[pos].view(torch.uint8)).sum())}"
                               f" codes, {int((hs[pos] != hs8[pos]).sum())} scales")
            del h8, hs8, a8
        y = torch.empty((tokens * TOP_K, K2), dtype=torch.bfloat16, device=device)
        y_amax = torch.full((tokens * TOP_K,), float("nan"), dtype=torch.float32, device=device)
        if SWQ3_PATH:
            from bv_moe import swq3
            pad_u = torch.cat([acc_u, torch.zeros((tokens * TOP_K - live, 2 * K2), dtype=acc_u.dtype, device=device)])
            swq3.launch(pad_u, plan, ids, gam, (amax, w_amax, den), a0, GROUPS, TOP_K, caps, y, y_amax)
        else:
            swiglu_fq2._swiglu_fq_sorted[(tokens * TOP_K,)](acc_u, plan.dst2src, plan.offsets, ids, gam, amax, w_amax,
                                                           den, y, y_amax, a0, GROUPS, TOP_K, K2,
                                                           *swiglu_fq2.tiles(K2), *caps, num_warps=4,
                                                           enable_fp_fusion=False)
        yf = y[:live].float()
        he = pow2_exponents(yf.view(live, K2 // 128, 128).abs().amax(dim=2))
        hwant = e4m3_reference(yf, he)
        if not (torch.equal(h[pos].view(torch.uint8), hwant.view(torch.uint8)) and torch.equal(hs[pos], torch.exp2(he.float()))
                and torch.equal(h_amax[src].view(torch.int32), y_amax[src].view(torch.int32))):
            return False, (f"rank {rank}: w2 operand differs from the base's {'swq3' if SWQ3_PATH else 'swiglu_fq_sorted'}"
                           f" + E4M3 1 x 128 (torch)")
        h2, hs2 = torch.zeros_like(h), torch.ones_like(hs)
        _h8[(tokens * TOP_K,)](y, plan.offsets, c.pos, h2, hs2, hs2.stride(0), hs2.stride(1), GROUPS, K2, sa2, sb2,
                               num_warps=4)
        if not (torch.equal(h2[pos].view(torch.uint8), hwant.view(torch.uint8)) and torch.equal(hs2[pos], hs[pos])):
            return False, f"rank {rank}: _h8 (w2-only operand) differs from the torch E4M3 1 x 128 twin"
        del h2, hs2
        del acc, acc_u, y
        # w2 product
        codes2, s2 = b["w2"][0], b["w2"][1]
        out = torch.full((M_CAP, NN), float("nan"), dtype=torch.bfloat16, device=device)
        _gemm(h, hs, codes2, s2, c.ends, out)
        deq_h = (h[pos].float().view(live, K2 // 128, 128) * hs[pos][:, :, None]).view(live, K2)
        worst2 = 0.0
        for e in range(GROUPS):
            lo, hi = int(offs[e] - offs[0]), int(offs[e + 1] - offs[0])
            if hi == lo:
                continue
            wdq = (codes2[e].float().view(NN // 128, 128, K2 // 128, 128) * s2[e][:, None, :, None]).view(NN, K2)
            worst2 = max(worst2, float(_rows_err(out[pos[lo:hi]], deq_h[lo:hi] @ wdq.T).max()))
        if not worst2 <= GEMM_TOL:
            return False, f"rank {rank}: DeepGEMM w2 rows err {worst2:.3e} against torch on the same codes"
        lines.append(f"w2 operand exact; w2 rows err {worst2:.2e}")
        if _S.scm:
            out_r = torch.full((M_CAP, NN), float("nan"), dtype=torch.bfloat16, device=device)
            _gemm(h, hs.contiguous(), codes2, s2, c.ends, out_r)
            if not torch.equal(out_r[pos].view(torch.int16), out[pos].view(torch.int16)):
                return False, f"rank {rank}: DeepGEMM w2 with column-major scales differs from row-major (bits)"
            del out_r
        del out, h, hs, c, deq_a, deq_h
    return ok_all, "; ".join(lines)


def _tile_table_small(pieces, n, k, device):
    """_tile_table for a piece of 8 synthetic experts in slots 0..7 (prebuild)."""
    from bv_base import grouped
    words, scales = pieces[0][1], pieces[0][2]
    e = words.shape[0]
    bf = grouped.unpack(words, scales, torch.empty((e, n, k), dtype=torch.bfloat16, device=device))
    exps = pow2_exponents(bf.view(e, n // 128, 128, k // 128, 128).abs().amax(dim=(2, 4)).float())
    s_t = torch.exp2(exps.float()).contiguous()
    inv = torch.reciprocal(s_t).contiguous()
    out = torch.empty((e, n, k), dtype=torch.float8_e4m3fn, device=device)
    _decode([(0, words, scales)], inv, out, n, k)
    want = e4m3_reference(bf.float().view(e * n, k), exps.repeat_interleave(128, dim=1).reshape(e * n, k // 128)).view(e, n, k)
    bad = int((out.view(torch.uint8) != want.view(torch.uint8)).sum())
    got = out.float().view(e, n, k // 128, 128) * s_t.repeat_interleave(128, dim=1)[:, :, :, None]
    ref = bf.float().view(e, n, k // 128, 128)
    worst = float(((got - ref).flatten(2).norm(dim=2) / ref.flatten(2).norm(dim=2).clamp_min(1e-30)).max())
    return s_t, inv, worst, bad


def prebuild():
    """Build, load and check every FP8E kernel on this rank's device (idempotent; no collective). Called by the
    tree-cache factory (before the watchdog) and, if that has not run yet, by the first NVFP4 layer's prepare."""
    if _S.prebuilt is not None:
        return _S.prebuilt
    t = time.time()
    ok, why = False, ""
    try:
        if not F8E_ON:
            raise RuntimeError("F8E_ON is off")
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
            raise RuntimeError("SM90 only")
        tiles2(K13), tiles2(K2)
        import deep_gemm
        if not hasattr(deep_gemm, "m_grouped_fp8_gemm_nt_contiguous"):
            raise RuntimeError("deep_gemm has no m_grouped_fp8_gemm_nt_contiguous")
        _S.dg = deep_gemm
        device = torch.device("cuda", torch.cuda.current_device())
        from bv_core import dgjit
        token = dgjit.submit(functools.partial(_warm_dg, device))
        dgjit.start()
        dgjit.join(token)
        ok, why = _checks(device)
        torch.cuda.synchronize(device)
        if not ok and _S.scm:
            first, _S.scm = why, False
            ok, why = _checks(device)
            torch.cuda.synchronize(device)
            why = f"{why}; column-major scales OFF ({first})"
        elif ok:
            why = f"{why}; scales {'column-major (no DeepGEMM transpose)' if _S.scm else 'row-major'}"
        if ok:
            _S.lay2_local, _S.lay2_why = _lay2_check(device, False)    # r4x02
            why = f"{why}; LAY2 {'exact' if _S.lay2_local else 'off'}"
        if ok:
            _palloc(device)
            why = f"{why}; FPB {_P.why}"
    except Exception as exc:
        traceback.clear_frames(exc.__traceback__)
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:300]}"
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    _S.seconds = time.time() - t
    _S.ok, _S.why = ok, why
    _S.prebuilt = (ok, why)
    say(f"F8E prebuild {'OK' if ok else 'FAILED'} in {_S.seconds:.1f} s (M_CAP {M_CAP}, {GROUPS} groups, hint "
        f"{HINT if _S.hint else 'none'}): {why}")
    return _S.prebuilt


def status():
    worst = max(_S.probe) if _S.probe else float("nan")
    return (f"{_S.ok} ({_S.why}), {len(_S.mods)} module(s), {_S.served} calls ({'w13 + w2' if F8E_W13 else 'w2 only'}), "
            f"weight decodes by ovl jobs {_S.jobs} / inline {_S.inline}, layer probes worst weight rows err "
            f"{worst:.2e}{', off: ' + _S.off[0] if _S.off else ''}")
