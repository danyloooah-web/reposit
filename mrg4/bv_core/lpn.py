import contextlib
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from bv_core import a6, ard, arf, arn, axc, cmc, cmn, gbench, levlog, mb, ovl, scf, spi
from bv_core import dn1
from bv_core import scn
from bv_core import ctm
from bv_core import sci
from bv_core import sst
from bv_core import mn
from bv_core import spe
from bv_core import spf

LPN_MODE = "a3"
MIN_TOKENS = 1536
WIDTH, RANK = 2304, 64
SELF_TEST_TOL = 6e-3
MEAN_TOL = 3e-4
REPEATS = 12
SELF_TEST_TOKENS = 528
EPS = 1e-6
INTERPRET = False
_TWO_OVER_LN2 = tl.constexpr(2.8853900817779268)
A4_CFG = (
    (6144, dict(m=16, k=128, n=128, warps=8, stages=2)),
    (1 << 62, dict(m=32, k=128, n=128, warps=8, stages=2)),
)
A3_CFG = (
    (12288, dict(dm=32, split=1, bk=64, dw=4, ds=2, mm=32, bn=64, cols=576, mw=4, ms=3)),
    (1 << 62, dict(dm=32, split=1, bk=64, dw=4, ds=2, mm=32, bn=64, cols=1152, mw=4, ms=3)),
)
A3S_ON, A3S_MIN, A3S_MIN_GAIN = True, 2049, 1.02
A3S_PIN = (12296, 24576, 32768)   # r4fin3: fixed serve sizes (both ranks alike; A3S is bit-exact either way)


class _S3:
    ok = None
    eq = False
    why = ""
    wins = ()
    sizes = ()
    served = 0


class _S:
    ok = None
    why = ""
    served = 0
    stock = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_lpn] {msg}", flush=True)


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
def _blend(dest, message, forget, gain):
    rf = tl.rsqrt(tl.exp2(forget * _TWO_OVER_LN2) + 1.0)
    rg = tl.rsqrt(tl.exp2(gain * _TWO_OVER_LN2) + 1.0)
    return message + 2.0 * ((rf * rf) * dest - (rg * rg) * message)


@triton.jit(do_not_specialize=["T", "DEST_STRIDE16", "MESSAGE_STRIDE16", "eps"])
def _a4(Dest, Message, Down, Gain, Forget, Out, T, DEST_STRIDE16, MESSAGE_STRIDE16, eps,
        W: tl.constexpr, R: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr,
        STAGES: tl.constexpr, USE_PDL: tl.constexpr, INTERP: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    m = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1) * BLOCK_M
    rows = tl.minimum(tile, T - BLOCK_M) + tl.arange(0, BLOCK_M)
    own = rows >= tile
    rank = tl.arange(0, R)
    ks = tl.arange(0, BLOCK_K)
    ns = tl.arange(0, BLOCK_N)
    x_rows = rows.to(tl.int64) * W
    dest_m = Dest + m * DEST_STRIDE16 * 16
    message_m = Message + m * MESSAGE_STRIDE16 * 16
    down_m = Down + m * (R * 2 * W)
    pd = tl.zeros((R, BLOCK_M), tl.float32)
    pm = tl.zeros((R, BLOCK_M), tl.float32)
    sd = tl.zeros((BLOCK_K, BLOCK_M), tl.float32)
    sm = tl.zeros((BLOCK_K, BLOCK_M), tl.float32)
    for k0 in tl.range(0, W, BLOCK_K, num_stages=STAGES):
        k = k0 + ks
        d = tl.load(dest_m + x_rows[None, :] + k[:, None])
        x = tl.load(message_m + x_rows[None, :] + k[:, None])
        w = down_m + rank[:, None] * (2 * W) + k[None, :]
        sd += d * d
        sm += x * x
        pd = tl.dot(_bf16_in(tl.load(w), INTERP), _bf16(d, INTERP), pd)
        pm = tl.dot(_bf16_in(tl.load(w + W), INTERP), _bf16(x, INTERP), pm)
    rd = tl.rsqrt(tl.sum(sd, axis=0) * (1.0 / W) + eps)
    rm = tl.rsqrt(tl.sum(sm, axis=0) * (1.0 / W) + eps)
    hidden = _bf16(tl.trans(pd * rd[None, :] + pm * rm[None, :]), INTERP)
    gain_m = Gain + m * (W * R)
    forget_m = Forget + m * (W * R)
    out_m = Out + m * T * W
    for i in tl.range(0, W // BLOCK_N, num_stages=STAGES):
        n = (W // BLOCK_N - 1 - i) * BLOCK_N + ns
        d = tl.load(dest_m + x_rows[:, None] + n[None, :])
        x = tl.load(message_m + x_rows[:, None] + n[None, :])
        w = n[None, :] * R + rank[:, None]
        gain = tl.dot(hidden, _bf16_in(tl.load(gain_m + w), INTERP))
        forget = tl.dot(hidden, _bf16_in(tl.load(forget_m + w), INTERP))
        tl.store(out_m + x_rows[:, None] + n[None, :], _blend(d, x, forget, gain), mask=own[:, None])


@triton.jit
def _rsqrt(a, INTERP: tl.constexpr):
    if INTERP:
        return tl.rsqrt(a)
    else:
        return libdevice.rsqrt(a)


@triton.jit(do_not_specialize=["T", "DEST_STRIDE16", "MESSAGE_STRIDE16", "NUM", "J0"])
def _a3_down(Dest, Message, Down, P, SS, T, DEST_STRIDE16, MESSAGE_STRIDE16, NUM, J0,
             W: tl.constexpr, R: tl.constexpr, S: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
             USE_PDL: tl.constexpr, INTERP: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    j = J0 + tl.program_id(0)
    rows = tl.program_id(2) * BLOCK_M + tl.arange(0, BLOCK_M)
    half = j // NUM
    m = (j % NUM).to(tl.int64)
    rank = tl.arange(0, R)
    ks = tl.arange(0, BLOCK_K)
    row_ok = rows < T
    x_rows = rows[:, None].to(tl.int64) * W
    w_base = Down + m * (R * 2 * W) + half * W + rank[None, :] * (2 * W)
    acc = tl.zeros((BLOCK_M, R), tl.float32)
    ss = tl.zeros((BLOCK_M,), tl.float32)
    if half == 0:
        for k0 in range(0, W, BLOCK_K):
            x = tl.load(Dest + m * DEST_STRIDE16 * 16 + x_rows + (k0 + ks)[None, :], row_ok[:, None], other=0.0)
            ss += tl.sum(x * x, axis=1)
        rd = _rsqrt(ss * (1.0 / W) + 1e-6, INTERP)[:, None]
        for i in range(0, W // BLOCK_K):
            k0 = (W // BLOCK_K - 1 - i) * BLOCK_K
            x = tl.load(Dest + m * DEST_STRIDE16 * 16 + x_rows + (k0 + ks)[None, :], row_ok[:, None], other=0.0)
            acc = tl.dot(_bf16(x * rd, INTERP), _bf16_in(tl.load(w_base + (k0 + ks)[:, None]), INTERP), acc)
    else:
        for k0 in range(0, W, BLOCK_K):
            x = tl.load(Message + m * MESSAGE_STRIDE16 * 16 + x_rows + (k0 + ks)[None, :], row_ok[:, None], other=0.0)
            ss += tl.sum(x * x, axis=1)
        rd = _rsqrt(ss * (1.0 / W) + 1e-6, INTERP)[:, None]
        for i in range(0, W // BLOCK_K):
            k0 = (W // BLOCK_K - 1 - i) * BLOCK_K
            x = tl.load(Message + m * MESSAGE_STRIDE16 * 16 + x_rows + (k0 + ks)[None, :], row_ok[:, None], other=0.0)
            acc = tl.dot(_bf16(x * rd, INTERP), _bf16_in(tl.load(w_base + (k0 + ks)[:, None]), INTERP), acc)
    out_rows = ((m * 2 + half) * S) * T + rows
    tl.store(P + out_rows[:, None] * R + rank[None, :], acc, row_ok[:, None])


@triton.jit(do_not_specialize=["T"])
def _a3_down3(Dest, Down, P, T, W: tl.constexpr, R: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, USE_PDL: tl.constexpr, INTERP: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rank = tl.arange(0, R)
    ks = tl.arange(0, BLOCK_K)
    row_ok = rows < T
    x_rows = rows[:, None].to(tl.int64) * W
    ss = tl.zeros((BLOCK_M,), tl.float32)
    for k0 in range(0, W, BLOCK_K):
        x = tl.load(Dest + x_rows + (k0 + ks)[None, :], row_ok[:, None], other=0.0)
        ss += tl.sum(x * x, axis=1)
    rd = _rsqrt(ss * (1.0 / W) + 1e-6, INTERP)[:, None]
    a0 = tl.zeros((BLOCK_M, R), tl.float32)
    a1 = tl.zeros((BLOCK_M, R), tl.float32)
    a2 = tl.zeros((BLOCK_M, R), tl.float32)
    for i in range(0, W // BLOCK_K):
        k0 = (W // BLOCK_K - 1 - i) * BLOCK_K
        x = tl.load(Dest + x_rows + (k0 + ks)[None, :], row_ok[:, None], other=0.0)
        xb = _bf16(x * rd, INTERP)
        w = Down + rank[None, :] * (2 * W) + (k0 + ks)[:, None]
        a0 = tl.dot(xb, _bf16_in(tl.load(w), INTERP), a0)
        a1 = tl.dot(xb, _bf16_in(tl.load(w + R * 2 * W), INTERP), a1)
        a2 = tl.dot(xb, _bf16_in(tl.load(w + 2 * R * 2 * W), INTERP), a2)
    at = rows[:, None].to(tl.int64) * R + rank[None, :]
    tl.store(P + at, a0, row_ok[:, None])
    tl.store(P + 2 * T.to(tl.int64) * R + at, a1, row_ok[:, None])
    tl.store(P + 4 * T.to(tl.int64) * R + at, a2, row_ok[:, None])


@triton.jit(do_not_specialize=["T", "DEST_STRIDE16", "MESSAGE_STRIDE16", "eps"])
def _a3_mix(P, SS, Gain, Forget, Dest, Message, Out, T, DEST_STRIDE16, MESSAGE_STRIDE16, eps,
            W: tl.constexpr, R: tl.constexpr, S: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
            COLS: tl.constexpr, STAGES: tl.constexpr, USE_PDL: tl.constexpr, INTERP: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    m = tl.program_id(0).to(tl.int64)
    first = tl.program_id(1) * COLS
    rows = tl.program_id(2) * BLOCK_M + tl.arange(0, BLOCK_M)
    rank = tl.arange(0, R)
    row_ok = rows < T
    pd = tl.zeros((BLOCK_M, R), tl.float32)
    pm = tl.zeros((BLOCK_M, R), tl.float32)
    for s in tl.static_range(S):
        zd = ((m * 2) * S + s) * T + rows
        zm = ((m * 2 + 1) * S + s) * T + rows
        pd += tl.load(P + zd[:, None] * R + rank[None, :], row_ok[:, None], other=0.0)
        pm += tl.load(P + zm[:, None] * R + rank[None, :], row_ok[:, None], other=0.0)
    hidden = _bf16(pd + pm, INTERP)
    x_rows = rows[:, None].to(tl.int64) * W
    for start in tl.range(first, first + COLS, BLOCK_N, num_stages=STAGES):
        cols = start + tl.arange(0, BLOCK_N)
        offsets = x_rows + cols[None, :]
        dest = tl.load(Dest + m * DEST_STRIDE16 * 16 + offsets, row_ok[:, None], other=0.0)
        message = tl.load(Message + m * MESSAGE_STRIDE16 * 16 + offsets, row_ok[:, None], other=0.0)
        weights = m * (W * R) + cols[None, :] * R + rank[:, None]
        gain = tl.dot(hidden, _bf16_in(tl.load(Gain + weights), INTERP))
        forget = tl.dot(hidden, _bf16_in(tl.load(Forget + weights), INTERP))
        tl.store(Out + m * T * W + offsets, _blend(dest, message, forget, gain), row_ok[:, None])


def _loop():
    from sglang.kernels.ops.elementwise import inkling2_loop
    return inkling2_loop


def _pdl():
    if INTERPRET:
        return False
    from sglang.kernels.jit.utils import is_arch_support_pdl
    return bool(is_arch_support_pdl())


def _cfg(table, size):
    return next(cfg for top, cfg in table if size <= top)


def _require(ok, why):
    if not ok:
        raise ValueError(f"LPN controllers: {why}")


def _stacked16(rows):
    base, stride = _loop()._stacked(rows)
    if stride % 16 or base.data_ptr() % 16:
        base, stride = torch.stack(rows), rows[0].numel()
    return base, stride // 16


def _partials(num, split, tokens, rank, device):
    return (torch.empty((num, 2, split, tokens, rank), dtype=torch.float32, device=device),
            torch.empty((num, 2, split, tokens), dtype=torch.float32, device=device))


def message_key(layer, side, bank, tokens):
    return ("msg", id(layer), side, id(bank), tokens)


def _start_messages(job):
    from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
    d = job.data
    d["messages"] = attn_res(d["bank"].blocks, None, d["queries"], normalize_values=True)
    message, ms = _stacked16(tuple(d["messages"]))
    down, tokens = d["down"], d["tokens"]
    num, rank, _ = down.shape
    c, pdl = _cfg(A3_CFG, tokens), _pdl()
    _a3_down[(num, c["split"], triton.cdiv(tokens, c["dm"]))](
        message, message, down, d["p"], d["ss"], tokens, ms, ms, num, num, WIDTH, rank, c["split"], c["dm"], c["bk"],
        pdl, INTERPRET, num_warps=c["dw"], num_stages=c["ds"], enable_fp_fusion=True, **({"launch_pdl": True} if pdl else {}))


def _message_job(key, bank, queries, down, tokens, refs=()):
    num, rank, _ = down.shape
    p, ss = _partials(num, _cfg(A3_CFG, tokens)["split"], tokens, rank, down.device)
    return ovl.Job(key, _start_messages, down.device, refs, bank=bank, queries=queries, down=down, tokens=tokens, p=p, ss=ss, messages=None)


def _dest_down(dest, ds, down, p, ss, tokens, c, pdl, shared=None):
    if dn1._S.last is not None and dn1.take_down(dest, ds, down, p, pdl):
        return
    launch = {"launch_pdl": True} if pdl else {}
    if shared is None:
        arm = levlog.arm("A3S")
        shared = A3S_ON and arm is not False and ((_S3.ok is True and _a3s_wins(tokens)) or (arm is True and _S3.eq)) and tokens >= A3S_MIN
        if ds == 0 and down.shape[0] == 3:
            levlog.count("A3S", shared and c["split"] == 1)
    if shared and ds == 0 and down.shape[0] == 3 and c["split"] == 1:
        _S3.served += 1
        _a3_down3[(triton.cdiv(tokens, c["dm"]),)](dest, down, p, tokens, WIDTH, RANK, c["dm"], c["bk"], pdl, INTERPRET, num_warps=c["dw"], num_stages=1, enable_fp_fusion=True, **launch)
        return
    _a3_down[(down.shape[0], c["split"], triton.cdiv(tokens, c["dm"]))](
        dest, dest, down, p, ss, tokens, ds, ds, down.shape[0], 0, WIDTH, RANK, c["split"], c["dm"], c["bk"], pdl, INTERPRET,
        num_warps=c["dw"], num_stages=c["ds"], enable_fp_fusion=True, **launch)


def _a3s_wins(tokens):
    return min(_S3.sizes, key=lambda t: abs(t - tokens), default=0) in _S3.wins


def check_a3s(weights):
    from bv_core import gbench
    device, down, pdl = weights[0].device, weights[0][0:3], _pdl()
    gen = torch.Generator(device=device).manual_seed(47)
    queries = torch.randn((3, WIDTH), generator=gen, device=device) * 0.02
    times = []
    from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
    for tokens in (A3S_MIN, 4096 + 24, 8192, 12288 + 8, 16384, 24576, 32768):
        c = _cfg(A3_CFG, tokens)
        blocks = [torch.randn((tokens, WIDTH), generator=gen, device=device).to(torch.bfloat16) for _ in range(2)]
        def run(shared):
            noise = torch.empty((tokens, WIDTH), dtype=torch.float32, device=device).normal_(generator=gen)
            del noise
            dest = attn_res(blocks, None, queries[:1], normalize_values=True)[0]
            p, ss, coef = a6.buffers(3, c["split"], tokens, device)
            a6.side(blocks, queries, down, p, ss, coef, c["split"], pdl)
            _dest_down(dest, 0, down, p, ss, tokens, c, pdl, shared)
            return p[:, 0]
        want = run(False)
        torch.cuda.synchronize(device)
        for k, got in enumerate([run(True) for _ in range(REPEATS if tokens <= 16384 else 4)]):
            if not torch.equal(got, want):
                return False, f"{tokens} rows, repeat {k}: {int((got != want).any(-1).sum())} rows differ from _a3_down's"
        dest = attn_res(blocks, None, queries[:1], normalize_values=True)[0]
        p, ss, _ = a6.buffers(3, c["split"], tokens, device)
        times.append((tokens, gbench.eager_us(lambda: _dest_down(dest, 0, down, p, ss, tokens, c, pdl, False), device), gbench.eager_us(lambda: _dest_down(dest, 0, down, p, ss, tokens, c, pdl, True), device)))
    _S3.eq = True
    levlog.line("A3S", "timing", cases=[[[t], round(x, 1), round(y, 1), x >= A3S_MIN_GAIN * y] for t, x, y in times], failed="")
    why = "the same bits as _a3_down; rows: apart / shared us " + ", ".join(f"{t}: {x:.0f} / {y:.0f}" for t, x, y in times)
    _S3.sizes, _S3.wins = tuple(t for t, _, _ in times), tuple(t for t, x, y in times if x >= A3S_MIN_GAIN * y)
    if A3S_PIN is not None:
        _S3.wins = tuple(t for t in A3S_PIN if t in _S3.sizes)
    return bool(_S3.wins), why + f"; serves near {_S3.wins}"


def a6_controllers(dests, bank, queries, weights, tokens, job=None, norms=None):
    down, gain, forget = weights
    (dest, ds), pdl = _stacked16(tuple(dests)), _pdl()
    c = _cfg(A3_CFG, tokens)
    s = c["split"]
    if job is None:
        p, ss, coef = a6.buffers(down.shape[0], s, tokens, dest.device)
        a6.side(bank.blocks, queries, down, p, ss, coef, s, pdl)
    else:
        p, ss, coef = job.data["p"], job.data["ss"], job.data["coef"]
    _dest_down(dest, ds, down, p, ss, tokens, c, pdl)
    if norms is not None:
        if mn.ready(tokens, down.shape[0], ds == 0, norms):
            return mn.run(dest, ds, bank.blocks, gain, forget, p, ss, coef, s, pdl, norms)
        if not (a6.AN_ON and a6._S.an_ok is True and tokens >= a6.AN_MIN):
            raise RuntimeError("MN: no fused mix + norm for this layout (the norms run apart)")
        return a6.mixn(dest, ds, bank.blocks, gain, forget, p, ss, coef, s, pdl, norms)
    mix = a6.mix3 if down.shape[0] == 3 else a6.mix
    return mix(dest, ds, bank.blocks, gain, forget, p, ss, coef, s, pdl)


def _start_a6(job):
    d = job.data
    a6.side(d["bank"].blocks, d["queries"], d["down"], d["p"], d["ss"], d["coef"], d["split"], _pdl())


def _a6_job(key, bank, queries, down, tokens, refs=()):
    s = _cfg(A3_CFG, tokens)["split"]
    p, ss, coef = a6.buffers(down.shape[0], s, tokens, down.device)
    return ovl.Job(key, _start_a6, down.device, refs, bank=bank, queries=queries, down=down, tokens=tokens, p=p, ss=ss, coef=coef, split=s, a6=True)


def check_a6(weights):
    from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
    device, loop, worst = weights[0].device, _loop(), 0.0
    gen = torch.Generator(device=device).manual_seed(1134)
    rows_of = lambda n, t: (torch.randn((n, t, WIDTH), generator=gen, device=device)
                            * torch.exp(torch.rand((n, t, 1), generator=gen, device=device) * 4.787 - 0.693))
    for tokens in (1536 - 8, 4096 + 24, 12288 + 8):
        bank = type("Bank", (), {})()
        bank.blocks = [x.to(torch.bfloat16) for x in rows_of(2, tokens).unbind(0)]
        for rows, shared in ((slice(0, 3), True), (slice(0, 3), False), (slice(3, 4), False)):
            w = tuple(x[rows] for x in weights)
            num = w[0].shape[0]
            queries = torch.randn((num, WIDTH), generator=gen, device=device) * 0.02
            d = rows_of(1 if shared else num, tokens)
            dests = (d[0],) * num if shared else tuple(d.unbind(0))
            want = loop.message_controllers(dests, attn_res(bank.blocks, None, queries, normalize_values=True), *w)
            got = a6_controllers(dests, bank, queries, w, tokens)
            if got.shape != want.shape or not bool(torch.isfinite(got).all()):
                return False, f"{tokens} rows, {num} controllers: shape / non-finite"
            err = _row_error(got, want)
            worst = max(worst, err)
            if not (err <= a6.TOL and _row_mean(got, want) <= MEAN_TOL):
                return False, f"{tokens} rows, {num} controllers (shared {shared}): row rel err {err:.2e} > {a6.TOL:g} or mean {_row_mean(got, want):.2e}"
            for _ in range(REPEATS):
                if not torch.equal(a6_controllers(dests, bank, queries, w, tokens), got):
                    return False, f"{tokens} rows, {num} controllers (shared {shared}): repeated calls differ"
            ovl.arm(_a6_job(("msg", "check"), bank, queries, w[0], tokens))
            busy = dests[0] @ dests[0][:1024].T
            ovl.fire()
            busy = busy + dests[0] @ dests[0][:1024].T
            job = ovl.take(("msg", "check"))
            if job is None or not torch.equal(a6_controllers(dests, bank, queries, w, tokens, job), got):
                return False, f"{tokens} rows, {num} controllers: the forked message side differs from inline"
            del busy
    return True, f"worst row rel err vs stock {worst:.2e}, forked = inline"


def arm_messages(layer, side, bank, tokens):
    if not (ovl.MSG_ON and ovl.on(tokens, ovl.MSG_MIN_ROWS) and LPN_MODE == "a3" and _serves(tokens)) or layer is None:
        return
    weights = getattr(layer, "controller_weights", None)
    if weights is None:
        return
    from sglang.srt.models.inkling_common import inkling2_loop
    rows = inkling2_loop._SIDE_ROWS[side]
    queries = bank.scaled_queries[layer.layer_id - layer.config.loop_core_layers.start, rows]
    make = _a6_job if a6.fits(bank, tokens, queries, weights[0][rows]) else _message_job
    ovl.arm(make(message_key(layer, side, bank, tokens), bank, queries, weights[0][rows], tokens, (layer, bank)))


def check_messages(weights):
    from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
    device = weights[0].device
    gen = torch.Generator(device=device).manual_seed(1130)
    for tokens in (4096, 16384):
        bank = type("Bank", (), {})()
        bank.blocks = [torch.randn((tokens, WIDTH), generator=gen, device=device).to(torch.bfloat16) for _ in range(3)]
        for rows in (slice(0, 3), slice(3, 4)):
            w = tuple(x[rows] for x in weights)
            num = w[0].shape[0]
            queries = torch.randn((num, WIDTH), generator=gen, device=device) * 0.02
            dests = tuple(torch.randn((num, tokens, WIDTH), generator=gen, device=device).unbind(0))
            want = controllers(dests, attn_res(bank.blocks, None, queries, normalize_values=True), *w, mode="a3")
            ovl.arm(_message_job(("msg", "check"), bank, queries, w[0], tokens))
            busy = dests[0] @ dests[0][:1024].T
            ovl.fire()
            busy = busy + dests[0] @ dests[0][:1024].T
            job = ovl.take(("msg", "check"))
            if job is None:
                return False, f"{tokens} rows: the job failed"
            if not torch.equal(controllers(dests, job.data["messages"], *w, mode="a3", job=job), want):
                return False, f"{tokens} rows, {num} controllers: forked messages differ from inline"
            del busy
    return True, "forked messages equal inline at 4096 and 16384 rows"


def controllers(dests, messages, down, gain, forget, mode=None, cfg=None, job=None):
    mode = LPN_MODE if mode is None else mode
    _require(mode in ("a3", "a4"), f"no kernels for mode {mode!r}")
    num, rank, k = down.shape
    tokens, width = dests[0].shape
    _require((width, rank, k) == (WIDTH, RANK, 2 * WIDTH), f"width {width} / rank {rank} / k {k}")
    _require(gain.shape == forget.shape == (num, width, rank) and len(dests) == len(messages) == num, "weight shapes")
    _require(messages[0].shape == dests[0].shape and tokens >= 64, f"{tokens} tokens")
    _require(all(w.dtype == torch.bfloat16 and w.is_contiguous() for w in (down, gain, forget)), "weight layout")
    _require(all(w.data_ptr() % 16 == 0 for w in (down, gain, forget)), "weight alignment")
    (dest, ds), (message, ms) = _stacked16(tuple(dests)), _stacked16(tuple(messages))
    pdl = _pdl()
    launch = {"enable_fp_fusion": True, **({"launch_pdl": True} if pdl else {})}
    out = torch.empty((num, tokens, width), dtype=torch.float32, device=dest.device)
    if mode == "a4":
        c = _cfg(A4_CFG, tokens * num) if cfg is None else cfg
        _a4[(num, triton.cdiv(tokens, c["m"]))](
            dest, message, down, gain, forget, out, tokens, ds, ms, EPS, width, rank, c["m"], c["k"], c["n"], c["stages"],
            pdl, INTERPRET, num_warps=c["warps"], **launch)
        return out
    c = _cfg(A3_CFG, tokens) if cfg is None else cfg
    s = c["split"]
    _require(s == 1 or mode != "a3", "N40: the RMS comes before the product, split must be 1")
    if job is None:
        p, ss = _partials(num, s, tokens, rank, dest.device)
        _a3_down[(2 * num, s, triton.cdiv(tokens, c["dm"]))](
            dest, message, down, p, ss, tokens, ds, ms, num, 0, width, rank, s, c["dm"], c["bk"], pdl, INTERPRET,
            num_warps=c["dw"], num_stages=c["ds"], **launch)
    else:
        p, ss = job.data["p"], job.data["ss"]
        _a3_down[(num, s, triton.cdiv(tokens, c["dm"]))](
            dest, message, down, p, ss, tokens, ds, ms, num, 0, width, rank, s, c["dm"], c["bk"], pdl, INTERPRET,
            num_warps=c["dw"], num_stages=c["ds"], **launch)
    _a3_mix[(num, triton.cdiv(width, c["cols"]), triton.cdiv(tokens, c["mm"]))](
        p, ss, gain, forget, dest, message, out, tokens, ds, ms, EPS, width, rank, s, c["mm"], c["bn"], c["cols"], c["ms"],
        pdl, INTERPRET, num_warps=c["mw"], **launch)
    return out


def _row_error(got, want):
    return ((got - want).norm(dim=-1) / want.norm(dim=-1).clamp_min(1e-12)).max().item()


def _row_mean(got, want):
    return ((got - want).norm(dim=-1) / want.norm(dim=-1).clamp_min(1e-12)).mean().item()


def self_test(weights, mode=None, tokens=SELF_TEST_TOKENS):
    mode = LPN_MODE if mode is None else mode
    device = weights[0].device
    loop = _loop()
    gen = torch.Generator(device=device).manual_seed(20261130)
    rows = lambda n: (torch.randn((n, tokens, WIDTH), generator=gen, device=device)
                      * torch.exp(torch.rand((n, tokens, 1), generator=gen, device=device) * 4.787 - 0.693))
    worst, table = 0.0, A4_CFG if mode == "a4" else A3_CFG
    for num, shared in ((3, True), (3, False), (1, False)):
        d = rows(1 if shared else num)
        dests = (d[0],) * num if shared else tuple(d.unbind(0))
        msgs = tuple(rows(num).unbind(0))
        w = tuple(x[3:4] if num == 1 else x[0:3] for x in weights)
        want = loop.message_controllers(dests, msgs, *w)
        for _, cfg in table:
            got = controllers(dests, msgs, *w, mode=mode, cfg=cfg)
            if got.shape != want.shape or got.dtype != want.dtype or not bool(torch.isfinite(got).all()):
                return False, f"{num} controllers, {cfg}: shape / dtype / non-finite"
            err = _row_error(got, want)
            worst = max(worst, err)
            if not (err <= SELF_TEST_TOL and _row_mean(got, want) <= MEAN_TOL):
                return False, f"{num} controllers (shared {shared}), {cfg}: row rel err {err:.2e} > {SELF_TEST_TOL:g} or mean {_row_mean(got, want):.2e} > {MEAN_TOL:g}"
            short = controllers(tuple(x[:tokens - 8] for x in dests), tuple(x[:tokens - 8] for x in msgs), *w, mode=mode,
                                cfg=cfg)
            if not _row_error(short, want[:, :tokens - 8]) <= SELF_TEST_TOL:
                return False, f"{num} controllers, {cfg}: the tail program's rows are wrong"
    return True, f"worst row rel err vs stock {worst:.2e}"


def _prepare_controllers(layer, agree):
    weights = getattr(layer, "controller_weights", None)
    if LPN_MODE == "stock" or _S.ok is not None or weights is None or _capturing():
        return
    try:
        ok, why = self_test(weights)
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    try:
        for group in agree:
            total, n = group(torch.tensor([1.0 if ok else 0.0], device=weights[0].device))
            if int(round(float(total.item()))) != n:
                ok, why = False, f"a rank's self-test failed ({why})"
    except Exception as exc:
        ok, why = False, f"agreement: {type(exc).__name__}: {str(exc)[:200]}"
    _S.ok, _S.why = ok, why
    say(f"{LPN_MODE} controllers {'ON' if ok else 'OFF (stock serves)'} from {MIN_TOKENS} rows: {why}")
    if ovl.OVL_ON:
        _prepare_ovl(layer, weights, agree)


def _tuned(lever, fn):
    try:
        fn()
        return True
    except Exception as exc:
        lever._S.take = {}
        lever.say(f"tune: {type(exc).__name__}: {str(exc)[:200]} (nothing taken)")
        return False


def _release():
    try:
        if torch.cuda.is_available() and not _capturing():
            torch.cuda.empty_cache()
    except Exception as exc:
        say(f"empty_cache: {type(exc).__name__}: {str(exc)[:120]}")


def _settle(fine, agree, device):
    mark = sum((hash_ * (i + 1)) % 1021 for i, hash_ in enumerate(sorted(_code((*k, int(v))) for m in (arn, ard) for k, v in m._S.take.items()))) % 1021
    total = gbench.agree_sum([1.0 if fine else 0.0, float(mark), float(mark) ** 2, 1.0], agree, device)
    ok = total is not None and total[0] >= total[3] - 0.5 and abs(total[1] ** 2 - total[2] * total[3]) < 0.5 * total[3]
    if not ok:
        for m in (arn, ard):
            m._S.take = {}
        say("the ranks' boot timings did not settle: ARN and ARD take nothing")
    mb._S.pairs = bool(ard._S.ok and (ard._S.take or levlog.AB_ON))


def _code(key):
    n = 0
    for x in key:
        n = n * 7 + int(x) + 1
    return n % 4093


def _prepare_mb(device, agree):
    ok, why = False, "off"
    try:
        if mb.MB_ON:
            gen = torch.Generator(device=device).manual_seed(33)
            ok, why = mb.check(torch.randn((12, mb.QUERIES, mb.WIDTH), generator=gen, device=device) * 0.02)
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    mb._S.ok, mb._S.why = ovl.agreed(ok, why, agree, device)
    mb.say(f"MB {'ON' if mb._S.ok else 'OFF (stock attn_res)'} up to {mb.MB_MAX} rows: {mb._S.why}")


def _prepare_ard(weights, agree, norm):
    ok, why, device = False, "off" if not ard.ARD_ON else "MB off", weights[0].device
    queries = None
    try:
        queries = torch.randn((12, mb.QUERIES, mb.WIDTH), generator=torch.Generator(device=device).manual_seed(46), device=device) * 0.02
        if ard.ARD_ON and mb._S.ok:
            ok, why = ard.check(weights, queries, norm)
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    ard._S.ok, ard._S.why = ovl.agreed(ok, why, agree, device)
    levlog.line("ARD", "verdict", ok=bool(ard._S.ok), why=ard._S.why)
    ard.say(f"ARD {'ON' if ard._S.ok else 'OFF (the steps apart)'}: {ard._S.why}")
    fine = True
    if ard._S.ok:
        fine = _tuned(ard, lambda: ard.tune(weights, queries, agree))
    _release()
    return fine


def _prepare_push(device, agree):
    from bv_core import pushar
    ok, why = pushar.check(device)
    pushar._S.ok, pushar._S.why = ovl.agreed(ok, why, agree, device)
    ovl.say(f"PUSHAR {'ON' if pushar._S.ok else 'OFF (two-shot / multimem)'} up to {pushar.PUSH_MAX} rows: {pushar._S.why}")


def _prepare_ovl(layer, weights, agree):
    ok, why, a6_ok, a6_why = True, "", False, "off"
    try:
        ovl.make(weights[0].device)
        if _S.ok and LPN_MODE == "a3" and ovl.MSG_ON:
            ok, why = check_messages(weights)
            a6_ok, a6_why = False, "messages not checked"
            if ok and a6.A6_ON:
                try:
                    a6_ok, a6_why = check_a6(weights)
                except Exception as exc:
                    a6_ok, a6_why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
                ovl.settle()
        if ok:
            ok, more = ovl.check_unpack(layer.mlp, weights[0].device)
            why = f"{why}; {more}" if why else more
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    ovl.settle()
    ok, why = ovl.agreed(ok, why, agree, weights[0].device)
    ovl._S.ok, ovl._S.why = ok, why
    _prepare_push(weights[0].device, agree)
    a6._S.ok, a6._S.why = ovl.agreed(a6_ok and ok, a6_why, agree, weights[0].device)
    ovl.say(f"A6 {'ON' if a6._S.ok else 'OFF (A3 serves)'}: {a6._S.why}")
    mn.prepare(layer, weights, agree, _capturing, ovl.agreed)
    s3_ok, s3_why = False, "A6 off"
    if a6._S.ok and A3S_ON:
        try:
            s3_ok, s3_why = check_a3s(weights)
        except Exception as exc:
            s3_ok, s3_why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    _S3.ok, _S3.why = ovl.agreed(s3_ok, s3_why, agree, weights[0].device)
    _S3.served = 0
    levlog.line("A3S", "verdict", ok=bool(_S3.ok), bits=_S3.eq, why=_S3.why)
    say(f"A3S {'ON' if _S3.ok else 'OFF (_a3_down for every layout)'} from {A3S_MIN} rows: {_S3.why}")
    an_ok, an_why = False, "A6 off"
    if a6._S.ok and a6.AN_ON:
        try:
            an_ok, an_why = check_an(layer, weights)
        except Exception as exc:
            an_ok, an_why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    a6._S.an_ok, a6._S.an_why = ovl.agreed(an_ok, an_why, agree, weights[0].device)
    ovl.say(f"AN {'ON' if a6._S.an_ok else 'OFF (the norms apart)'}: {a6._S.an_why}")
    try:
        arn_ok, arn_why = arn.check(layer, weights[0].device)
    except Exception as exc:
        arn_ok, arn_why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    arn._S.ok, arn._S.why = ovl.agreed(arn_ok, arn_why, agree, weights[0].device)
    levlog.line("ARN", "verdict", ok=bool(arn._S.ok), why=arn._S.why)
    arn.say(f"ARN {'ON' if arn._S.ok else 'OFF (the steps apart)'}: {arn._S.why}")
    fine = True
    if arn._S.ok:
        fine = _tuned(arn, lambda: arn.tune(layer, weights[0].device, agree))
    _release()
    _prepare_mb(weights[0].device, agree)
    ctm.prepare(weights, weights[0].device, _capturing, agree)
    _release()
    fine = _prepare_ard(weights, agree, layer.mlp_norm) and fine
    sst.prepare(weights[0].device, _capturing)
    _release()
    from bv_core import pree as _pree  # r4f1c: PREE's check reads SST's verdict, so it runs here
    _pree.after_sst()
    _release()
    _settle(fine, agree, weights[0].device)
    _release()
    cmn.prepare(weights, agree, _capturing, ovl.agreed)
    _release()
    cmc.prepare(weights, agree, _capturing, ovl.agreed)
    _release()
    dn1.prepare(weights, agree)
    _release()
    axc.prepare(layer, weights[0].device, agree, _capturing, ovl.agreed)
    from bv_moe import rfp as _rfp
    _rfp.prepare_inv(layer, weights[0].device, agree, _capturing, ovl.agreed)
    _release()
    arf.prepare(layer, weights, agree, _capturing)
    spi.prepare(layer, weights, agree, _capturing)
    spe.prepare(layer, agree, _capturing, ovl.agreed)
    spf.prepare(layer, agree, _capturing, ovl.agreed)
    from bv_dense import opf as _opf  # w11_b OPF: serves SPF's reduce-scatter visits, so after SPF
    _opf.prepare(layer, agree, _capturing, ovl.agreed)
    _release()
    ovl._S.used.clear()
    ovl.say(f"OVL {'ON' if ok else 'OFF (everything inline)'} from {ovl.MSG_MIN_ROWS} / {ovl.MIN_ROWS} rows: {why}")


def _capturing():
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


_LAYERS = {}


class Node:
    __slots__ = ("layer", "attn", "moe")

    def __init__(self, layer, attn, moe):
        self.layer, self.attn, self.moe = layer, attn, moe


def prepare(layer, prepare_attn, prepare_moe, agree=()):
    node = Node(layer, None, None)
    _LAYERS[layer.layer_id] = layer
    try:
        node.attn = prepare_attn(layer.attn)
    except Exception as exc:
        say(f"layer {layer.layer_id} .attn: stock serves it, prepare raised {type(exc).__name__}: {str(exc)[:200]}")
    try:
        node.moe = prepare_moe(layer.mlp)
    except Exception as exc:
        say(f"layer {layer.layer_id} .mlp: stock serves it, prepare raised {type(exc).__name__}: {str(exc)[:200]}")
    try:
        _prepare_controllers(layer, agree)
    except Exception as exc:
        _S.ok = False
        say(f"controllers OFF (stock serves): {type(exc).__name__}: {str(exc)[:200]}")
    try:
        spi.prepare_g(layer, agree, _capturing)  # r4w3g: SPG's check of a global core layer with its own modules
    except Exception as exc:
        say(f"layer {layer.layer_id}: SPG's layer check raised {type(exc).__name__}: {str(exc)[:200]}")
    return node


def _model():
    from sglang.srt.models import inkling2
    return inkling2


def _serves(tokens):
    return LPN_MODE != "stock" and _S.ok is True and tokens >= MIN_TOKENS


def _mix(layer, bank, destinations, side):
    index, weights = layer.layer_id - layer.config.loop_core_layers.start, layer.controller_weights
    if not _serves(destinations[0].shape[0]):
        _S.stock += destinations[0].shape[0] >= MIN_TOKENS
        short = mb.messages(bank, index, _side_rows(side), destinations[0].shape[0], side == "mlp" and layer.layer_id == layer.config.loop_core_layers.stop - 1)
        w_ = tuple(x[_side_rows(side)] for x in weights)
        if short is None and ctm.serves(destinations[0].shape[0], w_[0]):
            from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
            short = attn_res(bank.blocks, None, bank.scaled_queries[index, _side_rows(side)], normalize_values=True)
        if short is None:
            return bank.mix(index, destinations, weights, side)
        if ctm.serves(destinations[0].shape[0], w_[0]):
            return ctm.controllers(tuple(d.float() for d in destinations), tuple(short), *w_)
        return _loop().message_controllers(tuple(d.float() for d in destinations), short, *w_)
    from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
    from sglang.srt.models.inkling_common import inkling2_loop
    rows = inkling2_loop._SIDE_ROWS[side]
    job = ovl.take(message_key(layer, side, bank, destinations[0].shape[0]))
    queries = bank.scaled_queries[index, rows]
    if a6.fits(bank, destinations[0].shape[0], queries, weights[0][rows]) and (job is None or job.data.get("a6")):
        try:
            out = a6_controllers(tuple(d.float() for d in destinations), bank, queries, tuple(x[rows] for x in weights), destinations[0].shape[0], job)
            a6._S.served += 1
            a6._S.inline += job is None
            _S.served += 1
            return out
        except Exception as exc:
            say(f"a6: a call fell back, {type(exc).__name__}: {str(exc)[:200]}")
    if job is not None and job.data.get("a6"):
        job = None
    if job is None:
        messages = attn_res(bank.blocks, None, bank.scaled_queries[index, rows], normalize_values=True)
        ovl._S.inline["msg"] += ovl.on(destinations[0].shape[0], ovl.MSG_MIN_ROWS)
    else:
        messages = job.data["messages"]
    dests, w = tuple(d.float() for d in destinations), tuple(x[rows] for x in weights)
    try:
        out = controllers(dests, messages, *w) if job is None else controllers(dests, messages, *w, job=job)
    except Exception as exc:
        say(f"{LPN_MODE} controllers: a call fell back to stock's, {type(exc).__name__}: {str(exc)[:200]}")
        _S.stock += 1
        return inkling2_loop.message_controllers(dests, messages, *w)
    if not _S.served:
        say(f"{LPN_MODE} controllers serve: first call {tuple(out.shape)}, {side} side")
    _S.served += 1
    return out


def _mix_normed(layer, bank, destinations, side, norms):
    tokens = destinations[0].shape[0]
    num = 3 if side == "attn" else 1
    an = a6.AN_ON and a6._S.an_ok is True and tokens >= a6.AN_MIN
    if not ((an or mn.ready(tokens, num, num == 3 and layer.is_local, norms)) and _serves(tokens)):
        return None
    index, weights = layer.layer_id - layer.config.loop_core_layers.start, layer.controller_weights
    rows = _side_rows(side)
    queries = bank.scaled_queries[index, rows]
    if not (a6.fits(bank, tokens, queries, weights[0][rows]) and a6.norms_fit(norms)):
        return None
    job = ovl.take(message_key(layer, side, bank, tokens))
    if job is not None and not job.data.get("a6"):
        job = None
    try:
        out = a6_controllers(tuple(d.float() for d in destinations), bank, queries, tuple(x[rows] for x in weights), tokens, job, norms)
    except Exception as exc:
        say(f"an: a call fell back, {type(exc).__name__}: {str(exc)[:200]}")
        return None
    a6._S.served += 1
    a6._S.an += 1
    a6._S.inline += job is None
    _S.served += 1
    return out


def check_an(layer, weights):
    from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
    device, loop, worst, norm = weights[0].device, _loop(), 0.0, layer.mlp_norm
    if not a6.norms_fit((norm,)):
        return False, "the layer's RMSNorm is not the one fused"
    gen = torch.Generator(device=device).manual_seed(1138)
    rows_of = lambda n, t: (torch.randn((n, t, WIDTH), generator=gen, device=device)
                            * torch.exp(torch.rand((n, t, 1), generator=gen, device=device) * 4.787 - 0.693))
    for tokens in (1536 - 8, 4096 + 24, 12288 + 8):
        bank = type("Bank", (), {})()
        bank.blocks = [x.to(torch.bfloat16) for x in rows_of(2, tokens).unbind(0)]
        for rows, shared in ((slice(0, 3), True), (slice(0, 3), False), (slice(3, 4), False)):
            w = tuple(x[rows] for x in weights)
            num = w[0].shape[0]
            queries = torch.randn((num, WIDTH), generator=gen, device=device) * 0.02
            d = rows_of(1 if shared else num, tokens)
            dests = (d[0],) * num if shared else tuple(d.unbind(0))
            want = torch.stack([norm(x) for x in loop.message_controllers(dests, attn_res(bank.blocks, None, queries, normalize_values=True), *w).unbind(0)])
            got = a6_controllers(dests, bank, queries, w, tokens, None, (norm,) * num)
            if got.shape != want.shape or got.dtype != want.dtype or not bool(torch.isfinite(got).all()):
                return False, f"{tokens} rows, {num} controllers: shape / dtype / non-finite"
            err = _row_error(got.float(), want.float())
            worst = max(worst, err)
            if not err <= a6.TOL:
                return False, f"{tokens} rows, {num} controllers (shared {shared}): row rel err {err:.2e} > {a6.TOL:g}"
    return True, f"worst row rel err vs stock {worst:.2e}"


def _side_rows(side):
    from sglang.srt.models.inkling_common import inkling2_loop
    return inkling2_loop._SIDE_ROWS[side]


def _attention_input(layer, streams, messages):
    if messages is None or not (_serves(streams[0].shape[0]) or mb.serves(messages, streams[0].shape[0]) or ctm.serves(streams[0].shape[0], layer.controller_weights[0])):
        return layer._attention_input(streams, messages)
    sources = _model().AttentionSources
    norms = (layer.attn_norm,) * 3 if layer.is_local else (layer.q_input_norm, layer.k_input_norm, layer.v_input_norm)
    normed = _mix_normed(layer, messages, streams * 3 if layer.is_local else streams, "attn", norms)
    if normed is not None:
        return sources(*normed.unbind(0))
    return _mixed_sources(layer, _mix(layer, messages, streams * 3 if layer.is_local else streams, "attn"))


def _mixed_sources(layer, mixed):
    sources = _model().AttentionSources
    if isinstance(mixed, cmn.Normed):
        return sources(*mixed.rows.unbind(0))
    if layer.is_local:
        return sources(*layer.attn_norm(mixed).unbind(0))
    streams = mixed.unbind(0)
    norms = (layer.q_input_norm, layer.k_input_norm, layer.v_input_norm)
    stacked = streams[0].new_empty((3, *streams[0].shape), dtype=norms[0].output_dtype or streams[0].dtype)
    return sources(*(norm(stream, out=out) for norm, stream, out in zip(norms, streams, stacked, strict=True)))


def _next(layer, pass_idx):
    core, i = layer.config.loop_core_layers, layer.layer_id
    if i == core.stop - 1 and pass_idx + 1 < layer.config.loop_config["num_passes"]:
        return _LAYERS.get(core.start), False
    return _LAYERS.get(i + 1), core.start <= i < core.stop - 1 and pass_idx > 0


def forward(node, forward_attn, forward_moe, state, positions, forward_batch, pass_idx, messages):
    layer = node.layer
    conv_layer_id = layer.config.conv_layer_id(layer.layer_id, pass_idx)
    with (
        layer.attn_sconv.state_layer_override(conv_layer_id),
        layer.mlp_sconv.state_layer_override(conv_layer_id),
        scf.routed(),
    ):
        mode = forward_batch.forward_mode
        levlog.visit(layer.layer_id, pass_idx, state.partial.shape[0], "verify" if mode.is_target_verify() else "decode" if mode.is_decode() else "prefill", messages is not None, _capturing())
        if layer.layer_id == 0:
            sci.start()
        try:
            prefill = not mode.is_decode() and not mode.is_target_verify()
            with sci.routed(prefill), sst.routed(prefill, state.partial.shape[0]):
                _forward(node, forward_attn, forward_moe, state, positions, forward_batch, pass_idx, messages)
        finally:
            levlog.leave()
            arf.leave()
            spf.leave()


def _mlp_dest(layer, state, attention, messages):
    d = dn1.mlp(layer, state, attention) if messages is not None else None
    return state.mlp_input(layer.layer_id, attention) if d is None else d


def _forward(node, forward_attn, forward_moe, state, positions, forward_batch, pass_idx, messages):
    layer, model, mode = node.layer, _model(), forward_batch.forward_mode
    chunk = not mode.is_decode() and not mode.is_target_verify()
    split = spi.takes(layer, state.partial.shape[0], chunk, messages is not None and bool(state.blocks) and state.attn_res.normalize_values and _serves(state.partial.shape[0]), levlog.arm("SPI"))
    levlog.count("SPI", split)
    resnorm = arn.attention(layer, state) if messages is None and arn._S.ok is True else None
    mixed = ard.mix(layer, state, messages, "attn") if messages is not None and not split and ard._S.ok is True else None
    dn1.clear()
    stream = ((dn1.attention(layer, state) if messages is not None else None) or state.attention_input(layer.layer_id)) if resnorm is None and mixed is None and not split else None
    tokens = state.partial.shape[0] if split else (mixed if mixed is not None else stream if resnorm is None else resnorm)[0].shape[0]
    overlap = ovl.on(tokens, ovl.MSG_MIN_ROWS)
    fused = arf.visit(layer, tokens, not mode.is_decode() and not mode.is_target_verify(), messages is not None and not split)
    spf.begin(layer, state, tokens, fused, messages is None and not split, mode, forward_batch)
    spf.begin_split(layer, state, tokens, fused, split, mode, forward_batch)
    if overlap or ovl._S.fired or ovl._S.armed:
        ovl.settle((message_key(layer, "attn", messages, tokens), message_key(layer, "mlp", messages, tokens), *ovl.mlp_keys(layer.mlp)))
    if split:
        attn_input = model.AttentionSources(*spi.attention(layer, state, messages))
    elif mixed is not None:
        attn_input = _mixed_sources(layer, mixed)
    elif resnorm is None:
        attn_input = _attention_input(layer, stream, messages)
    else:
        attn_input = resnorm[0] if layer.is_local else model.AttentionSources(*resnorm.unbind(0))
    if overlap and not fused[0]:
        if messages is not None and not split:
            arm_messages(layer, "mlp", messages, tokens)
        ovl.arm_unpack(layer.mlp, tokens, ("w13", "w2"))
    if node.attn is None:
        spi.late()
        attention = layer.attn(attn_input, positions, forward_batch, pass_idx=pass_idx)
    else:
        attention = forward_attn(node.attn, attn_input, positions, forward_batch, pass_idx=pass_idx)
    if spi._S.pending is not None:
        raise RuntimeError("SPI: the attention took its sources around project_sources")
    conv = axc.defer(layer, attention, forward_batch, not split and (messages is None and arn._S.ok is True or messages is not None and ard._S.ok is True))
    if conv is None:
        spf.rows_in(layer, attention, forward_batch)
    attention = layer.attn_sconv(attention, positions, forward_batch) if conv is None else conv.g
    try:
        resnorm = arn.mlp(layer, state, attention) if messages is None and arn._S.ok is True else None
        mixed = ard.mix(layer, state, messages, "mlp", attention) if messages is not None and not split and ard._S.ok is True else None
    finally:
        axc.flush()
    mlp_input = spi.mlp(layer, state, attention, messages) if split else resnorm[0] if resnorm is not None else (mixed[0] if isinstance(mixed, cmn.Normed) else layer.mlp_norm(mixed[0])) if mixed is not None else _mlp_dest(layer, state, attention, messages)
    if split or resnorm is not None or mixed is not None:
        pass
    elif messages is not None:
        normed = _mix_normed(layer, messages, (mlp_input,), "mlp", (layer.mlp_norm,))
        mlp_input = layer.mlp_norm(_mix(layer, messages, (mlp_input,), "mlp")[0]) if normed is None else normed[0]
    else:
        mlp_input = layer.mlp_norm(mlp_input)
    if overlap and not fused[1]:
        nxt, loop = _next(layer, pass_idx)
        if nxt is not None:
            nsplit = spi.takes(nxt, tokens, chunk, loop and messages is not None and bool(state.blocks) and state.attn_res.normalize_values and _serves(tokens), spi.next_arm(nxt))
            if loop and messages is not None and not nsplit:
                arm_messages(nxt, "attn", messages, tokens)
                ovl.arm_unpack(nxt.mlp, tokens, ("w2",))
            elif not loop or nsplit:
                ovl.arm_unpack(nxt.mlp, tokens, ("w13",))
            if arf.ahead(nxt, tokens, loop and messages is not None and not nsplit):
                if loop and messages is not None and not nsplit:
                    arm_messages(nxt, "mlp", messages, tokens)
                ovl.arm_unpack(nxt.mlp, tokens, ("w13", "w2"))
    routed = mode.is_decode() or (
        mode.is_target_verify() and attention.shape[0] <= model.VERIFY_ROUTED_EPILOGUE_MAX_TOKENS
    )
    with spi.gate_split(layer.mlp.gate) if split else contextlib.nullcontext(), spe.armed(mlp_input, routed, mode):
        if node.moe is None:
            mlp = layer.mlp(mlp_input, forward_batch, combine=not routed)
        else:
            mlp = forward_moe(node.moe, mlp_input, forward_batch, combine=not routed)
    spf.finish(mlp, attention)
    if isinstance(mlp, torch.Tensor) and (mode.is_decode() or mode.is_target_verify()):
        mlp = model.RoutedOutput(mlp, None, 0)
    if isinstance(mlp, model.RoutedOutput):
        state.finalize_layer_with(
            layer.layer_id,
            lambda partial: layer.mlp_sconv.routed_decode_epilogue(mlp, attention, partial, forward_batch),
        )
        return
    if spe.pending(mlp):
        state.finalize_layer_with(layer.layer_id, lambda partial: spe.epilogue(layer.mlp_sconv, mlp, positions, forward_batch, partial, attention))
        return
    if tokens >= scn.epi_rows(scf.SCF_MIN_ROWS) and scf.SRF_ON and levlog.arm("SRF") is not False and not mode.is_decode() and not mode.is_target_verify():
        state.finalize_layer_with(layer.layer_id, lambda partial: scf.epilogue(layer.mlp_sconv, mlp, positions, forward_batch, partial, attention))
        return
    mlp = layer.mlp_sconv(mlp, positions, forward_batch)
    state.finalize_layer(layer.layer_id, attention, mlp)
