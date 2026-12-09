import contextlib
import functools
import time
import traceback
import torch
import triton
import triton.language as tl
from sglang.kernels.ops.moe.inkling2_experts_sm90 import _ue8m0
from sglang.kernels.ops.moe.inkling2_moe import _capped_swiglu, _mxfp8_block

F8M_ON = True
F8M_W13 = True
LINE = 3584
ALIGN = 128
TOP_K = 8
NN, K13, K2 = 2304, 2304, 1152
WEIGHT_TOL = 1e-4
GEMM_TOL = 2e-2
NODE_TOL = (2e-2, 0.25)
TEST = (("uniform", 3584), ("skew", 4096), ("uniform", 8192))
PREWARM = (3584, 4096, 6144, 8192, 12288, 16384, 24576, 32768)


class _S:
    ok = None
    why = ""
    mods = {}
    now = None
    entry = None
    call = None
    served = 0
    off = []
    said = set()
    token = None
    built = "not submitted"


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_f8m] {msg}", flush=True)


@triton.jit
def _rebase(vals, ex, W: tl.constexpr):
    e4 = tl.reshape(ex, (W // 128, 4))
    top = tl.max(e4, 1)
    d = tl.reshape(top[:, None] - e4, (W // 32,))
    inv = tl.where(d > 126, 0.0, ((127 - d) << 23).to(tl.float32, bitcast=True))
    q = tl.reshape(vals.to(tl.float32) * inv[:, None], (W,)).to(tl.float8e4nv)
    return q, _ue8m0(top)


@triton.jit
def _layout(Offsets, Src2dst, S2d, Pos, Ends, Offs2, n, MP, NL: tl.constexpr, BLOCK: tl.constexpr):
    e_idx = tl.arange(0, NL)
    starts = tl.load(Offsets + e_idx)
    stops = tl.load(Offsets + e_idx + 1)
    padded = (stops - starts + 127) // 128 * 128
    pstart = tl.cumsum(padded, 0) - padded
    first = tl.load(Offsets)
    last = tl.load(Offsets + NL)
    if tl.program_id(0) == 0:
        tl.store(Ends + e_idx, pstart + stops - starts)
        tl.store(Offs2 + e_idx, first + pstart)
        tl.store(Offs2 + NL + tl.arange(0, 1), first + MP + tl.zeros((1,), tl.int32))
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = r < n
    g = tl.load(Src2dst + r, mask=live, other=0)
    local = (g >= first) & (g < last)
    e = tl.sum((stops[None, :] <= g[:, None]).to(tl.int32), 1)
    sel = e_idx[None, :] == e[:, None]
    base = tl.sum(tl.where(sel, pstart[None, :] - starts[None, :], 0), 1)
    pos = base + g
    out = tl.where(local, first + pos, tl.where(g >= last, g + MP, g))
    tl.store(S2d + r, out, mask=live)
    tl.store(Pos + (g - first), pos, mask=live & local)


@triton.jit
def _quantize(X, Src2dst, Offsets, Pos, Codes, Scales, xstride, NL: tl.constexpr, K: tl.constexpr,
              TOPK: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    cols = tile * BLOCK + tl.arange(0, BLOCK)
    first = tl.load(Offsets)
    last = tl.load(Offsets + NL)
    x = tl.load(X + token * xstride + cols).to(tl.float32)
    vals, ex = _mxfp8_block(tl.reshape(x, (BLOCK // 32, 32)))
    q, s = _rebase(vals, ex, BLOCK)
    for k in tl.static_range(TOPK):
        g = tl.load(Src2dst + token * TOPK + k)
        if (g >= first) & (g < last):
            o = tl.load(Pos + (g - first)).to(tl.int64)
            tl.store(Codes + o * K + cols, q)
            tl.store(Scales + o * (K // 128) + tile * (BLOCK // 128) + tl.arange(0, BLOCK // 128), s)


@triton.jit
def _swiglu(X, Dst2src, Offsets, Pos, Gammas, Codes, Scales, NL: tl.constexpr, N: tl.constexpr,
            GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr, DENSE: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)
    lo = tl.load(Offsets)
    if lo + i >= tl.load(Offsets + NL):
        return
    gamma = tl.load(Gammas + tl.load(Dst2src + lo + i).to(tl.int64))
    r = tl.load(Pos + i).to(tl.int64)
    src = i if DENSE else r
    for c in tl.static_range(0, N // 128):
        cols = c * 128 + tl.arange(0, 128)
        gate = tl.load(X + src * 2 * N + 2 * cols).to(tl.float32)
        up = tl.load(X + src * 2 * N + 2 * cols + 1).to(tl.float32)
        y = _capped_swiglu(gate, up, gamma, GATE_CAP, UP_CAP)
        y = y.to(tl.bfloat16).to(tl.float32)
        vals, ex = _mxfp8_block(tl.reshape(y, (4, 32)))
        q, s = _rebase(vals, ex, 128)
        tl.store(Codes + r * N + cols, q)
        tl.store(Scales + r * (N // 128) + c + tl.arange(0, 1), s)


@triton.jit
def _decode(Words, Scales, BS, Out, N: tl.constexpr, K: tl.constexpr):
    e = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    kb = tl.program_id(2)
    rows = kb * 8 + tl.arange(0, 8)
    cols = tile * 256 + tl.arange(0, 256)
    words = tl.load(Words + e * (K // 16) * (4 * N) + rows[:, None] * (4 * N) + cols[None, :])
    j = tl.arange(0, 4)
    b = ((words[:, :, None] >> (8 * j)[None, None, :]) & 0xFF).to(tl.uint8)
    val = b.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    val = tl.reshape(val, (8, 8, 4, 8, 2, 2))
    val = tl.permute(val, (3, 1, 0, 5, 2, 4))
    val = tl.reshape(val, (64, 128))
    nl = tl.arange(0, 64)
    col = tile * 64 + 8 * (nl % 8) + nl // 8
    k = kb * 128 + tl.arange(0, 128)
    scale = tl.load(Scales + e * (K // 32) * N + (k // 32)[None, :] * N + col[:, None]).to(tl.float32)
    bs = tl.load(BS + (e * (N // 128) + tile // 2) * (K // 128) + kb)
    q = (val * tl.div_rn(scale, bs)).to(tl.float8e4nv)
    n = tile * 64 + nl
    tl.store(Out + e * N * K + n[:, None].to(tl.int64) * K + k[None, :], q)


class Call:
    def __init__(self, entry, plan, src2dst, tokens, device):
        nl = plan.offsets.numel() - 1
        self.entry, self.plan, self.tokens, self.nl = entry, plan, tokens, nl
        self.n = tokens * TOP_K
        self.mp = (self.n + nl * (ALIGN - 1) + ALIGN - 1) // ALIGN * ALIGN
        self.s2d = torch.empty_like(src2dst)
        self.pos = torch.empty(self.n, dtype=torch.int32, device=device)
        self.ends = torch.empty(nl, dtype=torch.int32, device=device)
        self.offs = torch.empty(nl + 1, dtype=torch.int32, device=device)
        _layout[(triton.cdiv(self.n, 128),)](plan.offsets, src2dst, self.s2d, self.pos, self.ends, self.offs, self.n,
                                             self.mp, nl, 128, num_warps=4)
        self.xs = self.acc = self.hidden = self.down = None


class Entry:
    def __init__(self, w13, s13, w2, s2):
        self.w13, self.s13, self.w2, self.s2 = w13, s13, w2, s2


def _gemm(a, sa, w, sw, ends, out):
    import deep_gemm
    deep_gemm.m_grouped_fp8_gemm_nt_contiguous((a, sa), (w, sw), out, ends, use_psum_layout=True)
    return out


def quantize(x, plan, src2dst):
    tokens, width = x.shape
    c = Call(_S.entry, plan, src2dst, tokens, x.device)
    c.xs = torch.empty((c.mp, width), dtype=torch.float8_e4m3fn, device=x.device)
    c.xsc = torch.empty((c.mp, width // 128), dtype=torch.float32, device=x.device)
    from bv_moe import mx8q
    if mx8q.quantize(x, src2dst, plan.offsets, c, width):
        _S.call = c
        return c.xs
    _quantize[(tokens, width // 256)](x, src2dst, plan.offsets, c.pos, c.xs, c.xsc, x.stride(0), c.nl, width, TOP_K, 256,
                                      num_warps=4, enable_fp_fusion=False)
    _S.call = c
    return c.xs


def w13(xs):
    c = _S.call
    c.acc = torch.empty((c.mp, NN), dtype=torch.bfloat16, device=xs.device)
    _gemm(xs, c.xsc, c.entry.w13, c.entry.s13, c.ends, c.acc)
    return c.acc


def swiglu(acc, gammas, caps, plan=None):
    dense = _S.call is None
    if dense:
        from bv_base import moe_combine
        _S.call = Call(_S.entry, plan, moe_combine.inverse(plan.dst2src), plan.dst2src.numel() // TOP_K, acc.device)
    c = _S.call
    c.hidden = torch.empty((c.mp, NN // 2), dtype=torch.float8_e4m3fn, device=acc.device)
    c.hsc = torch.empty((c.mp, NN // 256), dtype=torch.float32, device=acc.device)
    from bv_moe import mx8q
    if mx8q.swiglu(acc, c, gammas, caps, dense, NN // 2):
        return c.hidden
    _swiglu[(c.n,)](acc, c.plan.dst2src, c.plan.offsets, c.pos, gammas, c.hidden, c.hsc, c.nl, NN // 2, *caps, dense,
                    num_warps=2, enable_fp_fusion=False)
    return c.hidden


def w2(hidden):
    c = _S.call
    c.down = torch.empty((c.mp, NN), dtype=torch.bfloat16, device=hidden.device)
    _gemm(hidden, c.hsc, c.entry.w2, c.entry.s2, c.ends, c.down)
    _S.served += 1
    return c.down


def combine_plan(base):
    c = _S.call
    plan = type(base)(base.counts, c.offs, base.dst2src)
    return plan, c.s2d


def takes(experts, tokens):
    return F8M_ON and _S.ok is True and id(experts) in _S.mods and tokens >= LINE


def skips(experts, name, tokens):
    return takes(experts, tokens) and (F8M_W13 or name == "w2")


@contextlib.contextmanager
def active(experts, tokens):
    saved = _S.now, _S.entry
    _S.now, _S.entry = (tokens, _S.mods[id(experts)]) if takes(experts, tokens) else (None, None)
    try:
        yield
    finally:
        _S.now, _S.entry = saved
        _S.call = None


def here(tokens):
    return _S.now is not None and _S.now == tokens


def _resident(marlin, n, k):
    words, scales, _ = marlin
    e = words.shape[0]
    bs = scales.float().view(e, k // 128, 4, n // 128, 128).amax(dim=(2, 4)).transpose(1, 2).contiguous()
    codes = torch.empty((e, n, k), dtype=torch.float8_e4m3fn, device=words.device)
    _decode[(e, n // 64, k // 128)](words, scales, bs, codes, n, k, num_warps=4)
    return codes, bs * 2.0 ** -120


def _weight_error(codes, bs, marlin, n, k, scratch):
    from bv_base import fp8_grouped
    e = codes.shape[0]
    ref = fp8_grouped.unpack8(marlin[0], marlin[1], scratch[: e * n * k].view(e, n, k))
    worst = 0.0
    for j in range(e):
        got = (codes[j].float().view(n // 128, 128, k // 128, 128) * bs[j][:, None, :, None]).view(n, k)
        want = ref[j].float()
        err = (got - want).norm(dim=1) / want.norm(dim=1).clamp_min(1e-30)
        worst = max(worst, float(err.max()))
    return worst


def _rows(u, v):
    return (u.float() - v.float()).norm(dim=1) / v.float().norm(dim=1).clamp_min(1e-30)


def _case(experts, entry, scratch, device, kind, tokens, gen):
    from bv_base import fp8_grouped, grouped, moe_combine
    from bv_moe import f8s
    from sglang.kernels.ops.moe import inkling2_experts_sm90 as e90
    nl, ng = experts._marlin["w13"][0].shape[0], int(experts.num_global_experts)
    start = int(experts.ep_rank) * nl
    x = (torch.randn((tokens, K13), generator=gen, device=device) * torch.exp(torch.randn((tokens, 1), generator=gen, device=device))).to(torch.bfloat16)
    logits = torch.randn((tokens, ng), generator=gen, device=device)
    if kind == "skew":
        logits[:, start: start + 4] += 3.0
    ids = logits.topk(TOP_K, dim=1).indices.to(torch.int32)
    gam = torch.rand((tokens, TOP_K), generator=gen, device=device)
    flat = ids.flatten()
    _, perm = torch.sort(flat.to(torch.int16), stable=True)
    counts = torch.bincount(flat, minlength=ng).to(torch.int32)
    offs = torch.zeros(ng + 1, dtype=torch.int32, device=device)
    offs[1:] = counts.cumsum(0)
    plan = grouped.Plan(counts[start: start + nl].contiguous(), offs[start: start + nl + 1].contiguous(), perm.to(torch.int32))
    src2dst = moe_combine.inverse(plan.dst2src)
    caps = (experts.gate_cap, experts.up_cap)
    total = tokens * TOP_K
    ends = (plan.offsets[1:] - plan.offsets[:1]).to(torch.int32)
    xq = e90.fake_quantize_mxfp8(x)
    xs = torch.empty((total, K13), dtype=torch.bfloat16, device=device)
    grouped._gather[(total,)](xq, plan.dst2src, plan.offsets, xs, TOP_K, nl, K13, 512, num_warps=4)
    wb13 = fp8_grouped.unpack8(experts._marlin["w13"][0], experts._marlin["w13"][1], scratch[: nl * NN * K13].view(nl, NN, K13))
    acc = torch._grouped_mm(xs, wb13.transpose(-2, -1), offs=ends, out_dtype=torch.bfloat16)
    hid = f8s.swiglu(acc, plan, gam.flatten(), nl, caps)
    wb2 = fp8_grouped.unpack8(experts._marlin["w2"][0], experts._marlin["w2"][1], scratch[: nl * NN * K2].view(nl, NN, K2))
    down = torch._grouped_mm(hid, wb2.transpose(-2, -1), offs=ends, out_dtype=torch.bfloat16)
    want = torch.zeros((tokens, NN), dtype=torch.float32, device=device)
    moe_combine.sorted_partial(down, plan, flat, (None, None, None), start, nl, TOP_K, want, src2dst)
    saved = _S.call, _S.entry
    _S.entry, _S.call = entry, None
    if F8M_W13:
        b = w13(quantize(x, plan, src2dst))
        h = swiglu(b, gam.flatten(), caps)
    else:
        h = swiglu(acc, gam.flatten(), caps, plan)
    d = w2(h)
    cplan, s2d = combine_plan(plan)
    got = torch.full((tokens, NN), float("nan"), dtype=torch.float32, device=device)
    moe_combine.sorted_partial(d, cplan, flat, (None, None, None), start, nl, TOP_K, got, s2d)
    c = _S.call
    _S.call, _S.entry = saved
    live = int(ends[-1])
    g13 = 0.0
    if F8M_W13 and live:
        pos = c.pos[:live].long()
        deq = (c.xs[pos].float().view(live, K13 // 128, 128) * c.xsc[pos][:, :, None]).view(live, K13)
        wb13 = fp8_grouped.unpack8(experts._marlin["w13"][0], experts._marlin["w13"][1], scratch[: nl * NN * K13].view(nl, NN, K13))
        exact = torch._grouped_mm(deq.to(torch.bfloat16), wb13.transpose(-2, -1), offs=ends, out_dtype=torch.bfloat16)
        g13 = float(_rows(b[pos], exact[:live]).max())
    node = _rows(got, want)
    node = node[want.norm(dim=1) > 0]
    return g13, float(node.mean()) if node.numel() else 0.0, float(node.max()) if node.numel() else 0.0, bool(torch.isfinite(got).all())


def _check(experts, entry, scratch, device):
    gen = torch.Generator(device=device).manual_seed(4108)
    lines, ok = [], True
    for kind, tokens in TEST:
        g13, mean, worst, finite = _case(experts, entry, scratch, device, kind, tokens, gen)
        good = finite and g13 <= GEMM_TOL and mean <= NODE_TOL[0] and worst <= NODE_TOL[1]
        ok = ok and good
        lines.append(f"{kind} {tokens}: w13 rows {g13:.2e}, node rows mean {mean:.2e} worst {worst:.2e}{'' if good else ' FAIL'}")
    return ok, "; ".join(lines)


def _prewarm(entry, device, nl):
    for tokens in PREWARM:
        mp = (tokens * TOP_K + nl * (ALIGN - 1) + ALIGN - 1) // ALIGN * ALIGN
        ends = torch.full((nl,), ALIGN, dtype=torch.int32, device=device)
        for w, s, k in ((entry.w13, entry.s13, K13), (entry.w2, entry.s2, K2)):
            a = torch.zeros((mp, k), dtype=torch.float8_e4m3fn, device=device)
            sa = torch.ones((mp, k // 128), dtype=torch.float32, device=device)
            _gemm(a, sa, w, s, ends, torch.empty((mp, NN), dtype=torch.bfloat16, device=device))
    torch.cuda.synchronize(device)


def _builds(device, nl):
    mp = (PREWARM[0] * TOP_K + nl * (ALIGN - 1) + ALIGN - 1) // ALIGN * ALIGN
    ends = torch.full((nl,), ALIGN, dtype=torch.int32, device=device)
    for k in (K13, K2):
        _gemm(torch.zeros((mp, k), dtype=torch.float8_e4m3fn, device=device), torch.ones((mp, k // 128), dtype=torch.float32, device=device),
              torch.zeros((nl, NN, k), dtype=torch.float8_e4m3fn, device=device), torch.ones((nl, NN // 128, k // 128), dtype=torch.float32, device=device),
              ends, torch.empty((mp, NN), dtype=torch.bfloat16, device=device))
        torch.cuda.current_stream(device).synchronize()


def _warm(device, nl):
    t = time.time()
    side, pool = torch.cuda.Stream(device), torch.cuda.MemPool()
    try:
        with torch.cuda.device(device), torch.cuda.stream(side), torch.cuda.use_mem_pool(pool, device):
            _builds(device, nl)
    except BaseException as exc:
        traceback.clear_frames(exc.__traceback__)
        raise
    finally:
        side.synchronize()
        del pool
    _S.built = f"deep_gemm's builds ran on the dgjit thread on {device} for {nl} groups in {time.time() - t:.1f} s"


def _kv8_decided():
    try:
        from bv_core import kv8
    except ImportError:
        return True
    return not kv8.KV8_ON or kv8._S.ok is not None or kv8._S.arena is not None


def _start(experts, capturing):
    from bv_core import dgjit
    marlin = getattr(experts, "_marlin", None)
    if not F8M_ON or _S.token is not None or _S.ok is not None or marlin is None or capturing() or not _kv8_decided():
        return
    words = marlin["w13"][0]
    _S.token = dgjit.submit(functools.partial(_warm, words.device, words.shape[0]))
    dgjit.start()


def prepare(experts, fmt, agree, capturing):
    if fmt != "mxfp8":
        _start(experts, capturing)
    if not F8M_ON or fmt != "mxfp8" or capturing() or _S.ok is False:
        return
    ok, why, entry = False, "", None
    try:
        from bv_base import moe_route
        device = experts._marlin["w13"][0].device
        scratch = moe_route._SCRATCH[device]
        nl = experts._marlin["w13"][0].shape[0]
        if experts.output_sizes["w13"] != NN or experts.output_sizes["w2"] != NN or experts._marlin["w13"][0].shape[1] * 16 != K13 or experts._marlin["w2"][0].shape[1] * 16 != K2:
            raise ValueError("shapes")
        w13c, s13 = _resident(experts._marlin["w13"], NN, K13)
        w2c, s2 = _resident(experts._marlin["w2"], NN, K2)
        entry = Entry(w13c, s13, w2c, s2)
        err = max(_weight_error(w13c, s13, experts._marlin["w13"], NN, K13, scratch), _weight_error(w2c, s2, experts._marlin["w2"], NN, K2, scratch))
        if err > WEIGHT_TOL:
            raise ValueError(f"weight row error {err:.2e}")
        _S.mods[id(experts)] = entry
        if _S.ok is None:
            from bv_core import dgjit
            t = time.time()
            dgjit.join(_S.token)
            say(f"F8M kernels: {_S.built}; the main thread waited {time.time() - t:.1f} s")
            _prewarm(entry, device, nl)
            ok, why = _check(experts, entry, scratch, device)
            why = f"weight rows {err:.1e}; " + why
        else:
            ok = True
        torch.cuda.synchronize(device)
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    ok = bool(agree(experts, ok))
    from bv_moe import mx8q
    mx8q.prepare(experts, agree, ok)
    if not ok:
        _S.mods.pop(id(experts), None)
        _S.off.append(why or "a peer rank refused")
    if _S.ok is None:
        _S.ok, _S.why = ok, why or ("a peer rank refused" if not ok else "")
        say(f"F8M {'ON' if ok else 'OFF'} from {LINE} tokens: {_S.why}")
    elif not ok:
        say(f"F8M OFF for a module: {_S.off[-1]}")


def status():
    gib = sum(e.w13.numel() + e.w2.numel() + 4 * (e.s13.numel() + e.s2.numel()) for e in _S.mods.values()) / 2 ** 30
    return f"{_S.ok} ({_S.why}), {len(_S.mods)} module(s) {gib:.2f} GiB, {_S.served} calls{', off: ' + _S.off[0] if _S.off else ''}"
