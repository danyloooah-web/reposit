import torch
import triton
import triton.language as tl
from bv_core import levlog

try:
    from triton.language.extra import libdevice
except Exception:
    libdevice = None
MGC_ON = True
MIN_BATCH, QLEN, HEADS, D = 4, 8, 12, 128
TOL, MEAN_TOL, REPEATS, WARPS = 3e-3, 2e-4, 3, 2
SHAPES = ((4, 30, 12), (5, 24, 12), (6, 20, 12), (7, 16, 12), (8, 16, 12), (8, 16, 64), (12, 44, 32))
INTERPRET = False


class _S:
    ok = None
    why = ""
    served = 0


@triton.jit
def _asm(x, OP: tl.constexpr, INTERP: tl.constexpr):
    if INTERP:
        if OP == "rcp.approx.f32" or OP == "rcp.approx.ftz.f32":
            return 1.0 / x
        else:
            return tl.exp2(x)
    else:
        return tl.inline_asm_elementwise(OP + " $0, $1;", constraints="=f,f", args=[x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _sigm(x, INTERP: tl.constexpr):
    return _asm(_asm(-x * 1.4426950408889634, "ex2.approx.f32", INTERP) + 1.0, "rcp.approx.f32", INTERP)


@triton.jit
def _ln(x, INTERP: tl.constexpr):
    if INTERP:
        return tl.log(x)
    else:
        return libdevice.log(x)


@triton.jit(do_not_specialize=["S8", "S16", "rows"])
def _mgc(O, M, L, O8, M8, L8, Gate, Sink, Y, S8, S16, rows, SG: tl.constexpr, SS: tl.constexpr, SY: tl.constexpr, H: tl.constexpr, D: tl.constexpr, SPL8: tl.constexpr, SPL16: tl.constexpr, PDL: tl.constexpr, INTERP: tl.constexpr):
    if PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0)
    head = tl.program_id(1)
    stat = row * H + head
    d = tl.arange(0, D)
    s8 = tl.arange(0, SPL8)
    s16 = tl.arange(0, SPL16)
    m8 = tl.load(M8 + s8 * rows + stat, s8 < S8, other=float("-inf"))
    m16 = tl.load(M + s16 * rows + stat, s16 < S16, other=float("-inf"))
    top = tl.maximum(tl.max(m8, 0), tl.max(m16, 0))
    total = tl.zeros((), tl.float32)
    out = tl.zeros((D,), tl.float32)
    for s in tl.static_range(SPL16):
        mp = tl.load(M + s * rows + stat, row * 0 + s < S16, other=float("-inf"))
        act = mp > float("-inf")
        c = _asm((mp - top) * 1.4426950408889634, "ex2.approx.ftz.f32", INTERP)
        lp = tl.load(L + s * rows + stat, act, other=0.0)
        op = tl.load(O + (s * rows + stat) * D + d, tl.where(act, d >= 0, d < 0), other=0.0)
        total = tl.where(act, tl.fma(c, lp, total), total)
        out = tl.where(act, tl.fma(c, op, out), out)
    for s in tl.static_range(SPL8):
        mp = tl.load(M8 + s * rows + stat, row * 0 + s < S8, other=float("-inf"))
        act = mp > float("-inf")
        c = _asm((mp - top) * 1.4426950408889634, "ex2.approx.ftz.f32", INTERP)
        lp = tl.load(L8 + s * rows + stat, act, other=0.0)
        op = tl.load(O8 + (s * rows + stat) * D + d, tl.where(act, d >= 0, d < 0), other=0.0)
        total = tl.where(act, tl.fma(c, lp, total), total)
        out = tl.where(act, tl.fma(c, op, out), out)
    out = tl.where(top > float("-inf"), out * _asm(total, "rcp.approx.ftz.f32", INTERP), out)
    lse = top + _ln(total, INTERP)
    gate = tl.load(Gate + row * SG + head * D + d).to(tl.float32)
    sink = tl.load(Sink + row * SS + head).to(tl.float32)
    result = out * _sigm(gate, INTERP)
    result = result * _sigm(lse - sink, INTERP)
    tl.store(Y + row * SY + head * D + d, result)


def _operands(epilogue):
    kw = getattr(epilogue, "keywords", None)
    if kw is None or getattr(epilogue, "args", None) or getattr(getattr(epilogue, "func", None), "__name__", "") != "combine_gate_sink" or set(kw) != {"gate", "sinks"}:
        return None
    return kw["gate"], kw["sinks"]


def takes(tokens, batch, epilogue):
    ops = _operands(epilogue)
    arm = levlog.arm("MGC")
    on = (MGC_ON and _S.ok is True and arm is not False and ops is not None and batch >= MIN_BATCH and tokens == batch * QLEN and tuple(ops[0].shape) == (tokens, HEADS * D) and tuple(ops[1].shape) == (tokens, HEADS)
          and ops[0].stride(1) == ops[1].stride(1) == 1 and ops[0].dtype == ops[1].dtype == torch.bfloat16)
    levlog.count("MGC", on)
    return on


def run(o, m, l, o8, m8, l8, gate, sinks, s8, s16, pdl=True):
    tokens = gate.shape[0]
    y = torch.empty((tokens, HEADS * D), dtype=gate.dtype, device=gate.device)
    kw = {} if INTERPRET else dict(num_warps=WARPS, enable_fp_fusion=False, launch_pdl=bool(pdl))
    _mgc[(tokens, HEADS)](o, m, l, o8, m8, l8, gate, sinks, y, s8, s16, tokens * HEADS, SG=gate.stride(0), SS=sinks.stride(0), SY=y.stride(0), H=HEADS, D=D, SPL8=triton.next_power_of_2(s8), SPL16=triton.next_power_of_2(s16), PDL=bool(pdl) and not INTERPRET, INTERP=INTERPRET, **kw)
    return y


def combine(epilogue, parts):
    o, m, l, o8, m8, l8, s8, s16 = parts
    gate, sinks = _operands(epilogue)
    _S.served += 1
    return run(o, m, l, o8, m8, l8, gate, sinks, s8, s16)


def _case(batch, s8, s16, seed, device):
    g = torch.Generator(device=device).manual_seed(1360 + seed)
    t = batch * QLEN
    rand = lambda *s: torch.randn(s, generator=g, device=device)
    o, o8 = rand(s16, t, 1, HEADS, D) * 40, rand(s8, t, 1, HEADS, D) * 400
    m, m8 = rand(s16, t, 1, HEADS) * 2, rand(s8, t, 1, HEADS) * 2
    l, l8 = rand(s16, t, 1, HEADS).abs() * 20 + 1, rand(s8, t, 1, HEADS).abs() * 60 + 1
    dead16, dead8 = torch.rand((s16, batch), generator=g, device=device) < 0.3, torch.rand((s8, batch), generator=g, device=device) < 0.3
    dead8[:, 0] = True
    dead16[:, 1] = True
    if seed % 2 and batch > 2:
        dead8[:, 2] = True
        dead16[:, 2] = True
    for x, y, z, dead in ((o, m, l, dead16), (o8, m8, l8, dead8)):
        k = dead.repeat_interleave(QLEN, 1)[:, :, None, None]
        y.masked_fill_(k, float("-inf"))
        z.masked_fill_(k, 0.0)
        x.masked_fill_(k[..., None], float("nan"))
    proj = (rand(t, HEADS * D + HEADS + 20) * 2).to(torch.bfloat16)
    return o, m, l, o8, m8, l8, proj[:, :HEADS * D], proj[:, HEADS * D: HEADS * D + HEADS], s8, s16


def two_launches(o, m, l, o8, m8, l8, gate, sinks, s8, s16):
    import functools
    from bv_core import kv8a
    from sglang.kernels.ops.attention import inkling2_attn
    o, m, l = o.clone(), m.clone(), l.clone()
    rows = gate.shape[0] * HEADS
    kv8a._merge_int8[(rows,)](o, m, l, o8, m8, l8, s8, s16, rows, kv8a.MAX_SPLITS, D, num_warps=4, launch_pdl=True)
    return kv8a.combine(functools.partial(inkling2_attn.combine_gate_sink, gate=gate, sinks=sinks), (o, m, l))


def prepare(device):
    if _S.ok is not None:
        return
    ok, why, n, worst, mean = False, "off", 0, 0.0, 0.0
    try:
        if MGC_ON:
            for batch, s8, s16 in SHAPES:
                for seed in (0, 1):
                    x = _case(batch, s8, s16, seed, device)
                    want = two_launches(*x)
                    first = None
                    for _ in range(REPEATS):
                        torch.empty((batch * QLEN, HEADS * D), dtype=torch.bfloat16, device=device).fill_(float("nan"))
                        got = run(*x)
                        first = got if first is None else first
                        if not torch.equal(got.contiguous().view(torch.int16), first.contiguous().view(torch.int16)):
                            raise ValueError(f"{batch} requests, {s8} / {s16} splits: repeats differ")
                    a, b = first.float().view(batch * QLEN * HEADS, D), want.float().view(batch * QLEN * HEADS, D)
                    dead = ~torch.isfinite(b).all(-1)
                    if not torch.equal(dead, ~torch.isfinite(a).all(-1)):
                        raise ValueError(f"{batch} requests, {s8} / {s16} splits: other rows without a value")
                    rel = ((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-12))[~dead]
                    worst, mean = max(worst, float(rel.max())), max(mean, float(rel.mean()))
                    if int((~dead).sum()) < batch * QLEN * HEADS // 2 or not (worst <= TOL and mean <= MEAN_TOL):
                        raise ValueError(f"{batch} requests, {s8} / {s16} splits: row error worst {worst:.1e}, mean {mean:.1e}, {int((~dead).sum())} rows compared")
                    n += 1
            ok, why = True, f"{n} cases against the merge and stock's combine: row error worst {worst:.1e}, mean {mean:.1e}, repeats equal; from {MIN_BATCH} requests"
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    _S.ok, _S.why = ok, why
    levlog.line("MGC", "verdict", ok=ok, bits=False, why=why)
    print(f"[bv_mgc] MGC {'ON' if ok else 'OFF (merge, then combine)'}: {why}", flush=True)
