import contextlib
import torch
import triton
import triton.language as tl
from bv_core import gbench, levlog

GCB_ON = True
TOL, MAX_DIFF = 3e-3, 2e-3
BLOCK_M = 16
MAX_SPLITS = 8
INTERPRET = False


class _S:
    verdict = {}
    eq = {}
    served = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_gcb] {msg}", flush=True)


@triton.jit
def _exp2(x, INTERP: tl.constexpr):
    if INTERP:
        return tl.exp2(x)
    else:
        return tl.inline_asm_elementwise("ex2.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _gcb(P, L, Out, Lse, T, LS, LT, LH, OT, OH, ET, EH, S: tl.constexpr, H: tl.constexpr, D: tl.constexpr, LSE: tl.constexpr, F32: tl.constexpr, BLOCK: tl.constexpr, INTERP: tl.constexpr):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    h = tl.program_id(1)
    ok = rows < T
    z = rows.to(tl.int64)
    LOG2E = 1.4426950408889634
    top = tl.full((BLOCK,), float("-inf"), tl.float32)
    for s in tl.static_range(S):
        top = tl.maximum(top, tl.load(L + s * LS + z * LT + h * LH, ok, other=0.0))
    base = tl.where(top == float("-inf"), 0.0, top) * LOG2E
    total = tl.zeros((BLOCK,), tl.float32)
    for s in tl.static_range(S):
        total += _exp2(tl.load(L + s * LS + z * LT + h * LH, ok, other=0.0) * LOG2E - base, INTERP)
    inv = tl.where((total == 0.0) | (total != total), 0.0, 1.0 / total)
    if LSE:
        tl.store(Lse + z * ET + h * EH, tl.log(total) + top, ok)
    cols = tl.arange(0, D)
    acc = tl.zeros((BLOCK, D), tl.float32)
    for s in tl.static_range(S):
        w = _exp2(tl.load(L + s * LS + z * LT + h * LH, ok, other=0.0) * LOG2E - base, INTERP) * inv
        x = tl.load(P + ((s * T + z) * H + h)[:, None] * D + cols[None, :], ok[:, None], other=0.0)
        acc += tl.where((w > 0.0)[:, None], w[:, None] * x, 0.0)
    tl.store(Out + (z * OT + h * OH)[:, None] + cols[None, :], acc if F32 else acc.to(tl.bfloat16), ok[:, None])


def refused(out_partial, lse_partial, out, lse, extra):
    for bad, why in ((out_partial.dim() != 4 or not 2 <= out_partial.shape[0] <= MAX_SPLITS or out_partial.shape[-1] != 128, f"partials {tuple(out_partial.shape)}"),
                     (out_partial.dtype is not torch.float32 or not out_partial.is_contiguous(), f"partials {out_partial.dtype}, contiguous {out_partial.is_contiguous()}"),
                     (tuple(lse_partial.shape) != tuple(out_partial.shape[:3]) or lse_partial.dtype is not torch.float32, f"LSEs {tuple(lse_partial.shape)} {lse_partial.dtype}"),
                     (tuple(out.shape) != tuple(out_partial.shape[1:]) or out.dtype not in (torch.bfloat16, torch.float32) or out.stride(-1) != 1, f"out {tuple(out.shape)} {out.dtype}"),
                     (lse is not None and (tuple(lse.shape) != tuple(out_partial.shape[1:3]) or lse.dtype is not torch.float32), "the LSE output"),
                     (any(x is not None for x in extra), "seqused, a split count, a batch index or a semaphore")):
        if bad:
            return why
    return None


def launch(out_partial, lse_partial, out, lse=None):
    s, t, h, d = out_partial.shape
    ls, e = lse_partial.stride(), (0, 0) if lse is None else lse.stride()
    _gcb[(triton.cdiv(t, BLOCK_M), h)](out_partial, lse_partial, out, out if lse is None else lse, t, *ls, out.stride(0), out.stride(1), *e, s, h, d, lse is not None, out.dtype is torch.float32, BLOCK_M, INTERPRET, num_warps=4, enable_fp_fusion=True)


def _random(out_partial, lse_partial):
    g = torch.Generator(device=out_partial.device).manual_seed(107 + out_partial.shape[0])
    p = torch.randn(out_partial.shape, generator=g, device=out_partial.device)
    l = torch.randn(lse_partial.shape, generator=g, device=out_partial.device) * 3 + 5
    empty = torch.rand(lse_partial.shape, generator=g, device=out_partial.device) < 0.2
    empty[:, ::7] = True
    l[empty] = float("-inf")
    p[empty] = 1e30
    lt = torch.empty_like(lse_partial).copy_(l) if lse_partial.is_contiguous() else l.transpose(-1, -2).contiguous().transpose(-1, -2)
    return p, lt


def _check(stock, out_partial, lse_partial, out, lse, rows):
    p, l = _random(out_partial, lse_partial)
    a, b = torch.zeros_like(out), torch.full_like(out, float("nan"))
    la, lb = (None, None) if lse is None else (torch.zeros_like(lse), torch.full_like(lse, float("nan")))
    stock(p, l, a, la)
    launch(p, l, b, lb)
    x, y = a[:rows].float(), b[:rows].float()
    differ = int((x != y).sum())
    rel = ((x - y).norm(dim=-1) / x.norm(dim=-1).clamp_min(1e-12))
    worst = float(rel.max()) if rows else 0.0
    far = 0.0 if lse is None else float((la[:rows] - lb[:rows]).nan_to_num(0.0, 0.0, 0.0).abs().max())
    inf = True if lse is None else torch.equal(torch.isinf(la[:rows]), torch.isinf(lb[:rows]))
    some = rows > 0 and float(x.abs().max()) > 0.0
    eq = some and inf and not bool(torch.isnan(y).any()) and (out.dtype is torch.float32 or differ <= MAX_DIFF * x.numel()) and worst <= (1e-5 if out.dtype is torch.float32 else TOL) and far <= 1e-4
    t = [gbench.graph_us(lambda: stock(p, l, a, la), out.device), gbench.graph_us(lambda: launch(p, l, b, lb), out.device)]
    return eq, t, f"random partials: {differ} of {x.numel()} values differ, worst row {worst:.1e}, LSE {far:.1e}; {out.shape[0]} rows, {out_partial.shape[0]} splits: stock's / own {t[0]:.1f} / {t[1]:.1f} us"


@contextlib.contextmanager
def routed(capturing):
    if not GCB_ON:
        yield
        return
    from sglang.kernels.ops.attention.flash_attn.cute import interface
    stock = interface._flash_attn_fwd_combine
    if getattr(stock, "_bv_gcb", False):
        yield
        return
    def combine(out_partial, lse_partial, out, lse=None, cu_seqlens=None, seqused=None, *more, **kw):
        why = refused(out_partial, lse_partial, out, lse, (seqused, *more, *kw.values())) if cu_seqlens is not None else "no cu_seqlens"
        if why is not None:
            say(f"not this one's call: {why}")
            return stock(out_partial, lse_partial, out, lse, cu_seqlens, seqused, *more, **kw)
        key, arm = (out_partial.shape[0], out_partial.shape[2], out.dtype is torch.float32), levlog.arm("GCB")
        if key not in _S.verdict and not capturing():
            stock(out_partial, lse_partial, out, lse, cu_seqlens, seqused)
            try:
                fn = lambda p, l, o, e: stock(p, l, o, e, cu_seqlens, None)
                eq, t, why = _check(fn, out_partial, lse_partial, out, lse, int(cu_seqlens[-1]))
            except Exception as exc:
                eq, t, why = False, [0.0, 1.0], f"{type(exc).__name__}: {str(exc)[:160]}"
            _S.eq[key] = _S.verdict[key] = bool(eq)
            levlog.line("GCB", "timing", cases=[[[out.shape[0], *key], round(t[0], 1), round(t[1], 1), _S.verdict[key]]], failed="")
            levlog.line("GCB", "verdict", ok=_S.verdict[key], bits=eq, why=why)
            say(f"GCB {'ON' if _S.verdict[key] else 'OFF'} for {key[0]} splits{', FP32 out' if key[2] else ''}: {why}")
            return None
        on = arm is not False and (_S.verdict.get(key, False) or (arm is True and _S.eq.get(key, False)))
        levlog.count("GCB", on)
        if not on:
            return stock(out_partial, lse_partial, out, lse, cu_seqlens, seqused)
        launch(out_partial, lse_partial, out, lse)
        _S.served += 1
        return None
    combine._bv_gcb = True
    combine.compile_cache = getattr(stock, "compile_cache", None)
    interface._flash_attn_fwd_combine = combine
    try:
        yield
    finally:
        interface._flash_attn_fwd_combine = stock
